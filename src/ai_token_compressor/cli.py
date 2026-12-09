"""Command-line interface for the token compressor."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from ._version import __version__
from .compress import CompressionResult, compress
from .options import CompressionOptions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-token-compressor",
        description=(
            "Prune boilerplate, duplicate lines, and low-entropy noise from prompts "
            "before sending them to an LLM."
        ),
    )
    parser.add_argument(
        "path",
        nargs="?",
        default="-",
        help="input file; use '-' or omit to read from stdin",
    )
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=None,
        metavar="N",
        help="remove low-importance paragraphs until the prompt is at most N tokens",
    )
    parser.add_argument(
        "--aggressive",
        action="store_true",
        help="lower entropy length thresholds and raise the entropy cutoff",
    )
    code_group = parser.add_mutually_exclusive_group()
    code_group.add_argument(
        "--keep-code",
        dest="keep_code",
        action="store_true",
        default=True,
        help="preserve fenced code blocks byte-for-byte (default)",
    )
    code_group.add_argument(
        "--strip-code",
        dest="keep_code",
        action="store_false",
        help="drop fenced code blocks entirely",
    )
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument(
        "--report",
        action="store_true",
        help="write the compressed text to stdout and a human report to stderr",
    )
    output_group.add_argument(
        "--json",
        action="store_true",
        help="emit the full result, including text and per-stage stats, as JSON",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="write output to a file instead of stdout",
    )
    parser.add_argument(
        "--tokenizer",
        choices=("auto", "tiktoken", "heuristic"),
        default="auto",
        help="token counter; auto uses tiktoken and falls back offline (default: auto)",
    )
    parser.add_argument(
        "--min-entropy",
        type=float,
        default=None,
        metavar="BITS",
        help="entropy threshold for low-entropy line removal",
    )
    parser.add_argument(
        "--max-blank-lines",
        type=int,
        default=1,
        metavar="N",
        help="maximum consecutive blank lines to keep (default: 1)",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        text = _read_input(args.path)
    except (OSError, UnicodeError) as exc:
        print(f"error: cannot read {args.path}: {exc}", file=sys.stderr)
        return 2

    try:
        options = CompressionOptions(
            target_tokens=args.target_tokens,
            aggressive=args.aggressive,
            preserve_code=args.keep_code,
            max_blank_lines=args.max_blank_lines,
            min_entropy=args.min_entropy,
            tokenizer=args.tokenizer,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    result = compress(text, options)

    try:
        if args.json:
            payload = json.dumps(result.to_dict(), indent=2, ensure_ascii=False)
            _write(payload + "\n", args.output)
        else:
            _write_text(result.text, args.output)
            if args.report:
                print(format_report(result), file=sys.stderr)
    except OSError as exc:
        print(f"error: cannot write output: {exc}", file=sys.stderr)
        return 2

    return 0


def _read_input(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    return Path(path).read_text(encoding="utf-8")


def _write_text(text: str, output: Path | None) -> None:
    if output is not None:
        output.write_text(text, encoding="utf-8")
        return
    sys.stdout.write(text)
    if text and not text.endswith("\n"):
        sys.stdout.write("\n")


def _write(payload: str, output: Path | None) -> None:
    if output is not None:
        output.write_text(payload, encoding="utf-8")
        return
    sys.stdout.write(payload)


def format_report(result: CompressionResult) -> str:
    """Render a compact human-readable report."""

    lines: list[str] = []
    tokenizer = result.tokenizer
    if result.tokenizer_fallback:
        tokenizer += f" (fallback from {result.tokenizer_requested})"
    lines.append(f"tokenizer: {tokenizer}")
    lines.append(
        f"tokens: {result.before_tokens:,} -> {result.after_tokens:,} "
        f"({result.savings_percent:.1f}% saved)"
    )
    lines.append(f"chars: {result.before_chars:,} -> {result.after_chars:,}")
    lines.append(f"lines removed: {result.removed_lines:,}")
    if result.structured:
        lines.append("structured document: preserved without rewriting")
    if result.target_tokens is not None:
        status = "reached" if result.target_reached else "not reached"
        lines.append(f"target: {result.target_tokens:,} tokens ({status})")
    if result.stages:
        lines.append("stages:")
        for stage in result.stages:
            detail = ", ".join(f"{name}={value}" for name, value in sorted(stage.details.items()))
            suffix = f" [{detail}]" if detail else ""
            lines.append(
                f"  {stage.name}: -{stage.removed_lines:,} lines, "
                f"-{stage.removed_chars:,} chars{suffix}"
            )
    if result.reasons:
        reasons = ", ".join(f"{name}={value}" for name, value in sorted(result.reasons.items()))
        lines.append(f"reasons: {reasons}")
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
