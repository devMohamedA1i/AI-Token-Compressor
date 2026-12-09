"""Compression pipeline and public result types."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .options import CompressionOptions
from .stages import (
    deduplicate,
    normalize_whitespace,
    remove_boilerplate,
    remove_low_entropy,
    strip_code_blocks,
    trim_to_target,
)
from .structured import is_structured_document
from .tokenizer import resolve_counter


@dataclass(frozen=True, slots=True)
class StageStats:
    """Measured effect of one pipeline stage."""

    name: str
    removed_lines: int
    removed_chars: int
    details: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CompressionResult:
    """Compressed text plus token, character, and per-stage statistics."""

    text: str
    before_tokens: int
    after_tokens: int
    before_chars: int
    after_chars: int
    removed_lines: int
    stages: tuple[StageStats, ...]
    reasons: dict[str, int]
    tokenizer: str
    tokenizer_requested: str
    tokenizer_fallback: bool
    structured: bool
    target_tokens: int | None
    target_reached: bool

    @property
    def token_savings(self) -> int:
        return self.before_tokens - self.after_tokens

    @property
    def removed_characters(self) -> int:
        return self.before_chars - self.after_chars

    @property
    def savings_percent(self) -> float:
        if self.before_tokens == 0:
            return 0.0
        return 100.0 * self.token_savings / self.before_tokens

    def stage(self, name: str) -> StageStats | None:
        """Return stage statistics by name, if that stage ran."""

        for stage in self.stages:
            if stage.name == name:
                return stage
        return None

    def to_dict(self, include_text: bool = True) -> dict[str, Any]:
        """Serialise the result for JSON output or logging."""

        payload: dict[str, Any] = {
            "before_tokens": self.before_tokens,
            "after_tokens": self.after_tokens,
            "token_savings": self.token_savings,
            "savings_percent": round(self.savings_percent, 2),
            "before_chars": self.before_chars,
            "after_chars": self.after_chars,
            "removed_characters": self.removed_characters,
            "removed_lines": self.removed_lines,
            "tokenizer": self.tokenizer,
            "tokenizer_requested": self.tokenizer_requested,
            "tokenizer_fallback": self.tokenizer_fallback,
            "structured": self.structured,
            "target_tokens": self.target_tokens,
            "target_reached": self.target_reached,
            "reasons": dict(self.reasons),
            "stages": [
                {
                    "name": stage.name,
                    "removed_lines": stage.removed_lines,
                    "removed_chars": stage.removed_chars,
                    "details": dict(stage.details),
                }
                for stage in self.stages
            ],
        }
        if include_text:
            payload["text"] = self.text
        return payload


def compress(text: str, options: CompressionOptions | None = None) -> CompressionResult:
    """Compress *text* with the configured pipeline.

    Stages run in a fixed order: optional code stripping, whitespace
    normalisation, boilerplate removal, deduplication, low-entropy line
    removal, and target-token trimming. Each stage is idempotent, so running
    the compressor on its own output makes no further changes.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if options is None:
        options = CompressionOptions()
    elif not isinstance(options, CompressionOptions):
        raise TypeError("options must be a CompressionOptions instance")

    selection = resolve_counter(options.tokenizer)
    counter = selection.counter
    before_tokens = counter.count(text)
    before_chars = len(text)
    before_lines = _line_count(text)
    stages: list[StageStats] = []
    reasons: Counter[str] = Counter()
    current = text
    structured = options.preserve_structured and is_structured_document(text)

    def run(
        name: str,
        transform: Any,
        *args: Any,
    ) -> None:
        nonlocal current
        stage_before = current
        updated, details = transform(stage_before, *args)
        removed = max(0, _line_count(stage_before) - _line_count(updated))
        stages.append(
            StageStats(
                name=name,
                removed_lines=removed,
                removed_chars=max(0, len(stage_before) - len(updated)),
                details=details,
            )
        )
        reasons.update(details)
        current = updated

    if structured:
        stage_before = current
        current = current.replace("\r\n", "\n").replace("\r", "\n")
        stages.append(
            StageStats(
                name="preserve_structure",
                removed_lines=0,
                removed_chars=max(0, len(stage_before) - len(current)),
                details={},
            )
        )
    else:
        if not options.preserve_code:
            run("strip_code", strip_code_blocks, options)
        run("whitespace", normalize_whitespace, options)
        if options.remove_boilerplate:
            run("boilerplate", remove_boilerplate, options)
        if options.deduplicate:
            run("dedupe", deduplicate, options)
        if options.remove_low_entropy:
            run("low_entropy", remove_low_entropy, options)
        if options.target_tokens is not None:
            run("target_trim", trim_to_target, options, counter)

    after_tokens = counter.count(current)
    after_chars = len(current)
    target_reached = options.target_tokens is None or after_tokens <= options.target_tokens
    return CompressionResult(
        text=current,
        before_tokens=before_tokens,
        after_tokens=after_tokens,
        before_chars=before_chars,
        after_chars=after_chars,
        removed_lines=max(0, before_lines - _line_count(current)),
        stages=tuple(stages),
        reasons=dict(sorted(reasons.items())),
        tokenizer=selection.counter.name,
        tokenizer_requested=selection.requested,
        tokenizer_fallback=selection.fallback,
        structured=structured,
        target_tokens=options.target_tokens,
        target_reached=target_reached,
    )


def _line_count(text: str) -> int:
    return len(text.splitlines())
