"""Line-level document model with fenced-code and protected-span awareness."""

from __future__ import annotations

import re
from dataclasses import dataclass

_FENCE_OPEN_RE = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")
_FENCE_CLOSE_RE = re.compile(r"^( {0,3})(`{3,}|~{3,})\s*$")
_INLINE_SPACE_RE = re.compile(r"[ \t]{2,}")
_SENTINEL_RE = re.compile(r"\x00(\d+)\x00")

_EXTENSIONS = (
    "py|pyi|js|jsx|ts|tsx|mjs|cjs|json|jsonl|yaml|yml|toml|ini|cfg|conf|env|"
    "md|mdx|rst|txt|sh|bash|zsh|fish|ps1|c|h|cc|cpp|hpp|go|rs|java|kt|kts|"
    "rb|php|swift|scala|sql|db|sqlite|csv|tsv|log|html|htm|css|scss|sass|"
    "xml|svg|lock|whl|tar|gz|tgz|zip|pdf|png|jpe?g|gif|webp|avif|mp3|mp4|wav"
)

PROTECTED_SPAN_RE = re.compile(
    r"(?P<inline>(?P<ticks>`+)(?P<icode>[^\n]+?)(?P=ticks))"
    r"|(?P<url>(?<![\w@])(?:https?://|ftp://|www\.)[^\s<>\"']+)"
    r"|(?P<winpath>(?<![\w])(?:[A-Za-z]:\\|\\\\)[^\s<>\"'|?*]+)"
    r"|(?P<unixpath>(?<![\w:])(?:~|\.{1,2})?/[\w.@%+\-]+(?:/[\w.@%+\-]+)+/?)"
    r"|(?P<relpath>(?<![\w./\-])(?:[\w.@%+\-]+/)+[\w.@%+\-]+)"
    rf"|(?P<filename>(?<![\w.\-])[\w\-]+(?:\.[\w\-]+)*\.(?:{_EXTENSIONS})\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class Line:
    """A single physical line and whether it belongs to a fenced code block."""

    text: str
    in_code: bool = False


@dataclass(slots=True)
class Document:
    """A document split into fenced-code and prose lines."""

    lines: list[Line]

    @classmethod
    def parse(cls, text: str) -> Document:
        lines: list[Line] = []
        fence_char: str | None = None
        fence_length = 0

        for raw in text.split("\n"):
            if fence_char is None:
                opening = _FENCE_OPEN_RE.match(raw)
                if opening is not None:
                    marker = opening.group(2)
                    fence_char = marker[0]
                    fence_length = len(marker)
                    lines.append(Line(raw, in_code=True))
                else:
                    lines.append(Line(raw))
                continue

            lines.append(Line(raw, in_code=True))
            closing = _FENCE_CLOSE_RE.match(raw)
            if (
                closing is not None
                and closing.group(2)[0] == fence_char
                and len(closing.group(2)) >= fence_length
            ):
                fence_char = None
                fence_length = 0

        return cls(lines)

    def render(self) -> str:
        return "\n".join(line.text for line in self.lines)

    def collapse_blank_lines(self, max_blank_lines: int) -> int:
        """Collapse blank prose runs, preserving blank lines inside code."""

        output: list[Line] = []
        blank_count = 0
        removed = 0
        for line in self.lines:
            if line.in_code:
                output.append(line)
                blank_count = 0
                continue
            if not line.text.strip():
                if blank_count < max_blank_lines:
                    output.append(Line(""))
                    blank_count += 1
                else:
                    removed += 1
            else:
                output.append(line)
                blank_count = 0
        self.lines = output
        return removed

    def strip_outer_blank_lines(self) -> int:
        """Remove blank prose lines at the very start and end of the document."""

        start = 0
        while (
            start < len(self.lines)
            and not self.lines[start].in_code
            and not self.lines[start].text.strip()
        ):
            start += 1

        end = len(self.lines)
        while (
            end > start and not self.lines[end - 1].in_code and not self.lines[end - 1].text.strip()
        ):
            end -= 1

        removed = start + (len(self.lines) - end)
        self.lines = self.lines[start:end]
        return removed

    def paragraphs(self) -> list[tuple[int, int]]:
        """Return ``(start, end)`` spans for consecutive non-code text lines."""

        spans: list[tuple[int, int]] = []
        index = 0
        while index < len(self.lines):
            line = self.lines[index]
            if line.in_code or not line.text.strip():
                index += 1
                continue
            start = index
            index += 1
            while (
                index < len(self.lines)
                and not self.lines[index].in_code
                and self.lines[index].text.strip()
            ):
                index += 1
            spans.append((start, index))
        return spans

    def paragraph_text(self, start: int, end: int) -> str:
        return "\n".join(line.text for line in self.lines[start:end])

    def remove_paragraph(self, start: int, end: int, max_blank_lines: int) -> int:
        """Delete a paragraph and normalise the blank lines it leaves behind."""

        del self.lines[start:end]
        return self.collapse_blank_lines(max_blank_lines)


def mask_protected_spans(line: str) -> tuple[str, list[str]]:
    """Replace inline code, URLs, and paths with private sentinels."""

    stored: list[str] = []

    def _store(match: re.Match[str]) -> str:
        stored.append(match.group(0))
        return f"\x00{len(stored) - 1}\x00"

    return PROTECTED_SPAN_RE.sub(_store, line), stored


def restore_protected_spans(line: str, stored: list[str]) -> str:
    """Restore sentinels created by :func:`mask_protected_spans`."""

    def _restore(match: re.Match[str]) -> str:
        index = int(match.group(1))
        if 0 <= index < len(stored):
            return stored[index]
        return match.group(0)

    return _SENTINEL_RE.sub(_restore, line)


def has_protected_span(line: str) -> bool:
    return PROTECTED_SPAN_RE.search(line) is not None


def collapse_inline_whitespace(line: str) -> str:
    """Collapse runs of spaces/tabs outside protected spans, keeping indentation."""

    masked, stored = mask_protected_spans(line)
    indent_match = re.match(r"[ \t]*", masked)
    indent = indent_match.group(0) if indent_match is not None else ""
    body = masked[len(indent) :]
    body = _INLINE_SPACE_RE.sub(" ", body)
    restored = restore_protected_spans(indent + body, stored)
    return restored.rstrip()
