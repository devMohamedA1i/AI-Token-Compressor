"""Individual, idempotent compression stages."""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache

from .document import (
    Document,
    Line,
    collapse_inline_whitespace,
    has_protected_span,
    mask_protected_spans,
    restore_protected_spans,
)
from .options import CompressionOptions
from .tokenizer import TokenCounter

_SEPARATOR_RE = re.compile(r"^(?P<char>[-=_*~])(?:\s*(?P=char)){2,}\s*$")
_WORD_RE = re.compile(r"[A-Za-z0-9_']+")
_HEADING_RE = re.compile(r"^#{1,6}\s")
_LIST_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_PUNCTUATION_ONLY_RE = re.compile(r"[\s.,;:!?*_#>\[\](){}]+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([,.;:!?])")
_VISIBLE_RE = re.compile(r"\S")


@lru_cache(maxsize=32)
def _compile_patterns(patterns: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(pattern, re.IGNORECASE) for pattern in patterns)


def normalize_whitespace(text: str, options: CompressionOptions) -> tuple[str, dict[str, int]]:
    """Normalise line endings, trailing spaces, blank runs, and prose spacing."""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    document = Document.parse(normalized)
    for index, line in enumerate(document.lines):
        if line.in_code:
            continue
        stripped = line.text.rstrip()
        if not stripped.strip():
            document.lines[index] = Line("")
        else:
            document.lines[index] = Line(collapse_inline_whitespace(stripped))

    removed = document.collapse_blank_lines(options.max_blank_lines)
    removed += document.strip_outer_blank_lines()
    details = {"blank_lines": removed} if removed else {}
    return document.render(), details


def remove_boilerplate(text: str, options: CompressionOptions) -> tuple[str, dict[str, int]]:
    """Strip assistant filler, signatures, and repeated separator rules."""

    document = Document.parse(text)
    patterns = _compile_patterns(options.patterns)
    details: Counter[str] = Counter()
    kept: list[Line] = []

    for line in document.lines:
        if line.in_code:
            kept.append(line)
            continue

        original = line.text
        stripped = original.strip()
        if stripped and _SEPARATOR_RE.match(stripped):
            details["separator"] += 1
            continue

        masked, stored = mask_protected_spans(original)
        hits = 0
        for pattern in patterns:
            masked, count = pattern.subn(" ", masked)
            hits += count

        if not hits:
            kept.append(line)
            continue

        details["boilerplate_phrase"] += hits
        masked = _clean_masked(masked)
        cleaned = restore_protected_spans(masked, stored)
        indent_match = re.match(r"[ \t]*", original)
        indent = indent_match.group(0) if indent_match is not None else ""
        if not _has_visible_content(cleaned):
            details["boilerplate_line"] += 1
            continue
        kept.append(Line(f"{indent}{cleaned}" if indent else cleaned))

    document.lines = kept
    document.collapse_blank_lines(options.max_blank_lines)
    document.strip_outer_blank_lines()
    return document.render(), dict(details)


def _clean_masked(masked: str) -> str:
    masked = re.sub(r"[ \t]{2,}", " ", masked)
    masked = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", masked)
    return masked.strip()


def _has_visible_content(text: str) -> bool:
    if not _VISIBLE_RE.search(text):
        return False
    return bool(_PUNCTUATION_ONLY_RE.sub("", text))


def deduplicate(text: str, options: CompressionOptions) -> tuple[str, dict[str, int]]:
    """Remove repeated paragraphs and repeated non-blank prose lines."""

    document = Document.parse(text)
    details: Counter[str] = Counter()

    kept: list[Line] = []
    seen_paragraphs: set[tuple[str, ...]] = set()
    index = 0
    while index < len(document.lines):
        line = document.lines[index]
        if line.in_code or not line.text.strip():
            kept.append(line)
            index += 1
            continue

        end = index + 1
        while (
            end < len(document.lines)
            and not document.lines[end].in_code
            and document.lines[end].text.strip()
        ):
            end += 1
        paragraph = document.lines[index:end]
        if len(paragraph) >= 2 and not any(has_protected_span(item.text) for item in paragraph):
            key = tuple(item.text.strip() for item in paragraph)
            if key in seen_paragraphs:
                details["duplicate_block"] += 1
                index = end
                continue
            seen_paragraphs.add(key)
        kept.extend(paragraph)
        index = end

    document.lines = kept
    seen_lines: set[str] = set()
    unique: list[Line] = []
    for line in document.lines:
        if line.in_code or not line.text.strip() or has_protected_span(line.text):
            unique.append(line)
            continue
        key = line.text.strip()
        if key in seen_lines:
            details["duplicate_line"] += 1
            continue
        seen_lines.add(key)
        unique.append(line)

    document.lines = unique
    document.collapse_blank_lines(options.max_blank_lines)
    document.strip_outer_blank_lines()
    return document.render(), dict(details)


def shannon_entropy(text: str) -> float:
    """Shannon entropy in bits per character."""

    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def remove_low_entropy(text: str, options: CompressionOptions) -> tuple[str, dict[str, int]]:
    """Drop long, repetitive lines using entropy, uniqueness, and word repetition."""

    document = Document.parse(text)
    threshold = options.effective_min_entropy
    min_length = options.effective_min_line_length
    details: Counter[str] = Counter()
    kept: list[Line] = []

    for line in document.lines:
        if line.in_code or not line.text.strip() or has_protected_span(line.text):
            kept.append(line)
            continue

        stripped = line.text.strip()
        if _HEADING_RE.match(stripped):
            kept.append(line)
            continue

        characters = [char for char in stripped if not char.isspace()]
        if len(characters) < min_length:
            kept.append(line)
            continue

        entropy = shannon_entropy("".join(characters))
        unique_ratio = len(set(characters)) / len(characters)
        words = [word.lower() for word in _WORD_RE.findall(stripped)]
        word_ratio = len(set(words)) / len(words) if words else 1.0

        if (
            entropy < threshold
            or (len(words) >= 8 and word_ratio <= 0.25)
            or (len(characters) >= 80 and unique_ratio <= 0.08)
        ):
            details["low_entropy"] += 1
            continue
        kept.append(line)

    document.lines = kept
    document.collapse_blank_lines(options.max_blank_lines)
    document.strip_outer_blank_lines()
    return document.render(), dict(details)


def trim_to_target(
    text: str, options: CompressionOptions, counter: TokenCounter
) -> tuple[str, dict[str, int]]:
    """Remove whole low-importance paragraphs until the token target is met.

    Paragraphs containing headings or protected content (inline code, URLs,
    file paths) are never removed, so the target can be unreachable. Code
    fences are outside paragraphs and are likewise untouched.
    """

    if options.target_tokens is None:
        return text, {}

    current = text
    removed = 0
    while counter.count(current) > options.target_tokens:
        document = Document.parse(current)
        paragraphs = document.paragraphs()
        if len(paragraphs) <= 1:
            break

        candidates: list[tuple[float, int, int, int]] = []
        for position, (start, end) in enumerate(paragraphs):
            paragraph = document.paragraph_text(start, end)
            if _HEADING_RE.match(paragraph.lstrip()) or has_protected_span(paragraph):
                continue
            tokens = counter.count(paragraph)
            if tokens <= 0:
                continue
            score = _paragraph_importance(paragraph, position, len(paragraphs))
            density = score / tokens
            candidates.append((density, -tokens, start, end))

        if not candidates:
            break

        _, _, start, end = min(candidates)
        document.remove_paragraph(start, end, options.max_blank_lines)
        updated = document.render()
        if updated == current:
            break
        current = updated
        removed += 1

    document = Document.parse(current)
    document.collapse_blank_lines(options.max_blank_lines)
    document.strip_outer_blank_lines()
    current = document.render()
    return current, ({"target_trim": removed} if removed else {})


def _paragraph_importance(paragraph: str, position: int, total: int) -> float:
    score = 1.0
    if position == 0:
        score += 2.5
    if position == total - 1:
        score += 1.0
    if _LIST_RE.match(paragraph):
        score += 0.5
    if "?" in paragraph:
        score += 0.5
    if re.search(r"\d", paragraph):
        score += 0.5
    if len(paragraph) < 160:
        score += 0.5
    if re.search(
        r"\b(?:must|required|important|error|warning|step|constraint)\b",
        paragraph,
        re.IGNORECASE,
    ):
        score += 0.5
    return score


def strip_code_blocks(text: str, options: CompressionOptions) -> tuple[str, dict[str, int]]:
    """Remove fenced code blocks entirely when ``preserve_code`` is disabled."""

    document = Document.parse(text)
    before = len(document.lines)
    document.lines = [line for line in document.lines if not line.in_code]
    removed = before - len(document.lines)
    document.collapse_blank_lines(options.max_blank_lines)
    document.strip_outer_blank_lines()
    details = {"code_line": removed} if removed else {}
    return document.render(), details
