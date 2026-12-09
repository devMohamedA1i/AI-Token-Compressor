"""Tests for whitespace, boilerplate, deduplication, and entropy stages."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from ai_token_compressor import CompressionOptions, compress
from ai_token_compressor.stages import shannon_entropy


def test_whitespace_normalisation_keeps_paragraphs(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = "First   line  \n\n\n\nSecond\t\tline\t\n"
    result = compress(prompt, make_options())
    assert result.text == "First line\n\nSecond line"
    assert result.stage("whitespace") is not None
    assert result.reasons["blank_lines"] >= 1


def test_boilerplate_phrases_and_lines_are_removed(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = (
        "Certainly! Here is the plan.\n\n"
        "As a language model, I cannot browse.\n\n"
        "I hope this helps!\n\n"
        "Sent from my iPhone\n\n"
        "---\n\n"
        "Real content."
    )
    result = compress(prompt, make_options())
    assert result.text == "Here is the plan.\n\nI cannot browse.\n\nReal content."
    assert result.reasons["boilerplate_phrase"] >= 3
    assert result.reasons["boilerplate_line"] >= 2
    assert result.reasons["separator"] == 1


def test_signature_boilerplate_is_trimmed(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = "Please review the patch.\n\nBest regards,\nMohamed"
    result = compress(prompt, make_options())
    assert result.text == "Please review the patch.\n\nMohamed"


def test_repeated_separators_are_removed_outside_code(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = "Before\n\n---\n\n***\n\n___\n\n===\n\nAfter"
    result = compress(prompt, make_options())
    assert result.text == "Before\n\nAfter"
    assert result.reasons["separator"] == 4


def test_two_dash_line_is_not_a_repeated_separator(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = "Before\n\n--\n\nAfter"
    result = compress(prompt, make_options())
    assert result.text == "Before\n\n--\n\nAfter"


def test_custom_boilerplate_patterns_replace_defaults(
    make_options: Callable[..., CompressionOptions],
) -> None:
    options = make_options(boilerplate_patterns=(r"listen up[,!]?\s*",))
    prompt = "Listen up! Keep this.\n\nCertainly! Keep that."
    result = compress(prompt, options)
    assert result.text == "Keep this.\n\nCertainly! Keep that."


def test_extra_boilerplate_patterns_are_appended(
    make_options: Callable[..., CompressionOptions],
) -> None:
    options = make_options(extra_boilerplate_patterns=(r"debug note:\s*",))
    result = compress("Debug note: disk full on node 7.", options)
    assert result.text == "disk full on node 7."


def test_repeated_lines_are_deduplicated(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = "Alpha line\nBeta line\nAlpha line\n\nGamma"
    result = compress(prompt, make_options())
    assert result.text == "Alpha line\nBeta line\n\nGamma"
    assert result.reasons["duplicate_line"] == 1


def test_repeated_paragraphs_are_deduplicated(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = (
        "First paragraph\nwith supporting detail\n\n"
        "Unique paragraph\n\n"
        "First paragraph\nwith supporting detail"
    )
    result = compress(prompt, make_options())
    assert result.text == "First paragraph\nwith supporting detail\n\nUnique paragraph"
    assert result.reasons["duplicate_block"] == 1


def test_duplicate_code_blocks_are_not_deduplicated(
    make_options: Callable[..., CompressionOptions],
) -> None:
    block = "```txt\nsame code\n```"
    prompt = f"{block}\n\n{block}"
    result = compress(prompt, make_options())
    assert result.text.count("same code") == 2


def test_low_entropy_lines_are_removed(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = (
        "Important context line.\n\n"
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n\n"
        "More useful context."
    )
    result = compress(prompt, make_options())
    assert "aaaaaaaa" not in result.text
    assert "Important context line." in result.text
    assert "More useful context." in result.text
    assert result.reasons["low_entropy"] == 1


def test_aggressive_mode_lowers_the_length_threshold(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = "abcabcabcabcab"
    default = compress(prompt, make_options())
    aggressive = compress(prompt, make_options(aggressive=True))
    assert default.text == prompt
    assert aggressive.text == ""


def test_headings_are_never_low_entropy_candidates(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = "# " + "a" * 40
    result = compress(prompt, make_options(aggressive=True))
    assert result.text == prompt


def test_shannon_entropy_values() -> None:
    assert shannon_entropy("") == 0.0
    assert shannon_entropy("aaaa") == 0.0
    assert shannon_entropy("ab") == pytest.approx(1.0)
    assert shannon_entropy("abcd") == pytest.approx(2.0)


def test_whitespace_inside_inline_code_is_not_collapsed(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = "Run `git   status` now,   please."
    result = compress(prompt, make_options())
    assert result.text == "Run `git   status` now, please."


def test_paragraph_newlines_are_preserved(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = "First line.\nSecond line in same paragraph.\n\nSecond paragraph."
    result = compress(prompt, make_options())
    assert result.text == prompt


def test_max_blank_lines_zero_joins_blocks(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = "First paragraph.\n\nSecond paragraph."
    result = compress(prompt, make_options(max_blank_lines=0))
    assert result.text == "First paragraph.\nSecond paragraph."
