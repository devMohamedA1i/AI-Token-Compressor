"""Target trimming, API result shape, edge cases, and idempotence."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from ai_token_compressor import (
    CompressionOptions,
    CompressionResult,
    compress,
    count_tokens,
)


def test_target_tokens_removes_whole_low_importance_paragraphs(
    make_options: Callable[..., CompressionOptions],
) -> None:
    paragraphs = [
        "Context: the payment deployment failed after a database migration. "
        "The on-call engineer needs the pod name and exact error.",
        "Filler paragraph one repeats background that is already known by the "
        "reader and does not change the diagnosis in any meaningful way.",
        "Filler paragraph two repeats the same background again with slightly "
        "different wording and no additional facts or constraints.",
        "Step 1: run kubectl get pods -n payments and record the restart count.",
        "Step 2: inspect the readiness probe and database connection pool.",
        "Step 3: capture the failing pod logs and attach them to the incident.",
    ]
    code = "```bash\nkubectl get pods -n payments\n```"
    prompt = "\n\n".join(paragraphs) + "\n\n" + code
    before = count_tokens(prompt, "heuristic")
    target = max(10, before // 2)

    result = compress(prompt, make_options(target_tokens=target))
    assert result.after_tokens <= target
    assert result.target_tokens == target
    assert result.target_reached is True
    assert code in result.text
    assert result.reasons["target_trim"] >= 1
    assert result.stage("target_trim") is not None


def test_target_is_unreachable_when_code_dominates(
    make_options: Callable[..., CompressionOptions],
) -> None:
    code = "```python\n" + "value = 1\n" * 80 + "```"
    result = compress(code, make_options(target_tokens=5))
    assert result.target_reached is False
    assert result.after_tokens > 5
    assert "value = 1" in result.text
    assert result.text.startswith("```python")


def test_target_never_drops_a_protected_url_paragraph(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = (
        "Generic paragraph that can be removed without losing any instruction.\n\n"
        "Read https://example.com/incidents/42 before changing the pool size.\n\n"
        "Another generic paragraph with no unique operational value.\n"
    )
    result = compress(prompt, make_options(target_tokens=1))
    assert "https://example.com/incidents/42" in result.text
    assert result.target_reached is False


def test_empty_input(
    make_options: Callable[..., CompressionOptions],
) -> None:
    result = compress("", make_options())
    assert result.text == ""
    assert result.before_tokens == 0
    assert result.after_tokens == 0
    assert result.savings_percent == 0.0
    assert result.removed_lines == 0
    assert [stage.name for stage in result.stages] == [
        "whitespace",
        "boilerplate",
        "dedupe",
        "low_entropy",
    ]


def test_whitespace_only_input_is_emptied(
    make_options: Callable[..., CompressionOptions],
) -> None:
    result = compress("   \n\n\t \n", make_options())
    assert result.text == ""
    assert result.before_tokens > 0
    assert result.after_tokens == 0
    assert result.savings_percent == 100.0
    assert result.removed_lines > 0


def test_huge_line_is_handled_without_error(
    make_options: Callable[..., CompressionOptions],
) -> None:
    result = compress("a" * 200_000, make_options())
    assert result.text == ""
    assert result.after_tokens == 0
    assert result.reasons["low_entropy"] == 1


def test_compression_is_idempotent(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = (
        "Certainly! Here is the checklist.\n\n"
        "The pod restarted three times.   The readiness probe failed.\n\n"
        "The pod restarted three times.   The readiness probe failed.\n\n"
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n\n"
        "```bash\nkubectl get pods\n```\n"
    )
    first = compress(prompt, make_options())
    second = compress(first.text, make_options())
    assert second.text == first.text
    assert second.after_tokens == first.after_tokens
    assert second.removed_lines == 0
    assert all(stage.removed_lines == 0 and stage.removed_chars == 0 for stage in second.stages)


def test_idempotence_with_target(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = "\n\n".join(
        [
            "First paragraph with enough words to matter for the token count.",
            "Second paragraph with more words that can be removed if needed.",
            "Third paragraph with additional context that is less important.",
        ]
    )
    before = count_tokens(prompt, "heuristic")
    options = make_options(target_tokens=before // 2)
    first = compress(prompt, options)
    second = compress(first.text, options)
    assert second.text == first.text
    assert second.after_tokens == first.after_tokens


def test_stage_statistics_and_character_totals(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = "Certainly! Hello.\n\n\n\nI hope this helps.\n"
    result = compress(prompt, make_options())
    names = [stage.name for stage in result.stages]
    assert names == ["whitespace", "boilerplate", "dedupe", "low_entropy"]
    boilerplate = result.stage("boilerplate")
    assert boilerplate is not None
    assert boilerplate.removed_lines == 2
    assert result.stage("missing") is None
    assert sum(stage.removed_chars for stage in result.stages) == (
        result.before_chars - result.after_chars
    )
    assert result.removed_characters == result.before_chars - result.after_chars


def test_result_serialisation(
    make_options: Callable[..., CompressionOptions],
) -> None:
    result = compress("Certainly! Hello   world.", make_options())
    payload = result.to_dict()
    assert payload["text"] == result.text
    assert payload["before_tokens"] == result.before_tokens
    assert payload["after_tokens"] == result.after_tokens
    assert payload["savings_percent"] == round(result.savings_percent, 2)
    assert isinstance(payload["stages"], list)
    assert payload["stages"][0]["name"] == "whitespace"

    without_text = result.to_dict(include_text=False)
    assert "text" not in without_text


def test_savings_percent_matches_counts(
    make_options: Callable[..., CompressionOptions],
) -> None:
    result = compress("Certainly! This is a sentence with a few redundant words.\n", make_options())
    expected = 100.0 * (result.before_tokens - result.after_tokens) / result.before_tokens
    assert result.savings_percent == pytest.approx(expected)
    assert result.token_savings == result.before_tokens - result.after_tokens


def test_code_stripping_when_requested(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = "Before\n\n```python\nprint('secret')\n```\n\nAfter"
    result = compress(prompt, make_options(preserve_code=False))
    assert result.text == "Before\n\nAfter"
    assert result.reasons["code_line"] == 3
    assert result.stage("strip_code") is not None


def test_invalid_option_values_are_rejected() -> None:
    with pytest.raises(ValueError, match="target_tokens"):
        CompressionOptions(target_tokens=-1)
    with pytest.raises(ValueError, match="max_blank_lines"):
        CompressionOptions(max_blank_lines=-1)
    with pytest.raises(ValueError, match="invalid boilerplate pattern"):
        CompressionOptions(boilerplate_patterns=("(",))
    with pytest.raises(ValueError, match="unknown tokenizer"):
        CompressionOptions(tokenizer="bogus")  # type: ignore[arg-type]


def test_compress_validates_types() -> None:
    with pytest.raises(TypeError, match="text must be a string"):
        compress(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="CompressionOptions"):
        compress("hello", object())  # type: ignore[arg-type]


def test_result_is_frozen() -> None:
    result = compress("hello", CompressionOptions(tokenizer="heuristic"))
    assert isinstance(result, CompressionResult)
    with pytest.raises(AttributeError):
        result.text = "changed"  # type: ignore[misc]


def test_reasons_are_sorted_for_stable_output(
    make_options: Callable[..., CompressionOptions],
) -> None:
    result = compress("Certainly! Hello.\n\naaaaaaaa" * 2, make_options())
    assert list(result.reasons) == sorted(result.reasons)
