"""Tests for token counting and offline fallback behaviour."""

from __future__ import annotations

import pytest

from ai_token_compressor import CompressionOptions, compress, count_tokens
from ai_token_compressor import tokenizer as tokenizer_module
from ai_token_compressor.tokenizer import (
    HeuristicCounter,
    TiktokenCounter,
    resolve_counter,
)


def test_heuristic_empty_and_whitespace_only() -> None:
    counter = HeuristicCounter()
    assert counter.count("") == 0
    assert counter.count("   \n\t ") >= 1


def test_heuristic_is_monotonic() -> None:
    counter = HeuristicCounter()
    short = counter.count("Summarise the report.")
    long = counter.count("Summarise the report. " * 20)
    assert 0 < short < long


def test_heuristic_handles_unicode() -> None:
    counter = HeuristicCounter()
    assert counter.count("Café") >= 1
    assert counter.count("東京") >= 2
    assert counter.count("🚀") == 1


def test_heuristic_never_loads_tiktoken(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_name: str) -> None:
        raise AssertionError("heuristic counting must not load an encoding")

    monkeypatch.setattr(tokenizer_module, "_load_encoding", fail)
    selection = resolve_counter("heuristic")
    assert selection.counter.name == "heuristic"
    assert selection.fallback is False
    assert count_tokens("hello world", "heuristic") > 0


def test_auto_falls_back_when_encoding_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(_name: str) -> None:
        raise RuntimeError("no network")

    monkeypatch.setattr(tokenizer_module, "_load_encoding", fail)
    selection = resolve_counter("auto")
    assert selection.counter.name == "heuristic"
    assert selection.fallback is True
    assert selection.requested == "auto"


def test_explicit_tiktoken_also_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_name: str) -> None:
        raise RuntimeError("offline")

    monkeypatch.setattr(tokenizer_module, "_load_encoding", fail)
    counter = TiktokenCounter()
    assert counter.count("hello world") == HeuristicCounter().count("hello world")


def test_unknown_tokenizer_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown tokenizer"):
        resolve_counter("bogus")  # type: ignore[arg-type]


def test_count_tokens_requires_a_string() -> None:
    with pytest.raises(TypeError):
        count_tokens(123)  # type: ignore[arg-type]


def test_compression_reports_fallback_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(_name: str) -> None:
        raise RuntimeError("offline")

    monkeypatch.setattr(tokenizer_module, "_load_encoding", fail)
    result = compress("Hello   world.", CompressionOptions(tokenizer="auto"))
    assert result.tokenizer == "heuristic"
    assert result.tokenizer_requested == "auto"
    assert result.tokenizer_fallback is True
