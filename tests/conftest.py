"""Shared test fixtures."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from ai_token_compressor import CompressionOptions


@pytest.fixture
def make_options() -> Callable[..., CompressionOptions]:
    def factory(**kwargs: object) -> CompressionOptions:
        return CompressionOptions(tokenizer="heuristic", **kwargs)  # type: ignore[arg-type]

    return factory
