"""Deterministic prompt compression for LLM token budgets."""

from ._version import __version__
from .compress import CompressionResult, StageStats, compress
from .options import (
    DEFAULT_BOILERPLATE_PATTERNS,
    CompressionOptions,
)
from .tokenizer import TokenCounter, TokenizerName, count_tokens

__all__ = [
    "DEFAULT_BOILERPLATE_PATTERNS",
    "CompressionOptions",
    "CompressionResult",
    "StageStats",
    "TokenCounter",
    "TokenizerName",
    "__version__",
    "compress",
    "count_tokens",
]
