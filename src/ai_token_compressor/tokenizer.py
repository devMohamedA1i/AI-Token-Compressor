"""Token counting with an optional tiktoken backend and an offline fallback."""

from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass
from typing import Any, Literal, Protocol

TokenizerName = Literal["auto", "tiktoken", "heuristic"]

_WORD_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
_ENCODING_LOCK = threading.Lock()
_ENCODINGS: dict[str, Any] = {}
_ENCODING_ERRORS: dict[str, str] = {}


class TokenCounter(Protocol):
    """Minimal counter interface used by the compression pipeline."""

    name: str

    def count(self, text: str) -> int:
        """Return the number of tokens in *text*."""


class HeuristicCounter:
    """Offline token estimate tuned for English prose and source code.

    ASCII words of four characters or fewer count as one token, longer words
    count as ``ceil(length / 4)``, punctuation counts as one token, and each
    newline counts as one token. Non-ASCII characters count individually. The
    estimate is intentionally conservative and never touches the network.
    """

    name = "heuristic"

    def count(self, text: str) -> int:
        if not text:
            return 0
        total = text.count("\n")
        for match in _WORD_RE.finditer(text):
            piece = match.group(0)
            if piece[0].isalnum() or piece[0] == "_":
                total += 1 if len(piece) <= 4 else math.ceil(len(piece) / 4)
            else:
                total += 1
        return max(1, total)


class TiktokenCounter:
    """``cl100k_base`` counter that degrades to :class:`HeuristicCounter`.

    The encoding is loaded lazily on first use. If tiktoken is missing, the
    vocabulary is not cached locally, or the download fails, counting falls
    back to the offline heuristic instead of raising.
    """

    name = "tiktoken"

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self.encoding_name = encoding_name
        self._fallback = HeuristicCounter()

    def warmup(self) -> None:
        """Load the encoding now and raise if it cannot be loaded."""
        _load_encoding(self.encoding_name)

    def count(self, text: str) -> int:
        if not text:
            return 0
        try:
            encoding = _load_encoding(self.encoding_name)
        except RuntimeError:
            return self._fallback.count(text)
        return len(encoding.encode(text, disallowed_special=()))


@dataclass(frozen=True, slots=True)
class CounterSelection:
    """A resolved counter plus provenance for reporting."""

    counter: TokenCounter
    requested: TokenizerName
    fallback: bool


def _load_encoding(encoding_name: str) -> Any:
    with _ENCODING_LOCK:
        cached = _ENCODINGS.get(encoding_name)
        if cached is not None:
            return cached
        if encoding_name in _ENCODING_ERRORS:
            raise RuntimeError(_ENCODING_ERRORS[encoding_name])

        try:
            import tiktoken

            encoding = tiktoken.get_encoding(encoding_name)
        except Exception as exc:  # pragma: no cover - exact backend errors vary
            message = f"{type(exc).__name__}: {exc}"
            _ENCODING_ERRORS[encoding_name] = message
            raise RuntimeError(message) from exc

        _ENCODINGS[encoding_name] = encoding
        return encoding


_HEURISTIC = HeuristicCounter()


def resolve_counter(name: TokenizerName = "auto") -> CounterSelection:
    """Resolve a tokenizer name to a counter, falling back when necessary."""

    if name == "heuristic":
        return CounterSelection(counter=_HEURISTIC, requested=name, fallback=False)
    if name not in ("auto", "tiktoken"):
        raise ValueError(f"unknown tokenizer {name!r}; expected auto, tiktoken, or heuristic")

    counter = TiktokenCounter()
    try:
        counter.warmup()
    except RuntimeError:
        return CounterSelection(counter=_HEURISTIC, requested=name, fallback=True)
    return CounterSelection(counter=counter, requested=name, fallback=False)


def count_tokens(text: str, tokenizer: TokenizerName = "auto") -> int:
    """Count tokens in *text* using tiktoken when available."""

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return resolve_counter(tokenizer).counter.count(text)
