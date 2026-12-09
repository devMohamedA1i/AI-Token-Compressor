"""Public configuration for the compression pipeline."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .tokenizer import TokenizerName

DEFAULT_BOILERPLATE_PATTERNS: tuple[str, ...] = (
    r"as an ai(?: language)? model[,:]?\s*",
    r"as a language model[,:]?\s*",
    r"^(?:certainly|of course|sure thing|great question|happy to help)[!,.]?\s*",
    r"^sure[!,.]?(?=\s|$)\s*",
    r"i hope this helps[.!]?\s*",
    r"hope this helps[.!]?\s*",
    r"let me know if you (?:have any questions|need (?:anything|any help|"
    r"further assistance|anything else))[.!]?\s*",
    r"feel free to (?:ask|reach out)[^.\n]*[.!]?\s*",
    r"^(?:best|kind|warm) regards[,!.]?\s*",
    r"^sincerely[,!.]?\s*",
    r"^sent from my [^\n]*",
    r"^this (?:message|response|content) (?:was|is) (?:generated|produced|written) "
    r"(?:by|with|using) (?:an? )?(?:ai|artificial intelligence)[^.\n]*[.!]?",
    r"^as requested[,]?\s*",
)


@dataclass(frozen=True, slots=True)
class CompressionOptions:
    """Controls every stage of :func:`ai_token_compressor.compress`.

    Defaults are safe for general prose: code fences, inline code, URLs, file
    paths, and structured JSON/YAML documents are never rewritten.
    """

    target_tokens: int | None = None
    aggressive: bool = False
    preserve_code: bool = True
    preserve_structured: bool = True
    remove_boilerplate: bool = True
    deduplicate: bool = True
    remove_low_entropy: bool = True
    max_blank_lines: int = 1
    min_entropy: float | None = None
    min_line_length_for_entropy: int | None = None
    boilerplate_patterns: tuple[str, ...] = DEFAULT_BOILERPLATE_PATTERNS
    extra_boilerplate_patterns: tuple[str, ...] = field(default_factory=tuple)
    tokenizer: TokenizerName = "auto"

    def __post_init__(self) -> None:
        object.__setattr__(self, "boilerplate_patterns", tuple(self.boilerplate_patterns))
        object.__setattr__(
            self,
            "extra_boilerplate_patterns",
            tuple(self.extra_boilerplate_patterns),
        )
        if self.target_tokens is not None and self.target_tokens < 0:
            raise ValueError("target_tokens must be zero or greater")
        if self.max_blank_lines < 0:
            raise ValueError("max_blank_lines must be zero or greater")
        if self.min_entropy is not None and self.min_entropy < 0:
            raise ValueError("min_entropy must be zero or greater")
        if self.min_line_length_for_entropy is not None and self.min_line_length_for_entropy < 0:
            raise ValueError("min_line_length_for_entropy must be zero or greater")
        if self.tokenizer not in ("auto", "tiktoken", "heuristic"):
            raise ValueError(
                f"unknown tokenizer {self.tokenizer!r}; expected auto, tiktoken, or heuristic"
            )
        for pattern in self.patterns:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"invalid boilerplate pattern {pattern!r}: {exc}") from exc

    @property
    def patterns(self) -> tuple[str, ...]:
        """Configured defaults followed by caller-supplied extras."""

        return self.boilerplate_patterns + self.extra_boilerplate_patterns

    @property
    def effective_min_entropy(self) -> float:
        if self.min_entropy is not None:
            return self.min_entropy
        return 2.2 if self.aggressive else 1.5

    @property
    def effective_min_line_length(self) -> int:
        if self.min_line_length_for_entropy is not None:
            return self.min_line_length_for_entropy
        return 12 if self.aggressive else 24
