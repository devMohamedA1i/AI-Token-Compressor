"""Preservation guarantees for code, inline spans, URLs, paths, and structure."""

from __future__ import annotations

import json
from collections.abc import Callable

from ai_token_compressor import CompressionOptions, compress


def test_fenced_code_block_is_byte_for_byte_preserved(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = (
        "Certainly! Here is the fix.\n\n"
        "```python\n"
        "def build():\n"
        "    return 'Certainly!   As a language model'\n"
        "\n"
        "---\n"
        "```\n\n"
        "I hope this helps.\n"
    )
    result = compress(prompt, make_options())
    expected = "```python\ndef build():\n    return 'Certainly!   As a language model'\n\n---\n```"
    assert expected in result.text
    assert "Here is the fix." in result.text
    assert "I hope this helps" not in result.text


def test_tilde_and_unclosed_fences_are_preserved(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = (
        "Intro\n\n~~~text\na   b\n  ~~~~\n\n```bash\necho 'never closed'\n   trailing spaces   "
    )
    result = compress(prompt, make_options())
    assert "~~~text\na   b\n  ~~~~" in result.text
    assert "```bash\necho 'never closed'\n   trailing spaces   " in result.text


def test_inline_code_is_not_reformatted_or_removed(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = (
        "Use `kubectl   get pods` and `Certainly!` exactly as written.\n\n"
        "`aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa` remains.\n"
    )
    result = compress(prompt, make_options())
    assert "`kubectl   get pods`" in result.text
    assert "`Certainly!`" in result.text
    assert "`aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa`" in result.text


def test_urls_and_file_paths_survive_hostile_noise(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = (
        "Read https://internal.example.com/runbooks/payments?mode=full and "
        "config/payments/production.yaml.\n\n"
        "Local copy: /Users/dev/repos/app/src/main.py\n\n"
        "Windows copy: C:\\Users\\dev\\app\\settings.json\n\n"
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n"
    )
    result = compress(prompt, make_options())
    assert "https://internal.example.com/runbooks/payments?mode=full" in result.text
    assert "config/payments/production.yaml" in result.text
    assert "/Users/dev/repos/app/src/main.py" in result.text
    assert "C:\\Users\\dev\\app\\settings.json" in result.text
    assert "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" not in result.text


def test_json_document_is_never_rewritten(
    make_options: Callable[..., CompressionOptions],
) -> None:
    document = json.dumps(
        {
            "model": "gpt",
            "notice": "Certainly! As a language model " + "a" * 60,
            "items": [{"name": "alpha", "value": 1}, {"name": "beta", "value": 2}],
        },
        indent=2,
    )
    result = compress(document, make_options(target_tokens=5))
    assert result.structured is True
    assert result.text == document
    assert json.loads(result.text) == json.loads(document)
    assert [stage.name for stage in result.stages] == ["preserve_structure"]


def test_yaml_document_keeps_indentation_and_markers(
    make_options: Callable[..., CompressionOptions],
) -> None:
    document = (
        "---\n"
        "service: payments\n"
        "replicas: 3\n"
        "notes: >\n"
        "  Certainly!   keep this block\n"
        "  aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n"
        "features:\n"
        "  - retries\n"
        "  - tracing\n"
    )
    result = compress(document, make_options(target_tokens=5))
    assert result.structured is True
    assert result.text == document


def test_unicode_text_is_preserved(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = "Café naïve — 東京の天気 🚀\n\nSecond paragraph with emoji ✅.\n"
    result = compress(prompt, make_options())
    assert "Café naïve — 東京の天気 🚀" in result.text
    assert "Second paragraph with emoji ✅." in result.text


def test_crlf_is_normalised_without_touching_code(
    make_options: Callable[..., CompressionOptions],
) -> None:
    prompt = "Line one  \r\n\r\n\r\nLine two\r\n\r\n```txt\r\na   b\r\n```\r\n"
    result = compress(prompt, make_options())
    assert "\r" not in result.text
    assert result.text == "Line one\n\nLine two\n\n```txt\na   b\n```"
