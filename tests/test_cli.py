"""Tests for the command-line interface."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

from ai_token_compressor import __version__
from ai_token_compressor.cli import main


def invoke(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    stdin: str = "",
) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))


def test_cli_reads_stdin_and_writes_stdout(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    invoke(
        monkeypatch,
        ["--tokenizer", "heuristic"],
        "Certainly! The deploy is ready.\n\nI hope this helps.\n",
    )
    assert main(["--tokenizer", "heuristic"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "The deploy is ready.\n"
    assert captured.err == ""


def test_cli_reads_file_and_writes_output_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = tmp_path / "prompt.txt"
    destination = tmp_path / "compressed.txt"
    source.write_text("Certainly! Line one.\n\nI hope this helps.\n", encoding="utf-8")
    code = main(
        [
            str(source),
            "--tokenizer",
            "heuristic",
            "--output",
            str(destination),
        ]
    )
    assert code == 0
    assert destination.read_text(encoding="utf-8") == "Line one."
    assert capsys.readouterr().out == ""


def test_cli_json_report_contains_stats_and_text(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    invoke(
        monkeypatch,
        ["--json", "--tokenizer", "heuristic"],
        "Certainly! Alpha   beta.\n\nI hope this helps.\n",
    )
    assert main(["--json", "--tokenizer", "heuristic"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["text"] == "Alpha beta."
    assert payload["before_tokens"] > payload["after_tokens"]
    assert payload["savings_percent"] > 0
    assert payload["stages"][0]["name"] == "whitespace"
    assert payload["tokenizer"] == "heuristic"


def test_cli_human_report_goes_to_stderr(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    invoke(
        monkeypatch,
        ["--report", "--tokenizer", "heuristic"],
        "Certainly! Alpha   beta.\n",
    )
    assert main(["--report", "--tokenizer", "heuristic"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "Alpha beta.\n"
    assert "tokenizer: heuristic" in captured.err
    assert "tokens:" in captured.err
    assert "% saved" in captured.err
    assert "stages:" in captured.err
    assert "reasons:" in captured.err


def test_cli_target_tokens_is_reported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    prompt = "\n\n".join(
        [
            "First paragraph with several words for the token counter.",
            "Second paragraph with several more words for the token counter.",
            "Third paragraph with additional words that can be dropped.",
        ]
    )
    invoke(
        monkeypatch,
        ["--json", "--target-tokens", "20", "--tokenizer", "heuristic"],
        prompt,
    )
    assert main(["--json", "--target-tokens", "20", "--tokenizer", "heuristic"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["target_tokens"] == 20
    assert payload["after_tokens"] <= 20


def test_cli_keep_and_strip_code_flags(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = tmp_path / "prompt.txt"
    source.write_text("Before\n\n```txt\necho hi\n```\n\nAfter", encoding="utf-8")

    assert main([str(source), "--tokenizer", "heuristic", "--keep-code"]) == 0
    kept = capsys.readouterr().out
    assert "echo hi" in kept

    assert main([str(source), "--tokenizer", "heuristic", "--strip-code"]) == 0
    stripped = capsys.readouterr().out
    assert "echo hi" not in stripped
    assert stripped.strip() == "Before\n\nAfter"


def test_cli_missing_file_returns_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["/definitely/not/a/file.txt", "--tokenizer", "heuristic"])
    captured = capsys.readouterr()
    assert code == 2
    assert "error: cannot read" in captured.err
    assert captured.out == ""


def test_cli_negative_target_returns_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    invoke(monkeypatch, ["--target-tokens", "-1"], "hello")
    code = main(["--target-tokens", "-1", "--tokenizer", "heuristic"])
    captured = capsys.readouterr()
    assert code == 2
    assert "target_tokens" in captured.err


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_cli_rejects_unknown_tokenizer() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--tokenizer", "bogus"])
    assert exc.value.code == 2
