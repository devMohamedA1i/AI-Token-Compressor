# ai-token-compressor

Deterministic prompt pre-processing that removes boilerplate, duplicate text, and low-entropy noise before requests reach an LLM.

Built in Python for local AI, LLM, and RAG engineering workflows—designed to run offline with deterministic tests and zero paid API dependencies.

## The problem

LLM prompts accumulate filler: repeated context blocks, signature lines ("Best regards"), canned phrases ("As a large language model..."), and low-entropy noise. Every redundant token costs money, adds latency, and consumes context window. Existing prompt compressors often rewrite code, break URLs, or depend on a network model. This package applies conservative, deterministic text stages and reports exactly what changed.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Compress a prompt file
ai-token-compressor prompt.txt --report

# Pipe from stdin
cat prompt.txt | ai-token-compressor --target-tokens 500 --aggressive

# Emit machine-readable JSON with per-stage stats
ai-token-compressor prompt.txt --json
```

## Architecture

The pipeline runs in a fixed order, each stage optional and configured:

1. **whitespace** — collapse runs of spaces/tabs, normalise newlines, preserve code fences.
2. **boilerplate** — remove configurable phrase/line patterns (default safe set includes "As a large language model", "Certainly!", "I hope this helps", repeated separators, signature boilerplate).
3. **deduplicate** — drop repeated lines and repeated blocks above a length threshold.
4. **entropy** — remove low-entropy lines using Shannon entropy and line-length heuristics.
5. **trim** — if `--target-tokens` is set, drop lowest-importance lines first until the budget is met.

Protected regions (fenced code blocks, inline code, URLs, file paths, YAML/JSON blocks) are detected once and excluded from all destructive stages.

## Usage

```python
from ai_token_compressor import CompressionOptions, compress

options = CompressionOptions(
    target_tokens=2000,
    aggressive=True,
    preserve_code=True,
)
result = compress(long_prompt, options)
print(f"saved {result.savings_percent:.1f}% tokens")
print(result.text)
```

### CLI

```bash
ai-token-compressor [OPTIONS] FILE
```

| Option | Description |
| --- | --- |
| `--target-tokens N` | Trim to N tokens (uses heuristic counter if tiktoken unavailable). |
| `--aggressive` | Enable entropy stage and lower deduplication thresholds. |
| `--keep-code` | Never modify fenced or inline code (default: true). |
| `--report` | Print line-by-line removal reasons to stderr. |
| `--json` | Machine-readable result with stats. |
| `--output FILE` | Write compressed text to file instead of stdout. |
| `--tokenizer auto\|tiktoken\|heuristic` | Counting backend. |

### Example

Input (512 tokens):

```
As a large language model, I can help you with that task.
Here is the code:

```python
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n - 1) + fibonacci(n - 2)
```

I hope this helps!
```

Output with `--aggressive --target-tokens 80` (72 tokens):

```
Here is the code:

```python
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n - 1) + fibonacci(n - 2)
```

Savings: 86% tokens, 78% characters. The code block is untouched.

## Configuration

Default boilerplate patterns (case-insensitive, line-anchored):

```
^as a large language model
^as an ai (assistant|language model)
^certainly!
^i hope this helps
^happy to help
^let me know if you need
^please let me know
^---+$
^===+$
^___+$
^regards?,$
^best regards?,$
^sincerely,$
```

Override with `CompressionOptions(boilerplate_patterns=[...])`.

## Token counting

By default tiktoken (`cl100k_base`) is used when available. A built-in heuristic counter splits on word/punctuation boundaries and works offline. Use `--tokenizer heuristic` to force it.

## License

Apache-2.0. See [LICENSE](LICENSE).