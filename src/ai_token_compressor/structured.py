"""Detection of structured documents that must not be rewritten."""

from __future__ import annotations

import json
import re

_YAML_KEY_RE = re.compile(r"^\s*(?:-\s+)?[A-Za-z_][\w.-]*\s*:(?:\s|$)")
_YAML_TOP_KEY_RE = re.compile(r"^[A-Za-z_][\w.-]*\s*:")
_YAML_LIST_RE = re.compile(r"^\s*-\s+")


def is_structured_document(text: str) -> bool:
    """Return ``True`` for a JSON object/array or a YAML-looking document.

    JSON is detected with :func:`json.loads`. YAML uses a conservative
    heuristic so that indentation, block scalars, and document markers survive
    unchanged. Markdown documents with several ``Key: value`` lines may be
    treated as structured; preserving them verbatim is the safe failure mode.
    """

    if not isinstance(text, str) or not text.strip():
        return False

    stripped = text.strip()
    if stripped[0] in "[{":
        try:
            parsed = json.loads(stripped)
        except (json.JSONDecodeError, ValueError):
            pass
        else:
            return isinstance(parsed, (dict, list))

    return _looks_like_yaml(text)


def _looks_like_yaml(text: str) -> bool:
    meaningful = [
        line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")
    ]
    if not meaningful:
        return False

    has_marker = meaningful[0].strip() == "---"
    if has_marker:
        meaningful = meaningful[1:]
    if not meaningful or not _YAML_TOP_KEY_RE.match(meaningful[0]):
        return False

    if has_marker:
        return True

    key_count = sum(1 for line in meaningful if _YAML_KEY_RE.match(line))
    if key_count >= 2 and key_count / len(meaningful) >= 0.5:
        return True

    # A single key with an indented block, list, or block scalar is still YAML.
    tail = meaningful[1:]
    return bool(tail) and all(line[:1].isspace() or _YAML_LIST_RE.match(line) for line in tail)
