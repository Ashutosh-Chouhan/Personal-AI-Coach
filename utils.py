"""Small shared helpers."""

from __future__ import annotations

import json
import re

_FENCE = re.compile(r"```(?:json)?\s*(.+?)```", re.S)


def extract_json(raw: str) -> dict:
    """Salvage a JSON object from model output that may carry stray prose.

    Ollama's `format="json"` usually makes this unnecessary, but small models
    still occasionally wrap the object in a markdown fence or a sentence.
    """
    text = (raw or "").strip()

    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("Model ne valid JSON nahi diya.") from None
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError("Model ne valid JSON nahi diya.") from exc

    if not isinstance(parsed, dict):
        raise ValueError("Model ne JSON object ki jagah kuch aur diya.")
    return parsed
