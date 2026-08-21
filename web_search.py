"""Optional web lookup through DuckDuckGo — free, no API key.

Every failure mode (no internet, rate limit, package missing) returns an empty
list instead of raising. The app is offline-first: web results are a bonus,
never a dependency.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

log = logging.getLogger(__name__)

_UNAVAILABLE_HINT = "Web search unavailable — local knowledge se bata raha hoon."


@dataclass
class WebResult:
    title: str
    snippet: str
    url: str


def available() -> bool:
    try:
        import ddgs  # noqa: F401
    except ImportError:
        return False
    return True


def search(query: str, max_results: int = 4, timeout: int = 10) -> list[WebResult]:
    """Return results, or [] on any failure. Never raises."""
    if not query.strip():
        return []
    try:
        from ddgs import DDGS
    except ImportError:
        log.info("ddgs not installed; skipping web search")
        return []

    try:
        with DDGS(timeout=timeout) as client:
            rows = list(client.text(query, max_results=max_results))
    except Exception as exc:  # noqa: BLE001 - offline, rate limits, DNS, all the same
        log.info("Web search failed (%s): %s", type(exc).__name__, exc)
        return []

    results: list[WebResult] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        results.append(WebResult(
            title=str(row.get("title", "")).strip(),
            snippet=str(row.get("body") or row.get("snippet") or "").strip(),
            url=str(row.get("href") or row.get("url") or "").strip(),
        ))
    return [r for r in results if r.title or r.snippet]


def as_context(results: list[WebResult], limit: int = 1400) -> str:
    if not results:
        return ""
    blocks = [
        f"[{r.title}]\n{r.snippet}\nSource: {r.url}" for r in results
    ]
    return ("WEB RESULTS (outside the document — label them as such):\n\n"
            + "\n\n".join(blocks))[:limit]


def unavailable_note() -> str:
    return _UNAVAILABLE_HINT
