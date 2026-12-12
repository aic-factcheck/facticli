from __future__ import annotations

from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


def normalize_text_list(values: list[str], max_items: int = 8) -> list[str]:
    """Strip, drop empties, dedupe case-insensitively, and cap a list of short texts."""
    normalized: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = " ".join(value.split())
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(text)
        if len(normalized) >= max(1, max_items):
            break
    return normalized


def normalize_source_url(url: str) -> str:
    stripped = url.strip()
    if not stripped:
        return ""

    try:
        parts = urlsplit(stripped)
    except ValueError:
        return stripped.lower()

    filtered_query = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith("utm_")
    ]
    normalized_query = urlencode(filtered_query, doseq=True)
    normalized_path = parts.path.rstrip("/")

    return urlunsplit(
        (
            parts.scheme.lower(),
            parts.netloc.lower(),
            normalized_path,
            normalized_query,
            "",
        )
    )
