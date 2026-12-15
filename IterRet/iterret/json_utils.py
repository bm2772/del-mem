
from __future__ import annotations

import json
import re
from typing import Any, Dict

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def parse_json_object(raw: str) -> Dict[str, Any]:
    if not raw or not isinstance(raw, str):
        return {}

    candidates = [raw.strip()]

    fence_match = _FENCE_RE.search(raw)
    if fence_match:
        candidates.append(fence_match.group(1).strip())

    # Fall back to the widest brace-delimited substring (handles preamble /
    # trailing commentary around an otherwise-valid object).
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(raw[start:end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return {}


def salvage_json_fields(raw: str, keys) -> Dict[str, Any]:
    """Recover whole fields from a JSON object that was cut off mid-way.

    Meant for replies truncated at the token cap (e.g. a model that keeps
    repeating entries of one list until it runs out of budget). For each key,
    a complete value is returned as-is; a list cut off part-way keeps the
    elements that were completed before the cut; anything else is skipped.
    """
    if not raw or not isinstance(raw, str):
        return {}
    dec = json.JSONDecoder()
    out: Dict[str, Any] = {}
    for key in keys:
        m = re.search(r'"%s"\s*:\s*' % re.escape(key), raw)
        if not m:
            continue
        pos = m.end()
        try:
            out[key], _ = dec.raw_decode(raw, pos)
            continue
        except json.JSONDecodeError:
            pass
        if pos >= len(raw) or raw[pos] != "[":
            continue
        items, pos = [], pos + 1
        while True:
            while pos < len(raw) and raw[pos] in " \t\r\n,":
                pos += 1
            if pos >= len(raw) or raw[pos] == "]":
                break
            try:
                item, pos = dec.raw_decode(raw, pos)
            except json.JSONDecodeError:
                break
            items.append(item)
        out[key] = items
    return out
