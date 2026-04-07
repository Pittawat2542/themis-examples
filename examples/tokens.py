from __future__ import annotations

import json
import math
import re
from typing import Any

_WORD_OR_SYMBOL_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def normalize_prompt_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=True, sort_keys=True)


def estimate_text_tokens(text: str) -> int:
    if not text:
        return 0

    total = 0
    for piece in _WORD_OR_SYMBOL_RE.findall(text):
        if piece.isalnum() or "_" in piece:
            total += max(1, math.ceil(len(piece) / 4))
        else:
            total += 1
    return total
