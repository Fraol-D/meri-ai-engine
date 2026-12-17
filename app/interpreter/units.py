"""Unit words that modify a quantity and must never be treated as an item name."""

from __future__ import annotations

import re
from collections.abc import Iterable

MAX_KNOWN_ITEMS = 200
MAX_RECENT_ITEMS = 20
MAX_ITEM_NAME_LEN = 80
MAX_ITEM_OPTIONS = 5

UNIT_WORD_LIST: tuple[str, ...] = (
    "pair",
    "pairs",
    "pc",
    "pcs",
    "piece",
    "pieces",
    "unit",
    "units",
    "item",
    "items",
    "kg",
    "kgs",
    "kilo",
    "kilos",
    "gram",
    "grams",
    "g",
    "liter",
    "liters",
    "litre",
    "litres",
    "l",
    "box",
    "boxes",
    "dozen",
    "dozens",
    "pack",
    "packs",
    "packet",
    "packets",
    "carton",
    "cartons",
    "set",
    "sets",
    "bundle",
    "bundles",
    "roll",
    "rolls",
    "meter",
    "meters",
    "metre",
    "metres",
)

UNIT_WORDS: frozenset[str] = frozenset(UNIT_WORD_LIST)

_UNIT_ALT = "|".join(sorted(UNIT_WORDS, key=len, reverse=True))
# Leading "<unit> of <item>" (works with or without a preceding quantity).
UNIT_OF_PREFIX_RE = re.compile(rf"^(?P<unit>{_UNIT_ALT})\s+of\s+", re.IGNORECASE)
# Leading "<unit> [of] <item>" directly after a quantity.
UNIT_AFTER_QTY_PREFIX_RE = re.compile(rf"^(?P<unit>{_UNIT_ALT})(?:\s+of)?\s+", re.IGNORECASE)
# Bare "<unit>" or "<unit> of" with nothing after it.
UNIT_ONLY_RE = re.compile(rf"^(?P<unit>{_UNIT_ALT})(?:\s+of)?$", re.IGNORECASE)


def _clean(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip(" \t\r\n.,!?:;\"'")


def is_unit_word(value: str | None) -> bool:
    """Return True when value is solely a unit word (with optional trailing 'of')."""
    if not value:
        return False
    cleaned = _clean(value)
    if not cleaned:
        return False
    return UNIT_ONLY_RE.fullmatch(cleaned) is not None


def strip_unit_from_item(
    value: str,
    *,
    after_quantity: bool = False,
) -> tuple[str | None, str | None]:
    """Strip a leading unit word from a candidate item phrase.

    Returns ``(item_or_none, detected_unit_or_none)``. When the entire phrase
    is only a unit word (e.g. ``"pair"`` or ``"pairs of"``), returns
    ``(None, unit)`` so a unit is never promoted into an item name.
    """
    cleaned = _clean(value)
    if not cleaned:
        return None, None
    only = UNIT_ONLY_RE.fullmatch(cleaned)
    if only is not None:
        return None, only.group("unit").lower()
    pattern = UNIT_AFTER_QTY_PREFIX_RE if after_quantity else UNIT_OF_PREFIX_RE
    match = pattern.match(cleaned)
    if match is None:
        return cleaned, None
    unit = match.group("unit").lower()
    remainder = _clean(cleaned[match.end() :])
    if not remainder or is_unit_word(remainder):
        return None, unit
    return remainder, unit


def sanitize_context_items(
    raw: object,
    *,
    max_entries: int,
    max_length: int = MAX_ITEM_NAME_LEN,
) -> list[str]:
    """Trim context item strings, drop invalid entries, and cap total count."""
    if raw is None or not isinstance(raw, (list, tuple)):
        return []
    result: list[str] = []
    for entry in raw:
        if not isinstance(entry, str):
            continue
        cleaned = re.sub(r"\s+", " ", entry).strip()
        if not cleaned or len(cleaned) > max_length:
            continue
        if is_unit_word(cleaned):
            continue
        result.append(cleaned)
        if len(result) >= max_entries:
            break
    return result


def canonical_item_key(name: str) -> str:
    """Case-insensitive and singular/plural-insensitive key for item deduplication."""
    cleaned = re.sub(r"\s+", " ", name).strip().lower()
    if not cleaned:
        return ""
    words = cleaned.split(" ")
    words[-1] = _singular_word(words[-1])
    return " ".join(words)


def _singular_word(word: str) -> str:
    if len(word) > 3 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("sses", "shes", "ches", "xes", "zes")):
        return word[:-2]
    if len(word) > 2 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def build_item_candidates(
    recent_items: Iterable[str] = (),
    known_items: Iterable[str] = (),
) -> list[str]:
    """Return deduplicated candidates (recent_items first, then known_items)."""
    candidates: list[str] = []
    seen: set[str] = set()
    for source in (recent_items, known_items):
        for entry in source:
            if not isinstance(entry, str):
                continue
            cleaned = re.sub(r"\s+", " ", entry).strip()
            if not cleaned or len(cleaned) > MAX_ITEM_NAME_LEN or is_unit_word(cleaned):
                continue
            key = canonical_item_key(cleaned)
            if not key or key in seen:
                continue
            seen.add(key)
            candidates.append(cleaned)
    return candidates
