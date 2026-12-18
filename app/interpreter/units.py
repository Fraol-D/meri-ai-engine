"""Unit words that modify a quantity and must never be treated as an item name."""

from __future__ import annotations

import re
from collections.abc import Iterable
from difflib import SequenceMatcher

MAX_KNOWN_ITEMS = 200
MAX_RECENT_ITEMS = 20
MAX_ITEM_NAME_LEN = 80
MAX_ITEM_OPTIONS = 5
MAX_CLOSE_ITEM_MATCHES = 4
MAX_FALLBACK_ITEM_OPTIONS = 3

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
    "crate",
    "crates",
    "sack",
    "sacks",
    "bag",
    "bags",
    "tray",
    "trays",
    "case",
    "cases",
    "bale",
    "bales",
    "dozen",
    "dozens",
    "gross",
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
    "ደርዘን",
    "ካርቶን",
    "ሳጥን",
    "ጆንያ",
    "እሽግ",
)

UNIT_WORDS: frozenset[str] = frozenset(UNIT_WORD_LIST)

EXACT_COUNT_UNITS: dict[str, int] = {
    "dozen": 12,
    "dozens": 12,
    "ደርዘን": 12,
    "gross": 144,
}
HALF_DOZEN_COUNT = 6

CONTAINER_UNIT_LIST: tuple[str, ...] = (
    "crate",
    "crates",
    "carton",
    "cartons",
    "box",
    "boxes",
    "sack",
    "sacks",
    "bag",
    "bags",
    "bundle",
    "bundles",
    "pack",
    "packs",
    "packet",
    "packets",
    "tray",
    "trays",
    "case",
    "cases",
    "bale",
    "bales",
    "ካርቶን",
    "ሳጥን",
    "ጆንያ",
    "እሽግ",
)
CONTAINER_UNITS: frozenset[str] = frozenset(CONTAINER_UNIT_LIST)
ETHIOPIC_CONTAINER_UNITS: frozenset[str] = frozenset({"ካርቶን", "ሳጥን", "ጆንያ", "እሽግ"})

_CONTAINER_SINGULAR: dict[str, str] = {
    "crate": "crate",
    "crates": "crate",
    "carton": "carton",
    "cartons": "carton",
    "box": "box",
    "boxes": "box",
    "sack": "sack",
    "sacks": "sack",
    "bag": "bag",
    "bags": "bag",
    "bundle": "bundle",
    "bundles": "bundle",
    "pack": "pack",
    "packs": "pack",
    "packet": "packet",
    "packets": "packet",
    "tray": "tray",
    "trays": "tray",
    "case": "case",
    "cases": "case",
    "bale": "bale",
    "bales": "bale",
    "ካርቶን": "ካርቶን",
    "ሳጥን": "ሳጥን",
    "ጆንያ": "ጆንያ",
    "እሽግ": "እሽግ",
}
_CONTAINER_PLURAL: dict[str, str] = {
    "crate": "crates",
    "carton": "cartons",
    "box": "boxes",
    "sack": "sacks",
    "bag": "bags",
    "bundle": "bundles",
    "pack": "packs",
    "packet": "packets",
    "tray": "trays",
    "case": "cases",
    "bale": "bales",
    "ካርቶን": "ካርቶን",
    "ሳጥን": "ሳጥን",
    "ጆንያ": "ጆንያ",
    "እሽግ": "እሽግ",
}


def singular_container_unit(unit: str) -> str:
    """Return the singular display form of a container unit word."""
    key = unit.strip().lower()
    return _CONTAINER_SINGULAR.get(key, key)


def plural_container_unit(unit: str) -> str:
    """Return the plural display form of a container unit word."""
    sing = singular_container_unit(unit)
    return _CONTAINER_PLURAL.get(sing, sing)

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


_WORD_RE = re.compile(r"[a-z0-9\u1200-\u137f]+")
_CANDIDATE_STOPWORDS = frozenset({"a", "an", "and", "for", "in", "of", "on", "or", "the", "to"})
_FUZZY_IGNORE_WORDS = UNIT_WORDS | frozenset(
    {
        "about",
        "after",
        "all",
        "amount",
        "and",
        "apiece",
        "been",
        "birr",
        "bought",
        "broke",
        "broken",
        "buy",
        "cost",
        "costing",
        "damaged",
        "dollar",
        "dollars",
        "each",
        "etb",
        "euro",
        "euros",
        "for",
        "found",
        "from",
        "have",
        "just",
        "less",
        "lost",
        "many",
        "more",
        "much",
        "paid",
        "per",
        "pound",
        "pounds",
        "price",
        "prices",
        "sell",
        "sold",
        "some",
        "spent",
        "stock",
        "stocked",
        "that",
        "the",
        "this",
        "today",
        "total",
        "usd",
        "very",
        "were",
        "with",
        "yesterday",
        "ሸጥኩ",
        "ሸጥኩኝ",
        "ሸጨ",
        "ገዛሁ",
        "ገዛን",
        "ብር",
        "እያንዳንዱ",
        "በአንዱ",
        "በጠቅላላ",
        "ጠቅላላ",
        "ዛሬ",
        "ትናንት",
        "ትላንት",
    }
)


def normalize_known_items_total(value: object) -> int | None:
    """Accept a non-negative integer total; ignore invalid values."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    return None


def _tokens_match(cand_token: str, text_token: str) -> bool:
    if text_token == cand_token:
        return True
    cand_sing = _singular_word(cand_token)
    text_sing = _singular_word(text_token)
    if cand_sing == text_sing:
        return True
    if (
        text_token in _FUZZY_IGNORE_WORDS
        or text_sing in _FUZZY_IGNORE_WORDS
        or text_token.isdigit()
        or cand_token.isdigit()
    ):
        return False
    if len(cand_token) < 4 or len(text_token) < 4:
        return False
    for a in (cand_token, cand_sing):
        for b in (text_token, text_sing):
            if len(a) >= 4 and len(b) >= 4 and SequenceMatcher(None, a, b).ratio() >= 0.8:
                return True
    return False


def candidate_matches_text(candidate: str, text: str) -> bool:
    """Return True when candidate is explicitly mentioned or fuzzily matched in text."""
    if not candidate or not text:
        return False
    text_tokens = _WORD_RE.findall(text.lower())
    if not text_tokens:
        return False
    cand_tokens = _WORD_RE.findall(candidate.lower())
    if not cand_tokens:
        return False
    significant = [token for token in cand_tokens if token not in _CANDIDATE_STOPWORDS]
    if not significant:
        significant = cand_tokens
    if all(any(_tokens_match(ct, tt) for tt in text_tokens) for ct in significant):
        return True
    if len(significant) > 1:
        text_exact = set(text_tokens) | {_singular_word(t) for t in text_tokens}
        for ct in significant:
            ct_sing = _singular_word(ct)
            if (
                len(ct) >= 3
                and not ct.isdigit()
                and ct not in _FUZZY_IGNORE_WORDS
                and ct_sing not in _FUZZY_IGNORE_WORDS
                and (ct in text_exact or ct_sing in text_exact)
            ):
                return True
    return False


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


_TRUNCATED_TOKEN_RE = re.compile(r"\b([a-z]+)(?:\.{2,}|…)", re.IGNORECASE)


def damerau_levenshtein(a: str, b: str) -> int:
    """Return optimal string alignment (Damerau-Levenshtein) edit distance."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev2: list[int] | None = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cb = b[j - 1]
            cost = 0 if ca == cb else 1
            best = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + cost,
            )
            if (
                prev2 is not None
                and i > 1
                and j > 1
                and ca == b[j - 2]
                and a[i - 2] == cb
            ):
                best = min(best, prev2[j - 2] + 1)
            curr[j] = best
        prev2 = prev
        prev = curr
    return prev[lb]


def shared_prefix_len(a: str, b: str) -> int:
    """Return length of the common prefix of two lowercase strings."""
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


def _significant_tokens(value: str) -> list[str]:
    tokens = _WORD_RE.findall(value.lower())
    significant = [token for token in tokens if token not in _CANDIDATE_STOPWORDS]
    return significant or tokens


_COMMON_DISTINCT_WORDS: frozenset[str] = frozenset(
    {
        # Apparel & pluralia-tantum retail nouns
        "shirt",
        "shirts",
        "short",
        "shorts",
        "skirt",
        "skirts",
        "shoe",
        "shoes",
        "sock",
        "socks",
        "hat",
        "hats",
        "cat",
        "cats",
        "cap",
        "caps",
        "cup",
        "cups",
        "coat",
        "coats",
        "boat",
        "boats",
        "boot",
        "boots",
        "book",
        "books",
        "bag",
        "bags",
        "tag",
        "tags",
        "pan",
        "pans",
        "pen",
        "pens",
        "pin",
        "pins",
        "pencil",
        "pencils",
        "soap",
        "soup",
        "rice",
        "ice",
        "mice",
        "milk",
        "silk",
        "salt",
        "malt",
        "tea",
        "pea",
        "peas",
        "oil",
        "soil",
        "jean",
        "jeans",
        "bean",
        "beans",
        "pant",
        "pants",
        "part",
        "parts",
        "belt",
        "belts",
        "bolt",
        "bolts",
        "scarf",
        "scarves",
        "glove",
        "gloves",
        "dress",
        "dresses",
        "jacket",
        "jackets",
        "sweater",
        "sweaters",
        "hoodie",
        "hoodies",
        "sandal",
        "sandals",
        "slipper",
        "slippers",
        "trouser",
        "trousers",
        "watch",
        "watches",
        "glass",
        "glasses",
        "grass",
        "plate",
        "plates",
        "bowl",
        "bowls",
        "knife",
        "knives",
        "spoon",
        "spoons",
        "fork",
        "forks",
        "coffee",
        "sugar",
        "flour",
        "bread",
        "water",
        "juice",
        "soda",
        "beer",
        "wine",
        "butter",
        "cheese",
        "egg",
        "eggs",
        "meat",
        "fish",
        "chicken",
        "honey",
        "jam",
        "cake",
        "cookie",
        "cookies",
        "candy",
        "candies",
        "notebook",
        "notebooks",
        "paper",
        "eraser",
        "ruler",
        "tape",
        "glue",
        "nail",
        "nails",
        "screw",
        "screws",
        "wire",
        "cable",
        "charger",
        "phone",
        "battery",
        "bulb",
        "lamp",
        "lock",
        "locks",
        "key",
        "keys",
        "towel",
        "towels",
        "sheet",
        "sheets",
        "pillow",
        "blanket",
        "chair",
        "table",
        "brush",
        "comb",
        "mirror",
        "candle",
        "candles",
        "match",
        "matches",
        "lighter",
        "umbrella",
        "umbrellas",
        "wallet",
        "wallets",
        "purse",
        "backpack",
        "scissors",
        "sneakers",
        "leggings",
        "tights",
        "boxers",
        "briefs",
        "pajamas",
        "pyjamas",
        "clothes",
        # Common color / size / attribute modifiers
        "red",
        "blue",
        "green",
        "black",
        "white",
        "yellow",
        "brown",
        "gray",
        "grey",
        "pink",
        "purple",
        "orange",
        "gold",
        "silver",
        "beige",
        "navy",
        "small",
        "medium",
        "large",
        "big",
        "long",
        "new",
        "old",
        "hot",
        "cold",
        "dark",
        "light",
        "plain",
        "striped",
    }
)


def _collapse_alnum(value: str) -> str:
    return re.sub(r"[^a-z0-9\u1200-\u137f]+", "", value.lower())


def _is_distinct_known_word_pair(a: str, b: str) -> bool:
    a_low = a.lower()
    b_low = b.lower()
    a_sing = _singular_word(a_low)
    b_sing = _singular_word(b_low)
    if a_low == b_low or a_sing == b_sing:
        return False
    a_known = a_low in _COMMON_DISTINCT_WORDS or a_sing in _COMMON_DISTINCT_WORDS
    b_known = b_low in _COMMON_DISTINCT_WORDS or b_sing in _COMMON_DISTINCT_WORDS
    return a_known and b_known


def _close_edit_distance(a: str, b: str) -> int | None:
    if not a or not b:
        return None
    if _is_distinct_known_word_pair(a, b):
        return None
    min_len = min(len(a), len(b))
    max_len = max(len(a), len(b))
    if min_len < 3:
        return None
    dist = damerau_levenshtein(a, b)
    if dist == 0:
        return 0
    if len(a) == len(b) == 3 and sorted(a) != sorted(b):
        return None
    if len(a) == len(b) == 4 and a[0] != b[0] and sorted(a) != sorted(b):
        return None
    if max_len <= 4:
        return dist if dist <= 1 else None
    if dist <= 2 and dist / max_len <= 0.4:
        if dist == 2 and max_len == 5:
            if (
                a[0] != b[0]
                and sorted(a) != sorted(b)
                and SequenceMatcher(None, a, b).ratio() < 0.6
            ):
                return None
        return dist
    return None


def _token_typo_distance(a: str, b: str) -> int | None:
    a_low = a.lower()
    b_low = b.lower()
    a_sing = _singular_word(a_low)
    b_sing = _singular_word(b_low)
    if a_low == b_low or a_sing == b_sing:
        return 0
    if _is_distinct_known_word_pair(a_low, b_low):
        return None
    dists = [
        d
        for d in (
            _close_edit_distance(a_low, b_low),
            _close_edit_distance(a_sing, b_sing),
        )
        if d is not None
    ]
    return min(dists) if dists else None


def find_exact_item_match(item: str, candidates: Iterable[str]) -> str | None:
    """Return the first candidate matching item (case and singular/plural insensitive)."""
    target_key = canonical_item_key(item)
    if not target_key:
        return None
    for candidate in candidates:
        if canonical_item_key(candidate) == target_key:
            return candidate
    return None


_ETHIOPIC_RE = re.compile(r"[\u1200-\u137F]")

# Small, explicit Amharic -> English shop-item alias table (including common
# plural and definite suffixed forms). Used only to link an Amharic item to an
# unambiguously matching known/recent English inventory item; never fuzzy-matched.
AMHARIC_ITEM_ALIASES: dict[str, tuple[str, ...]] = {
    # shirt
    "ሸሚዝ": ("shirt",),
    "ሸሚዞች": ("shirt",),
    "ሸሚዙ": ("shirt",),
    "ሸሚዞቹ": ("shirt",),
    # shoe
    "ጫማ": ("shoe",),
    "ጫማዎች": ("shoe",),
    "ጫማው": ("shoe",),
    "ጫማዎቹ": ("shoe",),
    # trousers / pants
    "ሱሪ": ("trousers", "pants"),
    "ሱሪዎች": ("trousers", "pants"),
    "ሱሪው": ("trousers", "pants"),
    "ሱሪዎቹ": ("trousers", "pants"),
    # bag
    "ቦርሳ": ("bag",),
    "ቦርሳዎች": ("bag",),
    "ቦርሳው": ("bag",),
    "ቦርሳዎቹ": ("bag",),
    # soap
    "ሳሙና": ("soap",),
    "ሳሙናዎች": ("soap",),
    "ሳሙናው": ("soap",),
    "ሳሙናዎቹ": ("soap",),
    # sugar
    "ስኳር": ("sugar",),
    "ስኳሮች": ("sugar",),
    "ስኳሩ": ("sugar",),
    # coffee
    "ቡና": ("coffee",),
    "ቡናዎች": ("coffee",),
    "ቡናው": ("coffee",),
    # oil
    "ዘይት": ("oil",),
    "ዘይቶች": ("oil",),
    "ዘይቱ": ("oil",),
    # bread
    "ዳቦ": ("bread",),
    "ዳቦዎች": ("bread",),
    "ዳቦው": ("bread",),
    "ዳቦዎቹ": ("bread",),
    # notebook
    "ደብተር": ("notebook",),
    "ደብተሮች": ("notebook",),
    "ደብተሩ": ("notebook",),
    "ደብተሮቹ": ("notebook",),
    # pen
    "ብዕር": ("pen",),
    "ብዕሮች": ("pen",),
    "ብዕሩ": ("pen",),
    "ብዕሮቹ": ("pen",),
    "እስክሪብቶ": ("pen",),
    "እስክሪብቶዎች": ("pen",),
    "እስክሪብቶው": ("pen",),
    "እስክሪብቶዎቹ": ("pen",),
    "እስክርቢቶ": ("pen",),
    "እስክርቢቶዎች": ("pen",),
    "እስክርቢቶው": ("pen",),
    "እስክርቢቶዎቹ": ("pen",),
    # water
    "ውሃ": ("water",),
    "ውኃ": ("water",),
    "ውሃዎች": ("water",),
    "ውኃዎች": ("water",),
    "ውሃው": ("water",),
    "ውኃው": ("water",),
    # common shop staples
    "ካልሲ": ("sock",),
    "ካልሲዎች": ("sock",),
    "ካልሲው": ("sock",),
    "ካልሲዎቹ": ("sock",),
    "ጃኬት": ("jacket",),
    "ጃኬቶች": ("jacket",),
    "ጃኬቱ": ("jacket",),
    "ጃኬቶቹ": ("jacket",),
    "ወተት": ("milk",),
    "ወተቱ": ("milk",),
    "ሩዝ": ("rice",),
    "ሩዙ": ("rice",),
    "ጨው": ("salt",),
    "ጨዉ": ("salt",),
    "ሻይ": ("tea",),
    "ሻዩ": ("tea",),
    "እርሳስ": ("pencil",),
    "እርሳሶች": ("pencil",),
    "እርሳሱ": ("pencil",),
    "እርሳሶቹ": ("pencil",),
}


def resolve_amharic_item_alias(item: str, candidates: Iterable[str]) -> str | None:
    """Resolve an Amharic item via explicit alias when exactly one candidate matches.

    Returns ``None`` when ``item`` is not an Amharic alias, when an exact
    candidate already exists for ``item``, or when zero or more than one
    distinct candidate matches the alias.
    """
    cleaned = re.sub(r"\s+", " ", item).strip()
    if not cleaned or _ETHIOPIC_RE.search(cleaned) is None:
        return None
    aliases = AMHARIC_ITEM_ALIASES.get(cleaned)
    if not aliases:
        return None
    cand_list = list(candidates)
    if not cand_list:
        return None
    if find_exact_item_match(cleaned, cand_list) is not None:
        return None
    alias_keys = {key for alias in aliases if (key := canonical_item_key(alias))}
    if not alias_keys:
        return None
    matched_by_key: dict[str, str] = {}
    for candidate in cand_list:
        key = canonical_item_key(candidate)
        if key in alias_keys and key not in matched_by_key:
            matched_by_key[key] = candidate
    if len(matched_by_key) == 1:
        return next(iter(matched_by_key.values()))
    return None


def _score_close_candidates(
    item: str,
    candidates: Iterable[str],
) -> list[tuple[int, bool, float, int, str]]:
    """Score existing candidates against an unknown item.

    Returns tuples of ``(tier, is_strong_typo, -ratio, index, candidate)``:
    - tier 0 (strong): edit distance <= 1 (full word, collapsed hyphenated, or
      all-token-aligned multi-word typo with total distance <= 1), or safe prefix.
    - tier 1 (strong): edit distance == 2 (full word or all-token-aligned multi-word).
    - tier 2 (partial): single-word item matching one token of a multi-word candidate.
    """
    item_raw = re.sub(r"\s+", " ", item).strip().lower()
    item_key = canonical_item_key(item)
    if not item_raw or not item_key:
        return []
    item_tokens = _significant_tokens(item_raw)
    item_flat = _collapse_alnum(item_raw)
    item_flat_sing = _singular_word(item_flat)
    scored: list[tuple[int, bool, float, int, str]] = []

    for index, candidate in enumerate(candidates):
        cand_raw = re.sub(r"\s+", " ", candidate).strip().lower()
        cand_key = canonical_item_key(candidate)
        if not cand_raw or not cand_key or cand_key == item_key:
            continue
        cand_tokens = _significant_tokens(cand_raw)
        cand_flat = _collapse_alnum(cand_raw)
        cand_flat_sing = _singular_word(cand_flat)

        tier: int | None = None
        is_strong_typo = False

        if len(item_tokens) == 1 and len(cand_tokens) == 1:
            if _is_distinct_known_word_pair(item_tokens[0], cand_tokens[0]):
                continue
            dist = _token_typo_distance(item_tokens[0], cand_tokens[0])
            if dist is not None:
                tier = 0 if dist <= 1 else 1
                is_strong_typo = True
            else:
                prefix_full = max(
                    shared_prefix_len(item_raw, cand_raw),
                    shared_prefix_len(item_key, cand_key),
                )
                exact_prefix = prefix_full >= 3 and (
                    cand_raw.startswith(item_raw)
                    or item_raw.startswith(cand_raw)
                    or cand_key.startswith(item_key)
                    or item_key.startswith(cand_key)
                )
                if exact_prefix:
                    tier = 0
                    is_strong_typo = True
        elif len(item_tokens) >= 2 and len(cand_tokens) >= 2:
            if len(item_tokens) == len(cand_tokens):
                pair_dists = [
                    _token_typo_distance(it, ct)
                    for it, ct in zip(item_tokens, cand_tokens, strict=True)
                ]
                if all(d is not None for d in pair_dists):
                    total_dist = sum(d for d in pair_dists if d is not None)
                    tier = 0 if total_dist <= 1 else 1
                    is_strong_typo = True
            if tier is None and ("-" in cand_raw or "-" in item_raw):
                flat_dist = _token_typo_distance(item_flat, cand_flat)
                if flat_dist is not None and flat_dist <= 1:
                    tier = 0
                    is_strong_typo = True
        elif len(item_tokens) == 1 and len(cand_tokens) >= 2:
            # Check collapsed hyphenated/compound match first (e.g. "tshrit" -> "t-shirt").
            flat_dist: int | None = None
            if "-" in cand_raw or len(item_flat) >= 5:
                flat_dist = _token_typo_distance(item_flat, cand_flat)
            if flat_dist is not None and flat_dist <= 1:
                tier = 0
                is_strong_typo = True
            else:
                token = item_tokens[0]
                token_sing = _singular_word(token)
                exact_overlap = any(
                    token == ct or token_sing == _singular_word(ct)
                    for ct in cand_tokens
                    if len(ct) >= 2
                )
                typo_overlap = any(
                    (
                        len(ct) >= 4
                        and not _is_distinct_known_word_pair(token, ct)
                        and (d := _token_typo_distance(token, ct)) is not None
                        and d <= 1
                    )
                    for ct in cand_tokens
                )
                if exact_overlap or typo_overlap:
                    tier = 2
                    is_strong_typo = False
        elif len(item_tokens) >= 2 and len(cand_tokens) == 1:
            if (
                item_flat == cand_flat
                or item_flat_sing == cand_flat_sing
                or (
                    len(cand_flat) >= 5
                    and (d := _token_typo_distance(item_flat, cand_flat)) is not None
                    and d <= 1
                )
            ):
                tier = 0
                is_strong_typo = True

        if tier is None:
            continue
        ratio = max(
            SequenceMatcher(None, item_key, cand_key).ratio(),
            SequenceMatcher(None, item_flat_sing, cand_flat_sing).ratio(),
        )
        scored.append((tier, is_strong_typo, -ratio, index, candidate))

    scored.sort(key=lambda entry: (entry[0], entry[2], entry[3]))
    return scored


def find_close_item_matches(
    item: str,
    candidates: Iterable[str],
    *,
    max_matches: int = MAX_CLOSE_ITEM_MATCHES,
) -> list[str]:
    """Return up to ``max_matches`` close existing candidates for an unknown item."""
    scored = _score_close_candidates(item, candidates)
    strong = [entry for entry in scored if entry[1]]
    pool = strong if strong else scored
    return [entry[4] for entry in pool[:max_matches]]


def find_strong_typo_matches(
    item: str,
    candidates: Iterable[str],
    *,
    max_matches: int = MAX_CLOSE_ITEM_MATCHES,
) -> list[str]:
    """Return strong full-item typo matches (excludes secondary partial overlaps)."""
    scored = [entry for entry in _score_close_candidates(item, candidates) if entry[1]]
    return [entry[4] for entry in scored[:max_matches]]


def find_stock_query_typo_matches(
    item: str,
    candidates: Iterable[str],
    *,
    max_matches: int = MAX_CLOSE_ITEM_MATCHES,
) -> list[str]:
    """Return best-tier close typo matches for a stock query.

    When strong full-item matches exist (tier 0 or 1), only the best strong tier
    is returned so an unambiguous full-word typo (e.g. ``shirst`` -> ``shirts``)
    beats secondary multi-word overlaps (``blue shirts``). When only tier-2
    partial matches exist (e.g. ``shrt`` with ``blue shirts`` and ``red shirts``),
    all tied matches are returned so the user can disambiguate.
    """
    scored = _score_close_candidates(item, candidates)
    if not scored:
        return []
    best_tier = scored[0][0]
    best = [entry for entry in scored if entry[0] == best_tier]
    return [entry[4] for entry in best[:max_matches]]


def _candidate_text_score(
    candidate: str,
    text: str,
    text_tokens: list[str],
    text_exact: set[str],
    truncated_prefixes: tuple[str, ...],
) -> int:
    cand_tokens = _significant_tokens(candidate)
    if not cand_tokens:
        return 0
    if all(
        ct in text_exact or _singular_word(ct) in text_exact
        for ct in cand_tokens
    ):
        return 3
    if candidate_matches_text(candidate, text):
        return 2
    cand_lower = candidate.lower()
    for prefix in truncated_prefixes:
        if not prefix:
            continue
        if cand_lower.startswith(prefix) or any(ct.startswith(prefix) for ct in cand_tokens):
            return 1
    return 0


def text_candidate_matches(
    candidates: Iterable[str],
    text: str,
    *,
    truncated_prefix: str | None = None,
) -> list[str]:
    """Return candidates that best match ``text`` (tied equally at the top score)."""
    cand_list = list(candidates)
    if not cand_list or not text:
        return []
    text_tokens = _WORD_RE.findall(text.lower())
    text_exact = set(text_tokens) | {_singular_word(t) for t in text_tokens}
    prefixes: list[str] = []
    if truncated_prefix:
        cleaned_prefix = re.sub(r"\s+", " ", truncated_prefix).strip().lower()
        if cleaned_prefix:
            prefixes.append(cleaned_prefix)
    for match in _TRUNCATED_TOKEN_RE.finditer(text):
        token = match.group(1).lower()
        if token and token not in _FUZZY_IGNORE_WORDS and token not in prefixes:
            prefixes.append(token)
    prefix_tuple = tuple(prefixes)

    scored: list[tuple[str, int]] = []
    best_score = 0
    for candidate in cand_list:
        score = _candidate_text_score(
            candidate,
            text,
            text_tokens,
            text_exact,
            prefix_tuple,
        )
        if score > 0:
            scored.append((candidate, score))
            if score > best_score:
                best_score = score
    if best_score == 0:
        return []
    return [candidate for candidate, score in scored if score == best_score]
