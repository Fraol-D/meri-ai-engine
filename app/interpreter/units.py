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


def _close_edit_distance(a: str, b: str) -> int | None:
    if not a or not b:
        return None
    min_len = min(len(a), len(b))
    max_len = max(len(a), len(b))
    if min_len < 3:
        return None
    dist = damerau_levenshtein(a, b)
    if max_len <= 4:
        return dist if dist <= 1 else None
    if dist <= 2 and dist / max_len <= 0.4:
        return dist
    return None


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


def find_close_item_matches(
    item: str,
    candidates: Iterable[str],
    *,
    max_matches: int = MAX_CLOSE_ITEM_MATCHES,
) -> list[str]:
    """Return up to ``max_matches`` close existing candidates for an unknown item."""
    item_raw = re.sub(r"\s+", " ", item).strip().lower()
    item_key = canonical_item_key(item)
    if not item_raw or not item_key:
        return []
    item_tokens = _significant_tokens(item_raw)
    item_token_forms = {
        form
        for token in item_tokens
        if len(token) >= 2
        for form in (token, _singular_word(token))
    }
    scored: list[tuple[tuple[int, float, int], str]] = []
    for index, candidate in enumerate(candidates):
        cand_raw = re.sub(r"\s+", " ", candidate).strip().lower()
        cand_key = canonical_item_key(candidate)
        if not cand_raw or not cand_key or cand_key == item_key:
            continue
        cand_tokens = _significant_tokens(cand_raw)
        cand_token_forms = {
            form
            for token in cand_tokens
            if len(token) >= 2
            for form in (token, _singular_word(token))
        }

        dists = [
            d
            for d in (
                _close_edit_distance(item_raw, cand_raw),
                _close_edit_distance(item_key, cand_key),
            )
            if d is not None
        ]
        full_dist = min(dists) if dists else None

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
        has_token_overlap = bool(item_token_forms & cand_token_forms)
        token_prefix = any(
            shared_prefix_len(it, ct) >= 3
            for it in item_tokens
            if len(it) >= 3
            for ct in cand_tokens
            if len(ct) >= 3
        )
        single_token_edit = len(item_tokens) == 1 and any(
            (
                _close_edit_distance(item_tokens[0], ct) == 1
                or _close_edit_distance(_singular_word(item_tokens[0]), _singular_word(ct)) == 1
            )
            for ct in cand_tokens
            if len(ct) >= 4
        )

        tier: int | None = None
        if full_dist == 1 or exact_prefix:
            tier = 0
        elif full_dist == 2 or (has_token_overlap and prefix_full >= 3):
            tier = 1
        elif prefix_full >= 3 or has_token_overlap or token_prefix or single_token_edit:
            tier = 2

        if tier is None:
            continue
        ratio = SequenceMatcher(None, item_key, cand_key).ratio()
        scored.append(((tier, -ratio, index), candidate))

    scored.sort(key=lambda entry: entry[0])
    return [candidate for _rank, candidate in scored[:max_matches]]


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
