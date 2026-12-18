"""Stock-query unknown-item checks and ambiguous reference phrase resolution."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.interpreter.numbers import NUMBER_EXPR, WORD_NUMBERS
from app.interpreter.units import build_item_candidates, is_unit_word
from app.schemas.responses import ClarificationResult

_WORD_TOKEN_RE = re.compile(r"[a-z0-9\u1200-\u137f]+")
_ONE_RE = re.compile(r"\b(?P<word>ones?)\b", re.IGNORECASE)
_DESC_WORD_RE = re.compile(r"^[A-Za-z]{2,}$")
_LEADING_DETERMINER_RE = re.compile(
    r"(?:^|\s)(?P<det>the|that|this|those|these)\s+$",
    re.IGNORECASE,
)
_LEADING_OF_RE = re.compile(r"(?:^|\s)(?P<of>of)\s+$", re.IGNORECASE)
_LEADING_QTY_RE = re.compile(rf"(?:^|\s)(?:{NUMBER_EXPR})\s+$", re.IGNORECASE)
_BAD_AFTER_ONE_RE = re.compile(
    r"^\s+(?:hundred|thousand|million|birr|etb|br|usd|dollars?|euros?|eur|pounds?|gbp|percent|%)\b",
    re.IGNORECASE,
)

_NON_DESCRIPTOR_WORDS: frozenset[str] = frozenset(WORD_NUMBERS.keys()) | frozenset(
    {
        # Articles / determiners / pronouns
        "a",
        "an",
        "the",
        "that",
        "this",
        "those",
        "these",
        "my",
        "our",
        "your",
        "his",
        "her",
        "their",
        "some",
        "any",
        "no",
        "every",
        "each",
        "all",
        "both",
        "another",
        "other",
        "such",
        "which",
        "what",
        "who",
        "where",
        "when",
        "why",
        "how",
        "many",
        "much",
        "there",
        "i",
        "we",
        "you",
        "he",
        "she",
        "they",
        "me",
        "us",
        "him",
        "them",
        "it",
        # Prepositions / conjunctions
        "of",
        "for",
        "at",
        "to",
        "from",
        "on",
        "in",
        "with",
        "by",
        "as",
        "and",
        "or",
        "but",
        "than",
        "about",
        "into",
        "onto",
        "over",
        "under",
        # Verbs / auxiliaries
        "sold",
        "sell",
        "selling",
        "sale",
        "sales",
        "bought",
        "buy",
        "buying",
        "purchased",
        "purchase",
        "purchases",
        "took",
        "got",
        "get",
        "received",
        "receive",
        "paid",
        "pay",
        "spent",
        "spend",
        "lost",
        "found",
        "damaged",
        "stolen",
        "stole",
        "spoiled",
        "spoil",
        "removed",
        "remove",
        "broke",
        "broken",
        "break",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "are",
        "is",
        "was",
        "were",
        "be",
        "been",
        "being",
        "left",
        "remaining",
        "remain",
        "owe",
        "owes",
        "owed",
        "want",
        "need",
        "mean",
        "meant",
        "save",
        "saved",
        "add",
        "added",
        "record",
        "recorded",
        "stock",
        "stocked",
        "inventory",
        # Number scale / quantifiers / scope / currency / time
        "hundred",
        "thousand",
        "million",
        "few",
        "several",
        "lot",
        "lots",
        "more",
        "less",
        "extra",
        "additional",
        "only",
        "just",
        "also",
        "still",
        "already",
        "very",
        "birr",
        "etb",
        "br",
        "usd",
        "dollar",
        "dollars",
        "eur",
        "euro",
        "euros",
        "gbp",
        "pound",
        "pounds",
        "total",
        "per",
        "apiece",
        "unit",
        "units",
        "piece",
        "pieces",
        "pair",
        "pairs",
        "price",
        "cost",
        "amount",
        "discount",
        "off",
        "percent",
        "today",
        "yesterday",
        "tomorrow",
        "tonight",
        "last",
        "next",
        "customer",
        "client",
        "buyer",
        "someone",
        "somebody",
        "anyone",
        "anybody",
        "everyone",
        "everybody",
        "item",
        "items",
    }
)

_STOCK_QUERY_RES: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\s*how\s+many\s+(?P<item>.+?)\s+do\s+(?:i|we)\s+have"
        r"(?:\s+(?:left|remaining|in\s+stock|available|right\s+now|now|currently|today))?\s*[?!.]*\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*how\s+many\s+(?P<item>.+?)\s+(?:(?:are|is)\s+)?"
        r"(?:left|remaining|in\s+stock|available)"
        r"(?:\s+(?:right\s+now|now|currently|today))?\s*[?!.]*\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*do\s+(?:i|we)\s+have\s+(?:any\s+)?(?P<item>.+?)"
        r"(?:\s+(?:left|remaining|in\s+stock|available|right\s+now|now|currently|today))?\s*[?!.]*\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*have\s+(?:i|we)\s+got\s+(?:any\s+)?(?P<item>.+?)"
        r"(?:\s+(?:left|remaining|in\s+stock|available|right\s+now|now|currently|today))?\s*[?!.]*\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:are|is)\s+there\s+(?:any\s+)?(?P<item>.+?)"
        r"(?:\s+(?:left|remaining|in\s+stock|available|right\s+now|now|currently|today))?\s*[?!.]*\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:(?:are|is)\s+)?(?:any\s+)?(?P<item>.+?)\s+in\s+stock"
        r"(?:\s+(?:right\s+now|now|currently|today))?\s*[?!.]*\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*ስንት\s+(?P<item>.+?)\s+"
        r"(?:አለኝ|አለን|አሉኝ|አሉን|ቀረኝ|ቀረን|ቀሩኝ|ቀሩን|ቀርቷል|ቀርተዋል|አለ|አሉ)\s*[?!.]*\s*$",
    ),
)

_STOCK_QUERY_LEADING_FILLER_RE = re.compile(
    r"^(?:(?:any|of|the|my|our|some|more)\s+)+",
    re.IGNORECASE,
)
_STOCK_QUERY_TRAILING_FILLER_RE = re.compile(
    r"(?:\s+(?:left|remaining|in\s+stock|available|right\s+now|now|currently|today))+$",
    re.IGNORECASE,
)
_NON_STOCK_QUERY_VERB_RE = re.compile(
    r"\b(?:sold|sell|selling|sale|sales|bought|buy|buying|purchased|purchase|purchases|"
    r"spent|spend|spending|expense|expenses|paid|pay|repaid|owe|owes|owed|debt|debts|"
    r"lost|damaged|stolen|spoiled|cost|value|worth|valuation|profit|profits|revenue|margin)\b",
    re.IGNORECASE,
)
_GENERIC_STOCK_WORDS = frozenset(
    {
        "item",
        "items",
        "product",
        "products",
        "good",
        "goods",
        "stock",
        "inventory",
        "thing",
        "things",
        "stuff",
        "anything",
        "something",
        "left",
        "total",
        "all",
        "them",
        "it",
        "more",
        "any",
        "money",
        "cash",
        "customer",
        "customers",
        "one",
        "ones",
        "እቃ",
        "እቃዎች",
        "ክምችት",
    }
)


@dataclass(frozen=True)
class ReferencePhrase:
    """An ambiguous item reference such as 'the blue one' or 'that black one'."""

    full_span: tuple[int, int]
    core_span: tuple[int, int]
    descriptors: tuple[str, ...]
    descriptor_text: str
    singular: bool
    has_leading_of: bool
    has_explicit_qty_before: bool


def is_amharic_language(language: str | None) -> bool:
    return bool(language and language.strip().lower().startswith("am"))


def find_reference_phrase(text: str) -> ReferencePhrase | None:
    """Detect optional 'the'/'that' + one or more descriptors + 'one'/'ones'."""
    if not text:
        return None
    for match in _ONE_RE.finditer(text):
        singular = match.group("word").lower() == "one"
        if singular and _BAD_AFTER_ONE_RE.match(text[match.end() :]) is not None:
            continue

        # Walk backward over contiguous alphabetic descriptor words (up to 4).
        cursor = match.start()
        desc_tokens: list[tuple[str, int]] = []
        while len(desc_tokens) < 4:
            prefix = text[:cursor]
            word_match = re.search(r"([A-Za-z]+)\s+$", prefix)
            if word_match is None:
                break
            word = word_match.group(1)
            lowered = word.lower()
            if not _DESC_WORD_RE.fullmatch(word) or lowered in _NON_DESCRIPTOR_WORDS:
                break
            desc_tokens.append((word, word_match.start(1)))
            cursor = word_match.start(1)

        if not desc_tokens:
            continue

        desc_tokens.reverse()
        descriptors = tuple(tok.lower() for tok, _pos in desc_tokens)
        descriptor_text = " ".join(tok.lower() for tok, _pos in desc_tokens)
        core_start = desc_tokens[0][1]

        det_match = _LEADING_DETERMINER_RE.search(text[:core_start])
        if det_match is not None:
            core_start = det_match.start("det")

        full_start = core_start
        has_leading_of = False
        of_match = _LEADING_OF_RE.search(text[:core_start])
        if of_match is not None:
            full_start = of_match.start("of")
            has_leading_of = True

        has_explicit_qty_before = _LEADING_QTY_RE.search(text[:full_start]) is not None
        return ReferencePhrase(
            full_span=(full_start, match.end()),
            core_span=(core_start, match.end()),
            descriptors=descriptors,
            descriptor_text=descriptor_text,
            singular=singular,
            has_leading_of=has_leading_of,
            has_explicit_qty_before=has_explicit_qty_before,
        )
    return None


def match_reference_candidates(
    ref: ReferencePhrase,
    known_items: Sequence[str],
    recent_items: Sequence[str],
) -> list[str]:
    """Return known_items + recent_items whose name contains every descriptor word."""
    candidates = build_item_candidates(known_items, recent_items)
    matches: list[str] = []
    for candidate in candidates:
        words = set(_WORD_TOKEN_RE.findall(candidate.lower()))
        if all(desc in words for desc in ref.descriptors):
            matches.append(candidate)
    return matches


def rewrite_reference_in_text(
    text: str,
    ref: ReferencePhrase,
    replacement: str,
    *,
    is_query: bool,
) -> str:
    """Replace a detected reference phrase with the chosen item name."""
    start, end = ref.full_span
    if is_query:
        inserted = replacement
    elif ref.singular and not ref.has_explicit_qty_before:
        inserted = f"1 {replacement}"
    else:
        inserted = replacement
    rewritten = text[:start] + inserted + text[end:]
    return re.sub(r"\s{2,}", " ", rewritten).strip()


def _format_or_list(items: Sequence[str], *, conjunction: str = "or") -> str:
    entries = list(items)
    if len(entries) == 1:
        return entries[0]
    if len(entries) == 2:
        return f"{entries[0]} {conjunction} {entries[1]}"
    return ", ".join(entries[:-1]) + f" {conjunction} {entries[-1]}"


def ambiguous_reference_clarification(
    ref: ReferencePhrase,
    matches: Sequence[str],
    language: str = "en",
) -> ClarificationResult:
    """Ask which matching stock item the user meant, with NO 'New item' option."""
    options = list(matches)
    if is_amharic_language(language):
        choices = _format_or_list(options, conjunction="ወይም")
        question = f"የትኛውን {ref.descriptor_text} እቃ ነው ያሉት፦ {choices}?"
    else:
        choices = _format_or_list(options, conjunction="or")
        question = f"Which {ref.descriptor_text} item do you mean: {choices}?"
    return ClarificationResult(
        type="clarification",
        question=question,
        missing_fields=["item"],
        options=options,
    )


def extract_stock_query_item(text: str) -> str | None:
    """Extract the item name from a stock/inventory-quantity question, or None."""
    stripped = text.strip()
    if not stripped:
        return None
    if _NON_STOCK_QUERY_VERB_RE.search(stripped) is not None:
        return None
    for pattern in _STOCK_QUERY_RES:
        match = pattern.match(stripped)
        if match is None:
            continue
        raw = match.group("item").strip(" \t\r\n.,!?:;\"'")
        raw = _STOCK_QUERY_LEADING_FILLER_RE.sub("", raw)
        raw = _STOCK_QUERY_TRAILING_FILLER_RE.sub("", raw)
        candidate = re.sub(r"\s+", " ", raw).strip(" \t\r\n.,!?:;\"'")
        if not candidate or len(candidate) > 80:
            return None
        if candidate.lower() in _GENERIC_STOCK_WORDS or is_unit_word(candidate):
            return None
        if _NON_STOCK_QUERY_VERB_RE.search(candidate) is not None:
            return None
        if find_reference_phrase(stripped) is not None:
            return None
        return candidate
    return None


def rewrite_stock_query_item(query: str, old_item: str, new_item: str) -> str:
    """Replace the extracted stock-query item name with a canonical candidate."""
    pattern = re.compile(rf"(?<!\w){re.escape(old_item)}(?!\w)", re.IGNORECASE)
    if pattern.search(query) is not None:
        return pattern.sub(lambda _m: new_item, query, count=1)
    return query


def ambiguous_stock_typo_clarification(
    item: str,
    matches: Sequence[str],
    language: str = "en",
) -> ClarificationResult:
    """Ask which stock item the user meant for a stock query (NO 'New item' option)."""
    options = list(matches)
    if is_amharic_language(language):
        choices = _format_or_list(options, conjunction="ወይም")
        question = f'"{item}" በክምችትዎ ውስጥ አልተገኘም። {choices} ነው ያሉት?'
    else:
        choices = _format_or_list(options, conjunction="or")
        question = f'I don\'t see "{item}" in your stock. Did you mean {choices}?'
    return ClarificationResult(
        type="clarification",
        question=question,
        missing_fields=["item"],
        options=options,
    )


def unknown_stock_query_clarification(item: str, language: str = "en") -> ClarificationResult:
    """Inform the user that the queried item has never been added to stock."""
    if is_amharic_language(language):
        question = (
            f'"{item}" ገና ወደ ክምችትዎ አልተጨመረም፣ ስለዚህ ምንም የለዎትም። '
            "ሲገዙ ይንገሩኝ እና እጨምርልዎታለሁ።"
        )
    else:
        question = (
            f"You haven't added {item} to your stock yet, so you don't have any. "
            "When you buy some, tell me and I'll add them."
        )
    return ClarificationResult(
        type="clarification",
        reply_kind="info",
        missing_fields=["item"],
        question=question,
    )
