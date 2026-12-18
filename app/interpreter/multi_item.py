"""Detect and evaluate multi-item sale/purchase utterances and their continuations."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal

from app.interpreter.normalization import (
    ArithmeticSafetyError,
    apply_discount,
    find_concrete_dates,
    multiply_unit_price,
    to_json_number,
)
from app.interpreter.numbers import NUMBER_EXPR, WORD_NUMBERS
from app.interpreter.references import is_amharic_language
from app.interpreter.rules import (
    _YESTERDAY_DATE_RE,
    CURRENCY_RE,
    Evidence,
    analyze,
)
from app.interpreter.units import (
    build_item_candidates,
    find_exact_item_match,
    normalize_known_items_total,
    resolve_amharic_item_alias,
)
from app.schemas.responses import ClarificationResult

_LETTER = r"[A-Za-z\u1200-\u137F]"
_LEADING_TRADE_RE = re.compile(
    r"^\s*(?:(?:today|yesterday|earlier\s+today|tonight|ዛሬ|ትናንት|ትላንት)\s*,?\s+)?"
    r"(?:(?:i|we)\s+(?:just\s+|have\s+|had\s+)?)?"
    r"(?P<verb>sold|sell|selling|bought|buy|buying|purchased|purchase|stock(?:ed|ing)?\s+in)\s+"
    r"(?P<body>.+?)\s*[.!?]*\s*$",
    re.IGNORECASE | re.DOTALL,
)
_REPEATED_VERB_RE = re.compile(
    r"^(?:(?:also|then)\s+)?"
    r"(?:(?:i|we)\s+(?:just\s+|also\s+)?)?"
    r"(?:sold|sell|selling|bought|buy|buying|purchased|purchase|stock(?:ed|ing)?\s+in)\s+",
    re.IGNORECASE,
)
_TRAILING_AM_TRADE_RE = re.compile(
    r"^\s*(?:(?:ዛሬ|ትናንት|ትላንት|ትናንትና|ትላንትና)\s+)?"
    r"(?P<body>.+?)\s+"
    r"(?P<verb>ሸጥኩኝ|ሸጥኩ|ሸጨ|ሸጬ|ሸጥን|ገዛሁኝ|ገዛሁ|ገዛን)"
    r"\s*[.!?።]*\s*$",
    re.DOTALL,
)
_AM_PURCHASE_VERBS = frozenset({"ገዛሁኝ", "ገዛሁ", "ገዛን"})
_SEGMENT_SEP_RE = re.compile(
    r"(?:\s*,\s+(?:and\s+(?:then\s+)?|then\s+|plus\s+)?|"
    r"\s+and\s+then\s+|"
    r"\s+(?:and|plus|then|እና)\s+|"
    r"\s*&\s*)",
    re.IGNORECASE,
)
_SEGMENT_START_RE = re.compile(
    rf"^(?P<qty>{NUMBER_EXPR})\s+(?P<first_word>{_LETTER}[\w\u1200-\u137F'-]*)",
    re.IGNORECASE,
)
_SCALE_BEFORE_AND_RE = re.compile(r"\b(?:hundred|thousand|million)\s*$", re.IGNORECASE)
_NON_ITEM_AFTER_QTY = frozenset(
    {
        "birr",
        "etb",
        "br",
        "ethiopian",
        "usd",
        "dollar",
        "dollars",
        "eur",
        "euro",
        "euros",
        "gbp",
        "pound",
        "pounds",
        "kes",
        "kenyan",
        "shilling",
        "shillings",
        "ብር",
        "ዶላር",
        "ዩሮ",
        "ፓውንድ",
        "ቅናሽ",
        "ከፈለ",
        "ከፈለኝ",
        "ከፈለች",
        "ከፈለችኝ",
        "ቀረ",
        "ቀረው",
        "each",
        "apiece",
        "total",
        "per",
        "in",
        "all",
        "altogether",
        "for",
        "at",
        "on",
        "to",
        "from",
        "off",
        "discount",
        "percent",
        "cent",
        "paid",
        "owed",
        "owes",
        "remaining",
        "left",
        "was",
        "were",
        "is",
        "are",
        "be",
        "been",
        "had",
        "have",
        "has",
        "got",
        "did",
        "do",
        "does",
        "will",
        "would",
        "cost",
        "costs",
        "day",
        "days",
        "week",
        "weeks",
        "month",
        "months",
        "year",
        "years",
    }
)
_PURCHASE_VERBS = frozenset({"bought", "buy", "buying", "purchased", "purchase"})

_SAVE_EN_RE = re.compile(
    r"^\s*save\s+(?P<qty>\d[\d,]*(?:\.\d+)?)\s+(?P<item>.+?)\s+for\s+"
    r"(?P<amt>\d[\d,]*(?:\.\d+)?)\s+(?P<cur>[A-Za-z]{3})\s*[.!?]*\s*$",
    re.IGNORECASE,
)
_SAVE_AM_RE = re.compile(
    r"^\s*አስቀምጥ\s*[:፦]\s*(?P<qty>\d[\d,]*(?:\.\d+)?)\s+(?P<item>.+?)\s+በ\s+"
    r"(?P<amt>\d[\d,]*(?:\.\d+)?)\s+(?P<cur>[A-Za-z]{3})\s*[.!?።]*\s*$",
)
_READY_EN_RE = re.compile(
    r"Ready to save:\s*(?P<qty>\d[\d,]*(?:\.\d+)?)\s+(?P<item>.+?)\s+for\s+"
    r"(?P<amt>\d[\d,]*(?:\.\d+)?)\s+(?P<cur>[A-Za-z]{3})\.",
    re.IGNORECASE,
)
_READY_AM_RE = re.compile(
    r"ለመመዝገብ ዝግጁ፦\s*(?P<qty>\d[\d,]*(?:\.\d+)?)\s+(?P<item>.+?)\s+በ\s+"
    r"(?P<amt>\d[\d,]*(?:\.\d+)?)\s+(?P<cur>[A-Za-z]{3})።",
)
_CANCEL_REPLY_RE = re.compile(
    r"^\s*(?:cancel|no|nope|never\s*mind|forget\s+it|don'?t\s+save|ሰርዝ|አይ)\s*[.!?።]*\s*$",
    re.IGNORECASE,
)
_CONFIRM_SAVE_REPLY_RE = re.compile(
    r"^\s*(?:yes|yeah|yep|sure|ok|okay|save|save\s+it|አዎ|እሺ|አስቀምጥ)\s*[.!?።]*\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SegmentEvaluation:
    """Evaluation of a single item segment inside a multi-item utterance."""

    raw_text: str
    raw_item: str
    item: str
    quantity: Decimal | None
    amount: Decimal | None
    currency: str
    problems: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_valid(self) -> bool:
        return not self.problems and self.quantity is not None and self.amount is not None


@dataclass(frozen=True)
class MultiItemReply:
    """Result of parsing a user's answer to a multi-item clarification."""

    cancelled: bool = False
    rewritten: str | None = None


def _is_purchase_verb(verb: str) -> bool:
    lowered = verb.strip().lower()
    return (
        lowered in _PURCHASE_VERBS
        or lowered.startswith("stock")
        or verb.strip() in _AM_PURCHASE_VERBS
    )


def _split_trade_segments(text: str) -> tuple[str, str, list[str]] | None:
    """Split a sale/purchase into (event_type, canonical_verb, segments) if >= 2 segments."""
    stripped = text.strip()
    match = _LEADING_TRADE_RE.match(stripped)
    am_verb = False
    if match is None:
        match = _TRAILING_AM_TRADE_RE.match(stripped)
        am_verb = match is not None
    if match is None:
        return None
    raw_verb = match.group("verb").strip()
    event_type = "purchase" if _is_purchase_verb(raw_verb) else "sale"
    if am_verb:
        canonical_verb = "ገዛሁ" if event_type == "purchase" else "ሸጥኩ"
    else:
        canonical_verb = "bought" if event_type == "purchase" else "sold"
    body = match.group("body").strip()

    # First segment must also start with a quantity + item word.
    if _SEGMENT_START_RE.match(body) is None:
        return None

    split_points: list[tuple[int, int]] = []
    for sep in _SEGMENT_SEP_RE.finditer(body):
        sep_text = sep.group(0).strip().lower()
        after = body[sep.end() :].lstrip()
        after_no_verb = _REPEATED_VERB_RE.sub("", after, count=1)
        start_match = _SEGMENT_START_RE.match(after_no_verb)
        if start_match is None:
            continue
        first_word = start_match.group("first_word").lower()
        if first_word in _NON_ITEM_AFTER_QTY:
            continue
        if CURRENCY_RE.fullmatch(first_word) is not None:
            continue
        # Do not split inside compound English number words ("two hundred and fifty").
        qty_token = start_match.group("qty").strip().lower()
        if (
            sep_text == "and"
            and qty_token in WORD_NUMBERS
            and _SCALE_BEFORE_AND_RE.search(body[: sep.start()]) is not None
        ):
            continue
        split_points.append((sep.start(), sep.end()))

    if not split_points:
        return None

    segments: list[str] = []
    cursor = 0
    for start, end in split_points:
        piece = body[cursor:start].strip(" ,;")
        if piece:
            segments.append(_REPEATED_VERB_RE.sub("", piece, count=1).strip())
        cursor = end
    tail = body[cursor:].strip(" ,;")
    if tail:
        segments.append(_REPEATED_VERB_RE.sub("", tail, count=1).strip())

    if len(segments) < 2:
        return None
    return event_type, canonical_verb, segments


def _analyze_segment(seg_text: str, canonical_verb: str) -> Evidence:
    if canonical_verb in {"ሸጥኩ", "ገዛሁ"}:
        return analyze(f"{seg_text} {canonical_verb}")
    return analyze(f"{canonical_verb} {seg_text}")


def is_multi_item_trade_text(text: str) -> bool:
    """Return True when text splits into two or more item segments with qty + item."""
    split = _split_trade_segments(text)
    if split is None:
        return False
    _event_type, canonical_verb, segments = split
    for seg in segments:
        ev = _analyze_segment(seg, canonical_verb)
        if ev.quantity is None or not ev.item:
            return False
    return True


def is_multi_item_question(question: str | None) -> bool:
    if not question:
        return False
    return (
        "i can save one item per message" in question.lower()
        or "በአንድ መልዕክት አንድ እቃ" in question
    )


def _format_qty(value: Decimal) -> str:
    return str(to_json_number(value))


def _format_money(value: Decimal) -> str:
    num = to_json_number(value)
    if isinstance(num, int):
        return f"{num:,}"
    return f"{num:,.2f}".rstrip("0").rstrip(".")


def _evaluate_segment(
    seg_text: str,
    event_type: str,
    canonical_verb: str,
    *,
    item_candidates: Sequence[str],
    has_inventory_knowledge: bool,
    amharic: bool,
) -> SegmentEvaluation | None:
    ev = _analyze_segment(seg_text, canonical_verb)
    if ev.quantity is None or not ev.item:
        return None

    raw_item = ev.item
    problems: list[str] = []

    if ev.negative_quantity or ev.quantity < 0:
        problems.append("ብዛቱ አሉታዊ መሆን አይችልም" if amharic else "quantity can't be negative")
    elif ev.quantity == 0 or ev.vague_quantity:
        problems.append("ብዛቱ ከ0 በላይ መሆን አለበት" if amharic else "quantity must be more than 0")

    amount: Decimal | None = None
    if ev.negative_amount or (ev.money is not None and ev.money < 0):
        problems.append("ዋጋው አሉታዊ መሆን አይችልም" if amharic else "price can't be negative")
    elif ev.money is None or ev.vague_amount:
        problems.append("ዋጋ አልተጠቀሰም" if amharic else "no price given")
    elif ev.money == 0:
        problems.append("ዋጋው ከ0 በላይ መሆን አለበት" if amharic else "price must be more than 0")
    else:
        if ev.amount_scope == "unit" and ev.quantity > 0:
            try:
                amount = multiply_unit_price(ev.quantity, ev.money)
            except ArithmeticSafetyError:
                problems.append("ዋጋው ትክክል አይደለም" if amharic else "price is not valid")
        else:
            amount = ev.money

        if amount is not None and ev.discount_type is not None and ev.discount_value is not None:
            try:
                if ev.discount_type == "percent":
                    amount = apply_discount(amount, percent=ev.discount_value)
                elif ev.discount_type == "fixed":
                    amount = apply_discount(amount, fixed=ev.discount_value)
            except ArithmeticSafetyError:
                amount = None
                problems.append("ቅናሹ ትክክል አይደለም" if amharic else "discount is not valid")

    matched = find_exact_item_match(raw_item, item_candidates) or resolve_amharic_item_alias(
        raw_item,
        item_candidates,
    )
    if matched is not None:
        resolved_item = matched
    elif event_type == "sale" and has_inventory_knowledge:
        resolved_item = raw_item
        if amharic:
            problems.append(f'"{raw_item}" ገና በክምችትዎ ውስጥ የለም')
        else:
            problems.append(f'"{raw_item}" isn\'t in your stock yet')
    else:
        resolved_item = raw_item

    currency = ev.currency or "ETB"
    return SegmentEvaluation(
        raw_text=seg_text,
        raw_item=raw_item,
        item=resolved_item,
        quantity=ev.quantity,
        amount=amount,
        currency=currency,
        problems=tuple(problems),
    )


def detect_multi_item_trade(
    text: str,
    *,
    known_items: Sequence[str] = (),
    recent_items: Sequence[str] = (),
    known_items_total: int | None = None,
    language: str = "en",
) -> ClarificationResult | None:
    """If text lists 2+ sale/purchase item segments, evaluate each and return ONE clarification."""
    split = _split_trade_segments(text)
    if split is None:
        return None
    event_type, canonical_verb, segments = split
    amharic = is_amharic_language(language)

    normalized_total = normalize_known_items_total(known_items_total)
    item_candidates = build_item_candidates(known_items, recent_items)
    has_inventory_knowledge = normalized_total is not None or bool(item_candidates)

    evaluated: list[SegmentEvaluation] = []
    for seg in segments:
        ev = _evaluate_segment(
            seg,
            event_type,
            canonical_verb,
            item_candidates=item_candidates,
            has_inventory_knowledge=has_inventory_knowledge,
            amharic=amharic,
        )
        if ev is None:
            return None
        evaluated.append(ev)

    valid_segs = [seg for seg in evaluated if seg.is_valid]
    invalid_segs = [seg for seg in evaluated if not seg.is_valid]

    def _invalid_desc(seg: SegmentEvaluation) -> str:
        qty_s = _format_qty(seg.quantity) if seg.quantity is not None else "?"
        reasons = ", ".join(seg.problems)
        return f"{qty_s} {seg.raw_item} ({reasons})"

    def _valid_desc(seg: SegmentEvaluation) -> str:
        assert seg.quantity is not None and seg.amount is not None
        qty_s = _format_qty(seg.quantity)
        amt_s = _format_money(seg.amount)
        if amharic:
            return f"{qty_s} {seg.item} በ {amt_s} {seg.currency}"
        return f"{qty_s} {seg.item} for {amt_s} {seg.currency}"

    if not valid_segs:
        not_saved_str = "; ".join(_invalid_desc(seg) for seg in invalid_segs)
        if amharic:
            question = (
                "በአንድ መልዕክት አንድ እቃ ብቻ ነው መመዝገብ የምችለው፣ "
                f"እና ከእነዚህ እቃዎች ውስጥ አንዱም ገና ሊመዘገብ አይችልም፦ {not_saved_str}። "
                "እባክዎ አንድ እቃ ከትክክለኛ ብዛት እና ዋጋ ጋር እንደገና ይላኩ።"
            )
        else:
            question = (
                "I can save one item per message, and none of these items can be saved yet: "
                f"{not_saved_str}. Please resend one item with a valid quantity and price."
            )
        return ClarificationResult(
            type="clarification",
            question=question,
            missing_fields=["item"],
        )

    first_valid = valid_segs[0]
    other_valid = valid_segs[1:]
    ready_str = _valid_desc(first_valid)
    other_count = len(other_valid) + len(invalid_segs)

    if amharic:
        parts = [
            "በአንድ መልዕክት አንድ እቃ ብቻ ነው መመዝገብ የምችለው።",
            f"ለመመዝገብ ዝግጁ፦ {ready_str}።",
        ]
        if other_valid:
            next_str = "; ".join(_valid_desc(seg) for seg in other_valid)
            parts.append(f"ቀጥሎ ይላኩ፦ {next_str}።")
        if invalid_segs:
            not_saved_str = "; ".join(_invalid_desc(seg) for seg in invalid_segs)
            parts.append(f"አልተመዘገበም፦ {not_saved_str}።")
        parts.append(
            f"{first_valid.item} አሁን ይመዝገብ? ሌላውን እቃ በአዲስ መልዕክት መላክ ይችላሉ።"
        )
        options = [f"አስቀምጥ፦ {ready_str}", "ሰርዝ"]
    else:
        parts = [
            "I can save one item per message.",
            f"Ready to save: {ready_str}.",
        ]
        if other_valid:
            next_str = "; ".join(_valid_desc(seg) for seg in other_valid)
            parts.append(f"Send next: {next_str}.")
        if invalid_segs:
            not_saved_str = "; ".join(_invalid_desc(seg) for seg in invalid_segs)
            parts.append(f"Not saved: {not_saved_str}.")
        other_phrase = (
            "the other item as a new message"
            if other_count == 1
            else "the other items as new messages"
        )
        parts.append(f"Save the {first_valid.item} now? You can send {other_phrase}.")
        options = [f"Save {ready_str}", "Cancel"]

    return ClarificationResult(
        type="clarification",
        question=" ".join(parts),
        missing_fields=["item"],
        options=options,
    )


def multi_item_cancel_clarification(language: str = "en") -> ClarificationResult:
    """Return the info reply when the user cancels a multi-item save offer."""
    question = (
        "እሺ፣ ምንም አልተመዘገበም።"
        if is_amharic_language(language)
        else "Okay, nothing was saved."
    )
    return ClarificationResult(
        type="clarification",
        reply_kind="info",
        missing_fields=["item"],
        question=question,
    )


def _original_event_verb(original: str) -> str:
    match = _LEADING_TRADE_RE.match(original.strip())
    if match is not None and _is_purchase_verb(match.group("verb")):
        return "bought"
    ev = analyze(original)
    if ev.speech == "purchase":
        return "bought"
    return "sold"


def _original_date_suffix(original: str) -> str:
    concrete, invalid, _spans = find_concrete_dates(original)
    if concrete is not None and not invalid:
        return f" on {concrete}"
    if _YESTERDAY_DATE_RE.search(original) is not None:
        return " yesterday"
    return ""


def parse_multi_item_reply(
    original: str,
    answer: str,
    *,
    question: str | None = None,
) -> MultiItemReply | None:
    """Parse 'Save ...' or 'Cancel' replies to a multi-item clarification."""
    is_multi = is_multi_item_question(question) or is_multi_item_trade_text(original)
    if not is_multi:
        return None

    stripped = answer.strip()
    if not stripped:
        return None

    if _CANCEL_REPLY_RE.match(stripped) is not None:
        return MultiItemReply(cancelled=True)

    save_match = _SAVE_EN_RE.match(stripped) or _SAVE_AM_RE.match(stripped)
    if save_match is None and _CONFIRM_SAVE_REPLY_RE.match(stripped) is not None and question:
        save_match = _READY_EN_RE.search(question) or _READY_AM_RE.search(question)

    if save_match is None:
        return None

    qty = save_match.group("qty").strip()
    item = save_match.group("item").strip()
    amt = save_match.group("amt").strip()
    cur = save_match.group("cur").strip().upper()
    verb = _original_event_verb(original)
    date_suffix = _original_date_suffix(original)
    return MultiItemReply(rewritten=f"I {verb} {qty} {item} for {amt} {cur} total{date_suffix}.")
