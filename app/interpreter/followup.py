"""Follow-up corrections against a caller-supplied context.recent_event."""

from __future__ import annotations

import re
from collections.abc import Sequence
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

from app.interpreter.normalization import (
    MAX_AMOUNT,
    MAX_QUANTITY,
    ArithmeticSafetyError,
    addis_yesterday_iso,
    is_future_date,
    multiply_unit_price,
    normalize_currency,
    parse_iso_date,
    scan_concrete_dates,
    to_json_number,
)
from app.interpreter.numbers import NUMBER_EXPR, parse_number
from app.interpreter.raw import Draft
from app.interpreter.rules import (
    _OMITTED_DATE_RE,
    _YESTERDAY_DATE_RE,
    CURRENCY_RE,
    FUTURE_RELATIVE_DATE_RE,
    RELATIVE_DATE_RE,
    TOTAL_RE,
    UNIT_CUE_RE,
    VAGUE_ITEMS,
    analyze,
    detect_bulk_delete_scope,
    is_chitchat,
    is_compound_request,
    is_profit_query,
    is_query,
)
from app.interpreter.units import (
    build_item_candidates,
    canonical_item_key,
    find_exact_item_match,
    is_unit_word,
    resolve_amharic_item_alias,
    strip_unit_from_item,
)
from app.schemas.requests import RecentEvent
from app.schemas.responses import (
    _ALLOWED,
    _REQUIRED,
    ChangeValue,
    ClarificationResult,
    EventData,
    InterpretationResult,
    UpdateEventResult,
)

_CUR = (
    r"(?:\b(?:ethiopian\s+birr|birr|etb|br|us\s+dollars?|dollars?|usd|euros?|eur|"
    r"pounds?|gbp|kenyan\s+shillings?|kes)\b"
    r"|(?<![\u1200-\u137F])(?:ብር|ዶላር|ዩሮ|ፓውንድ)(?![\u1200-\u137F]))"
)
_UNIT_SCOPE = (
    r"(?:\b(?:each(?:\s+one)?|apiece|a\s+piece\b(?!\s+of\b)|unit\s+price|per\s+unit|"
    r"per\s+(?!the\b|our\b|a\b|an\b|this\b|that\b|my\b|your\b|"
    r"dollar\b|dollars\b|usd\b|euro\b|euros\b|eur\b|pound\b|pounds\b|gbp\b|"
    r"kes\b|shilling\b|shillings\b)[A-Za-z]+)\b|"
    r"(?<![\u1200-\u137F])(?:እያንዳንዱ|በአንዱ|ለአንዱ)(?![\u1200-\u137F]))"
)
_TOTAL_SCOPE = (
    r"(?:\b(?:in\s+total|all\s+together|altogether|for\s+all(?:\s+of\s+them)?|"
    r"for\s+both(?:\s+of\s+them)?|total(?:\s+(?:amount|price|cost))?)\b|"
    r"(?<![\u1200-\u137F])(?:በጠቅላላ|ጠቅላላ|በአጠቃላይ|አጠቃላይ)(?![\u1200-\u137F]))"
)

_EN_CUE_PREFIX_RE = re.compile(
    r"^(?:"
    r"no+\b[\s,:-]*|nope\b[\s,:-]*|actually\b[\s,:-]*|sorry\b[\s,:-]*|"
    r"wait\b[\s,:-]*|oops\b[\s,:-]*|correction\b[\s,:-]*|instead\b[\s,:-]*|"
    r"i\s+meant\b[\s,:-]*|i\s+mean\b[\s,:-]*|"
    r"(?:let'?s\s+)?(?:make|change|update|set)\s+(?:it|that)\s+(?:to\s+)?|"
    r"make\s+it\s+"
    r")",
    re.IGNORECASE,
)
_AM_CUE_PREFIX_RE = re.compile(
    r"^(?:አይ|ይቅርታ|ቆይ|እንደውም)[\s,:-]*",
)
_AM_SUFFIX_RE = re.compile(
    r"[\s,]+(?:ነው|ናቸው|ነበር|ነበሩ|አድርገው|አድርጊው|ቀይረው)\s*[.!?]*$",
)
_EMPTY_REJECTION_RE = re.compile(
    r"^(?:(?:that|this|it)(?:'s|\s+(?:is|was))?\s+)?"
    r"(?:wrong|incorrect|not\s+right|a\s+mistake|ስህተት)\s*$",
    re.IGNORECASE,
)

# Explicit field-level follow-up patterns
_TOTAL_FIELD_RE = re.compile(
    r"^(?:(?:the\s+)?(?:total|amount)(?:\s+(?:amount|price|cost))?\s+"
    r"(?:is|was|should\s+be|to)\s+|"
    r"(?:make|change|set)\s+(?:the\s+)?(?:total|amount)\s+(?:to\s+)?)"
    rf"(?P<num>{NUMBER_EXPR})(?:\s+(?P<cur>{_CUR}))?(?:\s+{_TOTAL_SCOPE})?\s*$",
    re.IGNORECASE,
)
_UNIT_PRICE_FIELD_RE = re.compile(
    r"^(?:(?:the\s+)?unit\s+(?:price|cost)\s+(?:is|was|should\s+be|to)\s+|"
    r"(?:make|change|set)\s+(?:the\s+)?unit\s+(?:price|cost)\s+(?:to\s+)?)"
    rf"(?P<num>{NUMBER_EXPR})(?:\s+(?P<cur>{_CUR}))?(?:\s+{_UNIT_SCOPE})?\s*$",
    re.IGNORECASE,
)
_GENERIC_PRICE_FIELD_RE = re.compile(
    r"^(?:(?:the\s+)?(?:price|cost)\s+(?:is|was|should\s+be|to)\s+|"
    r"(?:make|change|set)\s+(?:the\s+)?(?:price|cost)\s+(?:to\s+)?)"
    rf"(?P<num>{NUMBER_EXPR})(?:\s+(?P<cur>{_CUR}))?(?:\s+(?P<scope>{_UNIT_SCOPE}|{_TOTAL_SCOPE}))?\s*$",
    re.IGNORECASE,
)
_SCOPED_UNIT_RE = re.compile(
    r"^(?:(?:it|that|they|those|these)(?:'s|\s+(?:is|was|were|are|cost|costs))?\s+|(?:at|for)\s+)?"
    rf"(?P<num>{NUMBER_EXPR})(?:\s+(?P<cur>{_CUR}))?\s+{_UNIT_SCOPE}\s*$",
    re.IGNORECASE,
)
_PREFIX_SCOPED_UNIT_RE = re.compile(
    rf"^{_UNIT_SCOPE}\s+(?:(?:is|was|of)\s+)?"
    rf"(?P<num>{NUMBER_EXPR})(?:\s+(?P<cur>{_CUR}))?\s*$",
    re.IGNORECASE,
)
_SCOPED_TOTAL_RE = re.compile(
    r"^(?:(?:it|that|they|those|these)(?:'s|\s+(?:is|was|were|are|cost|costs))?\s+|(?:at|for)\s+)?"
    rf"(?P<num>{NUMBER_EXPR})(?:\s+(?P<cur>{_CUR}))?\s+{_TOTAL_SCOPE}\s*$",
    re.IGNORECASE,
)
_PREFIX_SCOPED_TOTAL_RE = re.compile(
    rf"^{_TOTAL_SCOPE}\s+(?:(?:is|was|of)\s+)?"
    rf"(?P<num>{NUMBER_EXPR})(?:\s+(?P<cur>{_CUR}))?\s*$",
    re.IGNORECASE,
)
_QUANTITY_FIELD_RE = re.compile(
    r"^(?:(?:the\s+)?(?:quantity|qty)\s+(?:is|was|should\s+be|to)\s+|"
    r"(?:make|change|set)\s+(?:the\s+)?(?:quantity|qty)\s+(?:to\s+)?)"
    rf"(?P<num>{NUMBER_EXPR})\s*$",
    re.IGNORECASE,
)
_X_NOT_Y_RE = re.compile(
    r"^(?:(?:it|that)(?:'s|\s+(?:is|was))?\s+)?"
    rf"(?P<new>{NUMBER_EXPR})(?:\s+(?P<cur>{_CUR}))?"
    r"(?:\s+(?P<item>[A-Za-z\u1200-\u137F][\w\u1200-\u137F'-]*))?"
    r"(?:\s*,\s*|\s+)(?:not|instead\s+of)\s+"
    rf"(?P<old>{NUMBER_EXPR})(?:\s+{_CUR})?(?:\s+[A-Za-z\u1200-\u137F][\w\u1200-\u137F'-]*)?\s*$",
    re.IGNORECASE,
)
_NOT_Y_X_RE = re.compile(
    rf"^not\s+(?P<old>{NUMBER_EXPR})(?:\s+{_CUR})?"
    r"(?:\s*,\s*|\s+)(?:(?:i\s+meant?|it(?:'s|\s+(?:is|was))|make\s+it)\s+)?"
    rf"(?P<new>{NUMBER_EXPR})(?:\s+(?P<cur>{_CUR}))?\s*$",
    re.IGNORECASE,
)
_QTY_AND_ITEM_RE = re.compile(
    r"^(?:(?:it|that|they|those)(?:'s|\s+(?:is|was|were|are))?\s+)?"
    rf"(?P<num>{NUMBER_EXPR})\s+(?P<item>[A-Za-z\u1200-\u137F][\w\u1200-\u137F\s'-]{{0,60}}?)\s*$",
    re.IGNORECASE,
)
_BARE_NUM_CUR_RE = re.compile(
    r"^(?:(?:it|that|they)(?:'s|\s+(?:is|was|were|are|should\s+be))?\s+)?"
    rf"(?P<num>{NUMBER_EXPR})(?:\s+(?P<cur>{_CUR}))?\s*$",
    re.IGNORECASE,
)

# Customer / Item / Date / Paid follow-up patterns
_EXPLICIT_CUSTOMER_RE = re.compile(
    r"^(?:(?:the\s+)?customer(?:\s+name)?\s+(?:is|was|should\s+be|to)\s+|"
    r"(?:change|set|update|make)\s+(?:the\s+)?customer\s+(?:to\s+)?|"
    r"(?:sold\s+)?to\s+)"
    r"(?P<name>[A-Za-z\u1200-\u137F][\w\u1200-\u137F'-]*(?:\s+[A-Za-z\u1200-\u137F][\w\u1200-\u137F'-]*)?)\s*$",
    re.IGNORECASE,
)
_EXPLICIT_ITEM_RE = re.compile(
    r"^(?:(?:the\s+)?item\s+(?:is|was|should\s+be|to)\s+|"
    r"(?:change|set|update|make)\s+(?:the\s+)?item\s+(?:to\s+)?)"
    r"(?P<item>[A-Za-z\u1200-\u137F][\w\u1200-\u137F\s'-]{0,60}?)\s*$",
    re.IGNORECASE,
)
_EXPLICIT_DATE_RE = re.compile(
    r"^(?:(?:the\s+)?date\s+(?:is|was|should\s+be|to)\s+|"
    r"(?:change|set|update)\s+(?:the\s+)?date\s+(?:to\s+)?|"
    r"(?:it|that)\s+was\s+(?:on\s+)?|on\s+)"
    r"(?P<rest>.+?)\s*$",
    re.IGNORECASE,
)
_CREDIT_ONLY_RE = re.compile(
    r"^(?:(?:it|that)(?:'s|\s+(?:is|was))?\s+)?"
    r"(?:on\s+credit|on\s+tab|(?:he|she|they|customer)\s+will\s+pay\s+later|will\s+pay\s+later|"
    r"በዱቤ|ዱቤ)\s*$",
    re.IGNORECASE,
)
_PAID_IN_FULL_RE = re.compile(
    r"^(?:(?:it|that|he|she|they|customer|the\s+customer)\s+(?:is|was|has)?\s*)?"
    r"(?:paid\s+in\s+full|fully\s+paid|paid\s+(?:it\s+)?all(?:\s+of\s+it)?|paid\s+everything)\s*$",
    re.IGNORECASE,
)
_PAID_FOLLOWUP_RE = re.compile(
    r"^(?:(?:the\s+)?(?:paid\s+amount|amount\s+paid)\s+(?:is|was|should\s+be|to)\s+|"
    r"(?:change|set|update)\s+(?:the\s+)?(?:paid\s+amount|amount\s+paid)\s+(?:to\s+)?|"
    r"(?:(?:the|a)\s+)?(?:(?P<subj>[A-Za-z\u1200-\u137F][\w\u1200-\u137F'-]*)\s+)?paid\s+)"
    rf"(?P<paid>{NUMBER_EXPR})(?:\s+(?P<cur>{_CUR}))?"
    r"(?:(?:\s*(?:,|and|but)\s*|\s+)(?:(?:he|she|they|customer)\s+)?(?:still\s+)?(?:owes?|owed)\s+"
    rf"(?:(?P<owed>{NUMBER_EXPR})(?:\s+{_CUR})?|(?P<rest>(?:the\s+)?(?:rest|remaining|balance))))?"
    r"(?:\s+instead)?\s*$",
    re.IGNORECASE,
)
_IT_WAS_ENTITY_RE = re.compile(
    r"^(?:(?:it|that)(?:'s|\s+(?:is|was))\s+)"
    r"(?P<article>(?:a|an|the)\s+)?"
    r"(?P<entity>[A-Za-z\u1200-\u137F][\w\u1200-\u137F'-]*(?:\s+[A-Za-z\u1200-\u137F][\w\u1200-\u137F'-]*)?)\s*$",
    re.IGNORECASE,
)
_BARE_ENTITY_WITH_CUE_RE = re.compile(
    r"^(?P<article>(?:a|an|the)\s+)?"
    r"(?P<entity>[A-Za-z\u1200-\u137F][\w\u1200-\u137F'-]*(?:\s+[A-Za-z\u1200-\u137F][\w\u1200-\u137F'-]*)?)\s*$",
    re.IGNORECASE,
)

_ENTITY_STOP_WORDS = frozenset(
    {
        "yes",
        "no",
        "nope",
        "ok",
        "okay",
        "sure",
        "thanks",
        "thank",
        "hello",
        "hi",
        "hey",
        "wrong",
        "right",
        "correct",
        "incorrect",
        "mistake",
        "total",
        "each",
        "apiece",
        "credit",
        "tab",
        "customer",
        "client",
        "buyer",
        "someone",
        "somebody",
        "he",
        "she",
        "they",
        "him",
        "her",
        "them",
        "me",
        "us",
        "i",
        "we",
        "it",
        "that",
        "this",
        "today",
        "tonight",
        "yesterday",
        "tomorrow",
        "nothing",
        "none",
        "cancel",
        "nevermind",
    }
)
_PAID_SUBJECT_STOP = frozenset(
    {"he", "she", "they", "customer", "client", "buyer", "it", "that", "someone", "somebody"}
)
_FULL_NEW_EVENT_START_RE = re.compile(
    r"^\s*(?:i|we)\s+(?:just\s+|have\s+|had\s+)?"
    r"(?:sold|bought|spent|lost|found|owe|paid|purchased|stocked\s+in)\b",
    re.IGNORECASE,
)


def _dec(value: int | float | Decimal | None) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    return Decimal(str(value))


def _quantize_money(value: Decimal) -> Decimal:
    exponent = value.as_tuple().exponent
    if isinstance(exponent, int) and exponent < -2:
        return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return value


def _recompute_amount_for_qty(recent: RecentEvent, new_qty: Decimal) -> Decimal | None:
    if recent.unit_price is not None and recent.unit_price > 0:
        try:
            return multiply_unit_price(new_qty, _dec(recent.unit_price) or Decimal(0))
        except ArithmeticSafetyError:
            return None
    if (
        recent.amount is not None
        and recent.amount > 0
        and recent.quantity is not None
        and recent.quantity > 0
    ):
        old_amt = _dec(recent.amount)
        old_qty = _dec(recent.quantity)
        if old_amt is None or old_qty is None or old_qty <= 0:
            return None
        try:
            computed = _quantize_money((old_amt * new_qty) / old_qty)
        except InvalidOperation:
            return None
        if not computed.is_finite() or computed <= 0 or computed > MAX_AMOUNT:
            return None
        return computed
    return None


def _recompute_amount_for_unit_price(recent: RecentEvent, unit_price: Decimal) -> Decimal | None:
    if recent.quantity is None or recent.quantity <= 0:
        return None
    qty = _dec(recent.quantity)
    if qty is None or qty <= 0:
        return None
    try:
        return multiply_unit_price(qty, unit_price)
    except ArithmeticSafetyError:
        return None


def _effective_unit_price(recent: RecentEvent) -> Decimal | None:
    if recent.unit_price is not None and recent.unit_price > 0:
        return _dec(recent.unit_price)
    if (
        recent.amount is not None
        and recent.amount > 0
        and recent.quantity is not None
        and recent.quantity > 0
    ):
        old_amt = _dec(recent.amount)
        old_qty = _dec(recent.quantity)
        if old_amt is not None and old_qty is not None and old_qty > 0:
            return old_amt / old_qty
    return None


def _strip_followup_cues(raw: str) -> tuple[str, bool, bool]:
    """Strip leading/trailing English & Amharic correction cues.

    Returns ``(stripped_body, had_cue, had_amharic_suffix)``.
    """
    piece = raw.strip().rstrip(".!? ")
    had_cue = False
    had_am_suffix = False
    prev = None
    while piece != prev:
        prev = piece
        m_en = _EN_CUE_PREFIX_RE.match(piece)
        if m_en is not None:
            piece = piece[m_en.end() :].strip()
            had_cue = True
            continue
        m_am = _AM_CUE_PREFIX_RE.match(piece)
        if m_am is not None:
            piece = piece[m_am.end() :].strip()
            had_cue = True
            continue
    m_suf = _AM_SUFFIX_RE.search(piece)
    if m_suf is not None:
        piece = piece[: m_suf.start()].strip()
        had_am_suffix = True
    return piece, had_cue, had_am_suffix


def _base_event_data(recent: RecentEvent) -> dict[str, ChangeValue]:
    allowed = _ALLOWED[recent.event_type]
    raw_dump = recent.model_dump()
    data: dict[str, ChangeValue] = {}
    for key in allowed:
        val = raw_dump.get(key)
        if val is not None:
            data[key] = val
    if recent.event_type in {
        "sale",
        "sale_return",
        "purchase",
        "expense",
        "customer_debt",
        "debt_payment",
    }:
        if "currency" not in data:
            data["currency"] = "ETB"
    return data


def _singular(noun: str) -> str:
    if " of " in noun:
        head, tail = noun.split(" of ", 1)
        return f"{_singular(head)} of {tail}"
    if noun.endswith("sses"):
        return noun[:-2]
    if len(noun) > 2 and noun.endswith("s") and not noun.endswith("ss"):
        return noun[:-1]
    return noun


def _format_human_field(field: str) -> str:
    if field == "paid_amount":
        return "amount paid"
    return field


def _format_value_with_currency(field: str, value: ChangeValue, currency: str | None) -> str:
    if value is None:
        return "none"
    if field in {"amount", "paid_amount"} and currency:
        return f"{value} {currency}"
    return str(value)


def _build_message(
    changes: dict[str, dict[str, ChangeValue]],
    currency: str | None,
) -> str:
    parts: list[str] = []
    for field, delta in changes.items():
        label = _format_human_field(field)
        old_val = delta["from"]
        new_val = delta["to"]
        if old_val is None:
            parts.append(f"{label} to {_format_value_with_currency(field, new_val, currency)}")
        else:
            parts.append(
                f"{label} from {old_val} to {_format_value_with_currency(field, new_val, currency)}"
            )
    if len(parts) == 1:
        return f"Updated {parts[0]}."
    if len(parts) == 2:
        return f"Updated {parts[0]} and {parts[1]}."
    return "Updated " + ", ".join(parts[:-1]) + f", and {parts[-1]}."


def _finalize_update(
    recent: RecentEvent,
    updates: dict[str, ChangeValue],
) -> InterpretationResult:
    base = _base_event_data(recent)
    allowed = _ALLOWED[recent.event_type]
    required = _REQUIRED[recent.event_type]

    updated = dict(base)
    changes: dict[str, dict[str, ChangeValue]] = {}

    for key, new_val in updates.items():
        if key not in allowed:
            return ClarificationResult(
                type="clarification",
                question="What would you like to change on that record?",
                missing_fields=["intent"],
            )
        old_val = base.get(key)
        if old_val != new_val:
            changes[key] = {"from": old_val, "to": new_val}
            if new_val is None:
                updated.pop(key, None)
            else:
                updated[key] = new_val

    if not changes:
        first_field = next(iter(updates.keys()), "value")
        first_val = updates.get(first_field)
        label = _format_human_field(first_field)
        return ClarificationResult(
            type="clarification",
            question=f"The {label} is already {first_val}. What would you like to change?",
            missing_fields=["intent"],
        )

    # Check required fields are present in updated data.
    missing_req = [req for req in sorted(required) if updated.get(req) is None]
    if missing_req:
        return ClarificationResult(
            type="clarification",
            question=(
                "Some details are missing from the previous record. "
                "Please state the full transaction."
            ),
            missing_fields=missing_req,
        )

    # Sale paid_amount / unpaid validation.
    if recent.event_type == "sale":
        amt = _dec(updated.get("amount"))  # type: ignore[arg-type]
        paid = _dec(updated.get("paid_amount"))  # type: ignore[arg-type]
        currency = str(updated.get("currency") or "ETB")
        if amt is None or amt <= 0:
            return ClarificationResult(
                type="clarification",
                question="Please provide a valid positive amount for the sale.",
                missing_fields=["amount"],
            )
        if paid is not None:
            if paid < 0:
                return ClarificationResult(
                    type="clarification",
                    question="Please provide a valid non-negative amount paid.",
                    missing_fields=["amount"],
                )
            if paid > amt:
                return ClarificationResult(
                    type="clarification",
                    question=(
                        f"The amount paid ({to_json_number(paid)} {currency}) cannot exceed "
                        f"the total ({to_json_number(amt)} {currency}). How much was paid?"
                    ),
                    missing_fields=["amount"],
                )
            unpaid = amt - paid
            if unpaid > 0 and not updated.get("customer"):
                return ClarificationResult(
                    type="clarification",
                    question=f"Who owes the remaining {to_json_number(unpaid)} {currency}?",
                    missing_fields=["customer"],
                )

    currency_str = str(updated.get("currency")) if updated.get("currency") else None
    message = _build_message(changes, currency_str)
    try:
        return UpdateEventResult(
            type="update_event",
            event_id=recent.id,
            event_type=recent.event_type,
            data=EventData(**updated),
            changes=changes,  # type: ignore[arg-type]
            message=message,
        )
    except ValueError:
        return ClarificationResult(
            type="clarification",
            question="What would you like to change on that record?",
            missing_fields=["intent"],
        )


def _resolve_updated_item(
    raw_item: str,
    known_items: Sequence[str],
    recent_items: Sequence[str],
) -> str | None:
    stripped, _unit = strip_unit_from_item(raw_item, after_quantity=True)
    if not stripped or is_unit_word(stripped) or stripped.lower() in VAGUE_ITEMS:
        return None
    candidates = build_item_candidates(recent_items, known_items)
    alias = resolve_amharic_item_alias(stripped, candidates)
    if alias is not None:
        return alias
    return stripped


def _parse_currency_opt(raw_cur: str | None) -> str | None:
    if not raw_cur:
        return None
    return normalize_currency(raw_cur)


def _apply_quantity_update(
    recent: RecentEvent,
    new_qty: Decimal,
    *,
    new_item: str | None = None,
) -> InterpretationResult:
    if not new_qty.is_finite() or abs(new_qty) > MAX_QUANTITY:
        return ClarificationResult(
            type="clarification",
            question="Please provide a valid quantity.",
            missing_fields=["quantity"],
        )
    if recent.event_type in {"sale", "purchase", "sale_return"}:
        if new_qty <= 0:
            return ClarificationResult(
                type="clarification",
                question=(
                    "Quantity must be greater than zero. "
                    "Please provide a valid positive quantity."
                ),
                missing_fields=["quantity"],
            )
        new_amt = _recompute_amount_for_qty(recent, new_qty)
        if new_amt is None:
            return ClarificationResult(
                type="clarification",
                question="What should the updated total amount be?",
                missing_fields=["amount"],
            )
        updates: dict[str, ChangeValue] = {
            "quantity": to_json_number(new_qty),
            "amount": to_json_number(new_amt),
        }
        if new_item and canonical_item_key(new_item) != canonical_item_key(recent.item or ""):
            updates["item"] = new_item
        return _finalize_update(recent, updates)

    if recent.event_type == "inventory_adjustment":
        if new_qty == 0:
            return ClarificationResult(
                type="clarification",
                question="Please provide a non-zero quantity.",
                missing_fields=["quantity"],
            )
        signed_qty = new_qty.copy_abs()
        if recent.quantity is not None and recent.quantity < 0:
            signed_qty = -signed_qty
        updates = {"quantity": to_json_number(signed_qty)}
        if new_item and canonical_item_key(new_item) != canonical_item_key(recent.item or ""):
            updates["item"] = new_item
        return _finalize_update(recent, updates)

    return ClarificationResult(
        type="clarification",
        question="This record does not have a quantity. What would you like to change?",
        missing_fields=["intent"],
    )


def _apply_unit_price_update(
    recent: RecentEvent,
    unit_price: Decimal,
    currency: str | None = None,
) -> InterpretationResult:
    if not unit_price.is_finite() or unit_price <= 0 or unit_price > MAX_AMOUNT:
        return ClarificationResult(
            type="clarification",
            question="Please provide a valid positive price.",
            missing_fields=["amount"],
        )
    if recent.event_type not in {"sale", "purchase", "sale_return"}:
        return ClarificationResult(
            type="clarification",
            question="What should the updated total amount be?",
            missing_fields=["amount"],
        )
    new_amt = _recompute_amount_for_unit_price(recent, unit_price)
    if new_amt is None:
        return ClarificationResult(
            type="clarification",
            question="What is the quantity so I can calculate the updated total?",
            missing_fields=["quantity"],
        )
    updates: dict[str, ChangeValue] = {"amount": to_json_number(new_amt)}
    if currency is not None:
        updates["currency"] = currency
    return _finalize_update(recent, updates)


def _apply_total_update(
    recent: RecentEvent,
    total_amt: Decimal,
    currency: str | None = None,
) -> InterpretationResult:
    if not total_amt.is_finite() or total_amt <= 0 or total_amt > MAX_AMOUNT:
        return ClarificationResult(
            type="clarification",
            question="Please provide a valid positive amount.",
            missing_fields=["amount"],
        )
    if "amount" not in _ALLOWED[recent.event_type]:
        return ClarificationResult(
            type="clarification",
            question="This record does not have an amount. What would you like to change?",
            missing_fields=["intent"],
        )
    updates: dict[str, ChangeValue] = {"amount": to_json_number(total_amt)}
    if currency is not None:
        updates["currency"] = currency
    return _finalize_update(recent, updates)


def _ambiguous_price_clarification(
    recent: RecentEvent,
    amount_val: Decimal,
    currency_surface: str | None,
) -> ClarificationResult:
    label = str(to_json_number(amount_val))
    if currency_surface:
        label = f"{label} {currency_surface.strip()}"
    item_word = _singular(recent.item or "item")
    return ClarificationResult(
        type="clarification",
        question=f"Is {label} the new total or {label} per {item_word}?",
        missing_fields=["amount_scope"],
        options=["Total", "Each"],
    )


def try_followup_correction(
    text: str,
    recent_event: RecentEvent,
    *,
    known_items: Sequence[str] = (),
    recent_items: Sequence[str] = (),
) -> InterpretationResult | None:
    """Interpret a follow-up correction targeting ``recent_event``, or return ``None``."""
    raw = text.strip()
    if not raw:
        return None
    if (
        is_query(raw)
        or is_chitchat(raw)
        or is_profit_query(raw)
        or is_compound_request(raw)
        or detect_bulk_delete_scope(raw) is not None
    ):
        return None
    if _FULL_NEW_EVENT_START_RE.match(raw) is not None:
        return None
    if analyze(raw).speech == "sale_return":
        return None

    body, had_cue, had_am_suffix = _strip_followup_cues(raw)
    has_any_cue = had_cue or had_am_suffix

    # Explicit rejection with no replacement value (e.g. "No, that's wrong").
    if has_any_cue and (not body or _EMPTY_REJECTION_RE.match(body) is not None):
        return ClarificationResult(
            type="clarification",
            question="What would you like to change on that record?",
            missing_fields=["intent"],
        )

    # 1. Paid / credit follow-up corrections on a sale (checked before speech bailout,
    #    because "he paid 600" or "customer paid 600" would otherwise look like expense/sale).
    if recent_event.event_type == "sale":
        if _CREDIT_ONLY_RE.match(body) is not None:
            return _finalize_update(recent_event, {"paid_amount": 0})
        if _PAID_IN_FULL_RE.match(body) is not None and recent_event.amount is not None:
            return _finalize_update(recent_event, {"paid_amount": recent_event.amount})
        paid_m = _PAID_FOLLOWUP_RE.match(body)
        if paid_m is not None:
            # Exclude "I paid ..." (expense) and "paid me ..." (debt_payment)
            subj = (paid_m.groupdict().get("subj") or "").strip()
            if subj.lower() not in {"i", "we"}:
                paid_val = parse_number(paid_m.group("paid"))
                if (
                    paid_val is None
                    or not paid_val.is_finite()
                    or paid_val < 0
                    or paid_val > MAX_AMOUNT
                ):
                    return ClarificationResult(
                        type="clarification",
                        question="Please provide a valid non-negative amount paid.",
                        missing_fields=["amount"],
                    )
                owed_raw = paid_m.groupdict().get("owed")
                if owed_raw is not None and recent_event.amount is not None:
                    owed_val = parse_number(owed_raw)
                    total_dec = _dec(recent_event.amount)
                    if (
                        owed_val is None
                        or owed_val < 0
                        or total_dec is None
                        or paid_val + owed_val != total_dec
                    ):
                        cur = recent_event.currency or "ETB"
                        return ClarificationResult(
                            type="clarification",
                            question=(
                                f"The paid and owed amounts do not add up to the "
                                f"{recent_event.amount} {cur} total. How much was paid?"
                            ),
                            missing_fields=["amount"],
                        )
                updates: dict[str, ChangeValue] = {"paid_amount": to_json_number(paid_val)}
                if subj and subj.lower() not in _PAID_SUBJECT_STOP:
                    updates["customer"] = subj
                cur_code = _parse_currency_opt(paid_m.groupdict().get("cur"))
                if cur_code is not None:
                    updates["currency"] = cur_code
                return _finalize_update(recent_event, updates)

    # 2. If there is no correction cue and the message is already a recognized new speech act
    #    (e.g., "I sold 2 bags at 300 each", "Abebe paid me 400 birr", "Abebe owes me 300"),
    #    let normal interpretation handle it as a new event!
    if not has_any_cue and analyze(raw).speech != "unknown":
        return None

    # 3. Total / amount correction ("the total was 2000", "2000 total", "actually 2000 total").
    m_total = (
        _TOTAL_FIELD_RE.match(body)
        or _SCOPED_TOTAL_RE.match(body)
        or _PREFIX_SCOPED_TOTAL_RE.match(body)
    )
    if m_total is not None:
        val = parse_number(m_total.group("num"))
        if val is None:
            return None
        cur_code = _parse_currency_opt(m_total.groupdict().get("cur"))
        return _apply_total_update(recent_event, val, cur_code)

    # 4. Unit price correction ("actually 600 each", "unit price was 600", "600 per shirt").
    m_unit = (
        _UNIT_PRICE_FIELD_RE.match(body)
        or _SCOPED_UNIT_RE.match(body)
        or _PREFIX_SCOPED_UNIT_RE.match(body)
    )
    if m_unit is not None:
        val = parse_number(m_unit.group("num"))
        if val is None:
            return None
        return _apply_unit_price_update(
            recent_event,
            val,
            _parse_currency_opt(m_unit.groupdict().get("cur")),
        )

    # 5. Generic "price was 600 [each|total]".
    m_price = _GENERIC_PRICE_FIELD_RE.match(body)
    if m_price is not None:
        val = parse_number(m_price.group("num"))
        if val is None:
            return None
        cur_raw = m_price.groupdict().get("cur")
        cur_code = _parse_currency_opt(cur_raw)
        scope_raw = (m_price.groupdict().get("scope") or "").strip()
        if scope_raw:
            if TOTAL_RE.search(scope_raw) is not None:
                return _apply_total_update(recent_event, val, cur_code)
            return _apply_unit_price_update(recent_event, val, cur_code)
        if recent_event.event_type in {"sale", "purchase", "sale_return"}:
            if recent_event.quantity == 1:
                return _apply_total_update(recent_event, val, cur_code)
            if recent_event.unit_price is not None:
                return _apply_unit_price_update(recent_event, val, cur_code)
            return _ambiguous_price_clarification(recent_event, val, cur_raw)
        return _apply_total_update(recent_event, val, cur_code)

    # 6. Explicit quantity field ("quantity was 4", "qty is 4").
    m_qty = _QUANTITY_FIELD_RE.match(body)
    if m_qty is not None:
        val = parse_number(m_qty.group("num"))
        if val is None:
            return None
        return _apply_quantity_update(recent_event, val)

    # 7. Contrastive replacement ("sorry, 5 not 3", "5 not 3", "not 3, 5", "600 not 500").
    m_contrast = _X_NOT_Y_RE.match(body) or _NOT_Y_X_RE.match(body)
    if m_contrast is not None:
        new_val = parse_number(m_contrast.group("new"))
        old_val = parse_number(m_contrast.group("old"))
        if new_val is None or old_val is None:
            return None
        cur_raw = m_contrast.groupdict().get("cur")
        cur_code = _parse_currency_opt(cur_raw)
        item_raw = m_contrast.groupdict().get("item")
        resolved_item = (
            _resolve_updated_item(item_raw, known_items, recent_items)
            if item_raw
            else None
        )
        if recent_event.event_type in {"sale", "purchase", "sale_return"}:
            eff_unit = _effective_unit_price(recent_event)
            old_qty = _dec(recent_event.quantity)
            old_amt = _dec(recent_event.amount)
            old_paid = _dec(recent_event.paid_amount)
            if old_qty is not None and old_val == old_qty and not cur_code:
                return _apply_quantity_update(recent_event, new_val, new_item=resolved_item)
            if eff_unit is not None and old_val == eff_unit:
                return _apply_unit_price_update(recent_event, new_val, cur_code)
            if old_amt is not None and old_val == old_amt:
                return _apply_total_update(recent_event, new_val, cur_code)
            if old_paid is not None and old_val == old_paid and recent_event.event_type == "sale":
                return _finalize_update(recent_event, {"paid_amount": to_json_number(new_val)})
            if cur_code:
                if recent_event.quantity == 1:
                    return _apply_total_update(recent_event, new_val, cur_code)
                return _ambiguous_price_clarification(recent_event, new_val, cur_raw)
            return _apply_quantity_update(recent_event, new_val, new_item=resolved_item)
        if recent_event.event_type == "inventory_adjustment":
            return _apply_quantity_update(recent_event, new_val, new_item=resolved_item)
        return _apply_total_update(recent_event, new_val, cur_code)

    # 8. Explicit customer ("customer was Abebe", "to Abebe", "change customer to Abebe").
    m_cust = _EXPLICIT_CUSTOMER_RE.match(body)
    if m_cust is not None:
        name = m_cust.group("name").strip()
        if name.lower() not in _ENTITY_STOP_WORDS and parse_number(name) is None:
            if "customer" not in _ALLOWED[recent_event.event_type]:
                return ClarificationResult(
                    type="clarification",
                    question="This record does not have a customer. What would you like to change?",
                    missing_fields=["intent"],
                )
            return _finalize_update(recent_event, {"customer": name})

    # 9. Explicit item ("item was shoes", "change item to shoes").
    m_item = _EXPLICIT_ITEM_RE.match(body)
    if m_item is not None:
        resolved_item = _resolve_updated_item(m_item.group("item"), known_items, recent_items)
        if resolved_item and "item" in _ALLOWED[recent_event.event_type]:
            return _finalize_update(recent_event, {"item": resolved_item})

    # 10. Date follow-up ("date was 2026-04-10", "it was yesterday", "it was last week").
    m_date = _EXPLICIT_DATE_RE.match(body)
    date_candidate = m_date.group("rest") if m_date is not None else (body if has_any_cue else None)
    if date_candidate:
        from app.interpreter.validation import (
            future_date_clarification,
            invalid_date_clarification,
        )

        scan = scan_concrete_dates(date_candidate)
        if scan.iso_date is not None and not scan.invalid:
            if is_future_date(scan.iso_date):
                return future_date_clarification(scan.iso_date, recent_event.event_type)
            return _finalize_update(recent_event, {"date": scan.iso_date})
        if scan.invalid:
            return invalid_date_clarification(scan.invalid_label, recent_event.event_type)
        if _YESTERDAY_DATE_RE.fullmatch(date_candidate.strip()) is not None:
            return _finalize_update(recent_event, {"date": addis_yesterday_iso()})
        if FUTURE_RELATIVE_DATE_RE.fullmatch(date_candidate.strip()) is not None:
            return future_date_clarification(date_candidate.strip(), recent_event.event_type)
        if RELATIVE_DATE_RE.fullmatch(date_candidate.strip()) is not None:
            return ClarificationResult(
                type="clarification",
                question="What date should I use? Please give a specific date as YYYY-MM-DD.",
                missing_fields=["date"],
            )
        if _OMITTED_DATE_RE.fullmatch(date_candidate.strip()) is not None:
            return None

    # 11. Quantity + item ("it was 4 shirts", "actually 4 shirts", "አይ 4 ሸሚዝ ነው").
    m_qty_item = _QTY_AND_ITEM_RE.match(body)
    if m_qty_item is not None and (
        has_any_cue
        or re.match(r"^(?:it|that|they|those)(?:'s|\s+(?:is|was|were|are))\s+", body, re.IGNORECASE)
        is not None
    ):
        num_val = parse_number(m_qty_item.group("num"))
        item_part = m_qty_item.group("item").strip()
        if (
            num_val is not None
            and CURRENCY_RE.fullmatch(item_part) is None
            and UNIT_CUE_RE.fullmatch(item_part) is None
            and TOTAL_RE.fullmatch(item_part) is None
            and item_part.lower() not in _ENTITY_STOP_WORDS
        ):
            resolved_item = _resolve_updated_item(item_part, known_items, recent_items)
            if resolved_item is not None or is_unit_word(item_part):
                return _apply_quantity_update(recent_event, num_val, new_item=resolved_item)

    # 12. Bare number (optionally with currency) when a correction cue is present
    #     ("no, I meant 4", "make it 4", "actually 4", "አይ 4 ነው", "no, I meant 600 birr").
    m_bare = _BARE_NUM_CUR_RE.match(body)
    if m_bare is not None and has_any_cue:
        num_val = parse_number(m_bare.group("num"))
        if num_val is None:
            return None
        cur_raw = m_bare.groupdict().get("cur")
        cur_code = _parse_currency_opt(cur_raw)
        if cur_code is not None:
            if recent_event.event_type in {"sale", "purchase", "sale_return"}:
                if recent_event.quantity == 1:
                    return _apply_total_update(recent_event, num_val, cur_code)
                return _ambiguous_price_clarification(recent_event, num_val, cur_raw)
            return _apply_total_update(recent_event, num_val, cur_code)
        if recent_event.event_type in {"sale", "purchase", "sale_return", "inventory_adjustment"}:
            return _apply_quantity_update(recent_event, num_val)
        return _apply_total_update(recent_event, num_val)

    # 13. "it was Abebe" / "actually, it was Abebe" / "no, Abebe" / "አይ አበበ ነው"
    m_entity = _IT_WAS_ENTITY_RE.match(body) or (
        _BARE_ENTITY_WITH_CUE_RE.match(body) if has_any_cue else None
    )
    if m_entity is not None:
        entity = m_entity.group("entity").strip()
        has_article = bool(m_entity.groupdict().get("article"))
        if (
            entity
            and entity.lower() not in _ENTITY_STOP_WORDS
            and parse_number(entity) is None
            and not is_unit_word(entity)
            and CURRENCY_RE.fullmatch(entity) is None
        ):
            candidates = build_item_candidates(recent_items, known_items)
            item_match = find_exact_item_match(entity, candidates) or resolve_amharic_item_alias(
                entity,
                candidates,
            )
            if recent_event.event_type in {"customer_debt", "debt_payment"}:
                return _finalize_update(recent_event, {"customer": entity})
            if recent_event.event_type in {"sale", "sale_return"}:
                if item_match is not None or has_article:
                    target_item = item_match or entity
                    return _finalize_update(recent_event, {"item": target_item})
                return _finalize_update(recent_event, {"customer": entity})
            if recent_event.event_type in {"purchase", "inventory_adjustment"}:
                target_item = item_match or entity
                return _finalize_update(recent_event, {"item": target_item})
            if recent_event.event_type == "expense":
                return _finalize_update(recent_event, {"description": entity})

    return None


def build_update_from_llm_draft(
    draft: Draft,
    text: str,
    recent_event: RecentEvent,
    *,
    known_items: Sequence[str] = (),
    recent_items: Sequence[str] = (),
) -> InterpretationResult:
    """Validate an LLM-produced ``update_event`` draft against ``recent_event`` and source text."""
    if draft.event_id is not None and draft.event_id.strip() != recent_event.id:
        return ClarificationResult(
            type="clarification",
            question=(
                "I could not match that change to the recent record. "
                "What would you like to update?"
            ),
            missing_fields=["intent"],
        )

    evidence = analyze(text)
    allowed = _ALLOWED[recent_event.event_type]
    updates: dict[str, ChangeValue] = {}
    lowered_text = text.lower()
    source_nums = set(evidence.numbers)

    def _num_in_text(val: Decimal | None) -> bool:
        return val is not None and val.is_finite() and val in source_nums

    def _str_in_text(val: str | None) -> str | None:
        if not val:
            return None
        cleaned = re.sub(r"\s+", " ", val).strip(" \t\r\n.,!?:;\"'")
        if not cleaned or len(cleaned) > 80:
            return None
        if cleaned.lower() not in lowered_text:
            return None
        return cleaned

    if "quantity" in allowed and draft.quantity is not None and _num_in_text(draft.quantity):
        if recent_event.event_type in {"sale", "purchase", "sale_return"}:
            if draft.quantity <= 0 or draft.quantity > MAX_QUANTITY:
                return ClarificationResult(
                    type="clarification",
                    question=(
                        "Quantity must be greater than zero. "
                        "Please provide a valid positive quantity."
                    ),
                    missing_fields=["quantity"],
                )
            updates["quantity"] = to_json_number(draft.quantity)
            if draft.unit_price is None and draft.amount is None:
                recomputed = _recompute_amount_for_qty(recent_event, draft.quantity)
                if recomputed is not None:
                    updates["amount"] = to_json_number(recomputed)
        elif recent_event.event_type == "inventory_adjustment":
            if draft.quantity == 0 or abs(draft.quantity) > MAX_QUANTITY:
                return ClarificationResult(
                    type="clarification",
                    question="Please provide a non-zero quantity.",
                    missing_fields=["quantity"],
                )
            updates["quantity"] = to_json_number(draft.quantity)

    if (
        recent_event.event_type in {"sale", "purchase", "sale_return"}
        and draft.unit_price is not None
        and _num_in_text(draft.unit_price)
        and draft.unit_price > 0
    ):
        qty_for_mul = (
            _dec(updates.get("quantity"))  # type: ignore[arg-type]
            if "quantity" in updates
            else _dec(recent_event.quantity)
        )
        if qty_for_mul is not None and qty_for_mul > 0:
            try:
                computed_total = multiply_unit_price(qty_for_mul, draft.unit_price)
                updates["amount"] = to_json_number(computed_total)
            except ArithmeticSafetyError:
                return ClarificationResult(
                    type="clarification",
                    question="Please provide a valid positive price.",
                    missing_fields=["amount"],
                )
    elif (
        "amount" in allowed
        and draft.amount is not None
        and _num_in_text(draft.amount)
        and draft.amount > 0
        and draft.amount <= MAX_AMOUNT
    ):
        updates["amount"] = to_json_number(draft.amount)

    if "paid_amount" in allowed and draft.paid_amount is not None:
        if draft.paid_amount == 0 or _num_in_text(draft.paid_amount):
            if draft.paid_amount < 0 or draft.paid_amount > MAX_AMOUNT:
                return ClarificationResult(
                    type="clarification",
                    question="Please provide a valid non-negative amount paid.",
                    missing_fields=["amount"],
                )
            updates["paid_amount"] = to_json_number(draft.paid_amount)

    if "item" in allowed and draft.item:
        grounded_item = _str_in_text(draft.item)
        if grounded_item:
            resolved_item = _resolve_updated_item(grounded_item, known_items, recent_items)
            if resolved_item:
                updates["item"] = resolved_item

    for field_name in ("customer", "supplier", "description", "category", "reason", "note"):
        if field_name in allowed:
            raw_str = getattr(draft, field_name, None)
            grounded = _str_in_text(raw_str)
            if grounded:
                updates[field_name] = grounded

    if "currency" in allowed and draft.currency:
        code = normalize_currency(draft.currency)
        if code and (evidence.currency == code or code.lower() in lowered_text):
            updates["currency"] = code

    if "date" in allowed and draft.date:
        from app.interpreter.validation import (
            future_date_clarification,
            invalid_date_clarification,
        )

        iso = parse_iso_date(draft.date)
        if iso is None:
            return invalid_date_clarification(f'"{draft.date}"', recent_event.event_type)
        if is_future_date(iso):
            return future_date_clarification(iso, recent_event.event_type)
        if iso in text or evidence.date == iso:
            updates["date"] = iso

    if not updates:
        return ClarificationResult(
            type="clarification",
            question="What would you like to change on that record?",
            missing_fields=["intent"],
        )

    return _finalize_update(recent_event, updates)
