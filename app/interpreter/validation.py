"""Semantic checks that run after rules or the model. The model is not the only gate."""

from __future__ import annotations

import re
from collections.abc import Sequence
from decimal import Decimal

from app.interpreter import normalization
from app.interpreter.followup import build_update_from_llm_draft
from app.interpreter.multi_item import detect_multi_item_trade
from app.interpreter.normalization import (
    MAX_AMOUNT,
    MAX_QUANTITY,
    ArithmeticSafetyError,
    apply_discount,
    convert_foreign_amount,
    is_future_date,
    multiply_unit_price,
    normalize_currency,
    parse_iso_date,
    to_json_number,
)
from app.interpreter.raw import Draft
from app.interpreter.references import (
    ambiguous_reference_clarification,
    ambiguous_stock_typo_clarification,
    extract_stock_query_item,
    find_reference_phrase,
    is_amharic_language,
    match_reference_candidates,
    rewrite_reference_in_text,
    rewrite_stock_query_item,
    unknown_stock_query_clarification,
)
from app.interpreter.rules import (
    VAGUE_ITEMS,
    BulkDeleteScope,
    Evidence,
    analyze,
    draft_from_evidence,
    inventory_polarity,
    inventory_reason,
)
from app.interpreter.units import (
    MAX_CLOSE_ITEM_MATCHES,
    MAX_FALLBACK_ITEM_OPTIONS,
    MAX_ITEM_OPTIONS,
    build_item_candidates,
    canonical_item_key,
    find_close_item_matches,
    find_exact_item_match,
    find_stock_query_typo_matches,
    find_strong_typo_matches,
    is_unit_word,
    normalize_known_items_total,
    plural_container_unit,
    resolve_amharic_item_alias,
    singular_container_unit,
    strip_unit_from_item,
    text_candidate_matches,
)
from app.llm.errors import BUSY_MESSAGE, clamp_retry_after
from app.schemas.requests import RecentEvent
from app.schemas.responses import (
    ClarificationResult,
    CreateEventResult,
    EventData,
    InterpretationResult,
    QueryResult,
)

_ORDER = [
    "item",
    "description",
    "quantity",
    "amount",
    "amount_scope",
    "customer",
    "direction",
    "reason",
    "currency",
    "date",
]
_EVENTS = {
    "sale",
    "sale_return",
    "expense",
    "purchase",
    "inventory_adjustment",
    "customer_debt",
    "debt_payment",
}
_PHRASE_LIMIT = 80
_ETHIOPIC_RE = re.compile(r"[\u1200-\u137F]")
_EVENT_SINGULAR_EN = {
    "sale": "sale",
    "sale_return": "return",
    "purchase": "purchase",
    "expense": "expense",
    "inventory_adjustment": "inventory change",
    "customer_debt": "debt",
    "debt_payment": "payment",
}
_EVENT_PLURAL_EN = {
    "sale": "sales",
    "sale_return": "returns",
    "purchase": "purchases",
    "expense": "expenses",
    "inventory_adjustment": "inventory changes",
    "customer_debt": "debts",
    "debt_payment": "payments",
}
_EVENT_SINGULAR_AM = {
    "sale": "ሽያጭ",
    "sale_return": "ተመላሽ",
    "purchase": "ግዢ",
    "expense": "ወጪ",
    "inventory_adjustment": "የክምችት ለውጥ",
    "customer_debt": "ዕዳ",
    "debt_payment": "ክፍያ",
}
_EVENT_PLURAL_AM = {
    "sale": "ሽያጮችን",
    "sale_return": "ተመላሾችን",
    "purchase": "ግዢዎችን",
    "expense": "ወጪዎችን",
    "inventory_adjustment": "የክምችት ለውጦችን",
    "customer_debt": "ዕዳዎችን",
    "debt_payment": "ክፍያዎችን",
}


def invalid_date_clarification(
    date_label: str | None,
    event_type: str | None,
    *,
    language: str = "en",
) -> ClarificationResult:
    today_iso = normalization.addis_today().isoformat()
    if not date_label:
        question = (
            f"የትኛውን ቀን ልጠቀም? ዛሬ፣ ትናንት ወይም እንደ {today_iso} ያለ ቀን ይናገሩ።"
            if is_amharic_language(language)
            else "What date should I use? Please give a specific date as YYYY-MM-DD."
        )
        return ClarificationResult(
            type="clarification",
            question=question,
            missing_fields=["date"],
        )
    if is_amharic_language(language):
        ev_name = _EVENT_SINGULAR_AM.get(event_type or "", "ግብይት")
        question = (
            f"{date_label} ትክክለኛ ቀን አይደለም። ይህ {ev_name} መቼ ነው የተከሰተው? "
            f"ዛሬ፣ ትናንት ወይም እንደ {today_iso} ያለ ቀን መናገር ይችላሉ።"
        )
    else:
        ev_name = _EVENT_SINGULAR_EN.get(event_type or "", "transaction")
        question = (
            f"{date_label} isn't a real date. What date did this {ev_name} happen? "
            f"You can say today, yesterday, or a date like {today_iso}."
        )
    return ClarificationResult(
        type="clarification",
        question=question,
        missing_fields=["date"],
    )


def future_date_clarification(
    date_label: str,
    event_type: str | None,
    *,
    language: str = "en",
) -> ClarificationResult:
    today_iso = normalization.addis_today().isoformat()
    if is_amharic_language(language):
        ev_plural = _EVENT_PLURAL_AM.get(event_type or "", "ግብይቶችን")
        question = (
            f"ቀደም ብለው የተከሰቱ {ev_plural} ብቻ ነው መመዝገብ የምችለው፤ "
            f"{date_label} ግን የወደፊት ቀን ነው። መቼ ነው የተከሰተው? "
            f"ዛሬ፣ ትናንት ወይም እንደ {today_iso} ያለ ቀን መናገር ይችላሉ።"
        )
    else:
        ev_plural = _EVENT_PLURAL_EN.get(event_type or "", "transactions")
        question = (
            f"I can only record {ev_plural} that already happened, "
            f"and {date_label} is in the future. What date did it happen? "
            f"You can say today, yesterday, or a date like {today_iso}."
        )
    return ClarificationResult(
        type="clarification",
        question=question,
        missing_fields=["date"],
    )


def validate_event_date(
    draft_date: str | None,
    evidence: Evidence,
    event_type: str | None,
    *,
    language: str = "en",
) -> ClarificationResult | None:
    """Validate explicit and relative dates for both rule-based and LLM paths."""
    if evidence.date_invalid:
        return invalid_date_clarification(
            evidence.invalid_date_label,
            event_type,
            language=language,
        )
    if evidence.future_date_phrase:
        return future_date_clarification(
            evidence.future_date_phrase,
            event_type,
            language=language,
        )
    if draft_date is not None:
        parsed = parse_iso_date(draft_date)
        if parsed is None:
            return invalid_date_clarification(
                f'"{draft_date}"',
                event_type,
                language=language,
            )
        if is_future_date(parsed):
            return future_date_clarification(
                parsed,
                event_type,
                language=language,
            )
    return None


def busy_clarification(retry_after_seconds: int | float | None = None) -> ClarificationResult:
    return ClarificationResult(
        type="clarification",
        question=BUSY_MESSAGE,
        missing_fields=[],
        reply_kind="busy",
        retry_after_seconds=clamp_retry_after(retry_after_seconds),
    )


def unknown_clarification() -> ClarificationResult:
    return ClarificationResult(
        type="clarification",
        question=(
            "Please state a sale, purchase, expense, inventory change, "
            "debt, or a business question."
        ),
        missing_fields=["intent"],
        reply_kind="info",
    )


_WEAK_SALE_HINT_RE = re.compile(
    r"\b(?:handed|delivered|charged|billed|collected|received|customer|client|buyer)\b",
    re.IGNORECASE,
)
_WEAK_OUTFLOW_HINT_RE = re.compile(
    r"\b(?:ordered|restocked|rent|bill|electricity|water|transport|fuel)\b",
    re.IGNORECASE,
)


def targeted_unknown_clarification(evidence: Evidence) -> ClarificationResult:
    """Return a targeted confirmation/clarification when partial fields were parsed."""
    if evidence.money is None and evidence.quantity is None and not evidence.numbers:
        return unknown_clarification()

    money = _money_phrase(evidence) if evidence.money is not None else None
    qty = evidence.quantity_surface if evidence.quantity is not None else None
    item = evidence.partial_item
    sale_hint = _WEAK_SALE_HINT_RE.search(evidence.original) is not None
    outflow_hint = _WEAK_OUTFLOW_HINT_RE.search(evidence.original) is not None

    if qty and item and money:
        verb = "sell" if sale_hint else "sell or buy"
        if evidence.amount_scope == "total":
            question = f"Did you {verb} {qty} {item} for {money} total?"
        elif evidence.amount_scope == "unit":
            question = f"Did you {verb} {qty} {item} for {money} each?"
        else:
            question = (
                f"Did you {verb} {qty} {item} for {money}, "
                f"and is that the total or per {_singular(item)}?"
            )
        return ClarificationResult(
            type="clarification",
            question=question,
            missing_fields=["intent"],
        )

    if money:
        if sale_hint:
            question = f"Did you receive {money} from a sale or a debt payment?"
        elif outflow_hint:
            question = f"Was {money} an expense or a purchase? Please clarify what it was for."
        else:
            question = f"Is {money} a sale, purchase, expense, or debt? Please specify the details."
        return ClarificationResult(
            type="clarification",
            question=question,
            missing_fields=["intent"],
        )

    if qty and item:
        return ClarificationResult(
            type="clarification",
            question=(
                f"Did you sell, buy, or adjust {qty} {item}? "
                "Please include the action and amount."
            ),
            missing_fields=["intent"],
        )

    return unknown_clarification()


def chitchat_clarification() -> ClarificationResult:
    return ClarificationResult(
        type="clarification",
        question=(
            "Hi! I'm Meri, your business assistant. I can record sales, purchases, "
            "expenses, inventory adjustments, and customer debts, or answer questions "
            "about your sales, purchases, expenses, inventory, and debts."
        ),
        missing_fields=["intent"],
        reply_kind="info",
    )


def compound_request_clarification() -> ClarificationResult:
    return ClarificationResult(
        type="clarification",
        question=(
            "Please send one request at a time—for example, record the transaction "
            "first, then ask your business question."
        ),
        missing_fields=["intent"],
        reply_kind="info",
    )


def unsupported_profit_clarification() -> ClarificationResult:
    return ClarificationResult(
        type="clarification",
        question=(
            "Profit calculation is not supported yet because cost of goods sold "
            "is not tracked per sale. You can ask about your total sales, purchases, "
            "expenses, inventory, or customer debts."
        ),
        missing_fields=["intent"],
        reply_kind="info",
    )


_BULK_DELETE_SCOPE_LABELS: dict[BulkDeleteScope, str] = {
    "sale": "sales",
    "expense": "expenses",
    "purchase": "purchases",
    "customer_debt": "customer debts",
    "inventory_adjustment": "inventory adjustments",
}


def bulk_delete_confirmation_clarification(
    scope: BulkDeleteScope = "all",
) -> ClarificationResult:
    if scope == "all":
        question = (
            "Are you sure you want to delete ALL of your active records? "
            "Reply 'Yes, delete all' to confirm or 'Cancel' to abort."
        )
        options = ["Yes, delete all", "Cancel"]
    else:
        label = _BULK_DELETE_SCOPE_LABELS[scope]
        confirm_option = f"Yes, delete all {label}"
        question = (
            f"Are you sure you want to delete ALL of your active {label} records? "
            f"Reply '{confirm_option}' to confirm or 'Cancel' to abort."
        )
        options = [confirm_option, "Cancel"]
    return ClarificationResult(
        type="clarification",
        question=question,
        missing_fields=["bulk_delete_confirmation"],
        options=options,
    )


def bulk_delete_cancelled_clarification() -> ClarificationResult:
    return ClarificationResult(
        type="clarification",
        question="Bulk delete cancelled. Your records were not changed.",
        missing_fields=["intent"],
        reply_kind="info",
    )


QUERY_PERIOD_OPTIONS: list[str] = ["Today", "This week", "This month", "All time"]

_QUERY_HAS_PERIOD_RE = re.compile(
    r"\b(?:"
    r"today|tonight|yesterday|tomorrow|"
    r"(?:this|the|last|next|past)\s+(?:week|month|year|day|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"(?:this\s+(?:morning|afternoon|evening)|last\s+night|earlier\s+today)|"
    r"(?:last|past|next|in)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:days?|weeks?|months?|years?)|"
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:days?|weeks?|months?|years?)\s+ago|"
    r"all[\s-]+time|overall|so\s+far|ever|lifetime|"
    r"(?:on\s+)?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"in\s+(?:january|february|march|april|may|june|july|august|september|october|november|december)|"
    r"(?:january|february|march|april|june|july|august|september|october|november|december)"
    r")\b"
    r"|(?<!\d)\d{4}[-/]\d{1,2}[-/]\d{1,2}(?!\d)"
    r"|(?<!\d)\d{1,2}/\d{1,2}/\d{2,4}(?!\d)"
    r"|(?<![\u1200-\u137F])(?:ዛሬ|ትናንትና|ትላንትና|ትናንት|ትላንት|ነገ|"
    r"ይህ\s+(?:ሳምንት|ወር|ዓመት)|ባለፈው\s+(?:ሳምንት|ወር|ዓመት)|"
    r"የሚቀጥለው\s+(?:ሳምንት|ወር|ዓመት)|ሁልጊዜ)(?![\u1200-\u137F])",
    re.IGNORECASE,
)
_POINT_IN_TIME_QUERY_RE = re.compile(
    r"\b(?:inventory|stock|worth|valuation|"
    r"owe|owes|owed|debt|debts|credit|tab|balance|balances|"
    r"left|remaining|in\s+stock|available)\b",
    re.IGNORECASE,
)
_QUERY_TOPIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("summary", re.compile(r"\b(?:summary|overview|report)\b", re.IGNORECASE)),
    ("spending", re.compile(r"\b(?:spending|expenses?|spent|spend)\b", re.IGNORECASE)),
    ("purchases", re.compile(r"\b(?:purchases?|purchased|bought|buy|buying)\b", re.IGNORECASE)),
    ("sales", re.compile(r"\b(?:sales?|sold|sell|selling|revenue)\b", re.IGNORECASE)),
)
_QUERY_PERIOD_QUESTIONS: dict[str, str] = {
    "spending": "Which time period would you like to check for your spending?",
    "sales": "Which time period would you like to check for your sales?",
    "purchases": "Which time period would you like to check for your purchases?",
    "summary": "Which time period would you like to check for your summary?",
}


def _timeless_query_period_clarification(query: str) -> ClarificationResult | None:
    """Return a period clarification when a period-scoped summary/total query omits a period."""
    if _POINT_IN_TIME_QUERY_RE.search(query) is not None:
        return None
    topic: str | None = None
    for name, pattern in _QUERY_TOPIC_PATTERNS:
        if pattern.search(query) is not None:
            topic = name
            break
    if topic is None:
        return None
    if _QUERY_HAS_PERIOD_RE.search(query) is not None:
        return None
    if normalization.scan_concrete_dates(query).spans:
        return None
    question = _QUERY_PERIOD_QUESTIONS.get(
        topic,
        "Which time period would you like to check?",
    )
    return ClarificationResult(
        type="clarification",
        question=question,
        missing_fields=["period"],
        options=list(QUERY_PERIOD_OPTIONS),
    )


def container_unit_clarification(
    item: str,
    container_unit: str,
    container_qty: Decimal,
) -> ClarificationResult:
    qty_str = str(to_json_number(container_qty))
    sing_unit = singular_container_unit(container_unit)
    plur_unit = plural_container_unit(container_unit)
    if container_qty == 1:
        question = (
            f"How many units of {item} are in 1 {sing_unit}? "
            f"Reply with the count per {sing_unit}, total units, "
            f"or 'Record as 1' to record 1 {sing_unit}."
        )
    else:
        question = (
            f"How many units of {item} are in each {sing_unit}? "
            f"Reply with the count per {sing_unit}, total units, "
            f"or 'Record as {qty_str}' to record {qty_str} {plur_unit}."
        )
    return ClarificationResult(
        type="clarification",
        question=question,
        missing_fields=["quantity"],
        options=[f"Record as {qty_str}"],
    )


def _finalize_query(
    text: str,
    *,
    known_items: Sequence[str] = (),
    recent_items: Sequence[str] = (),
    known_items_total: int | None = None,
    language: str = "en",
) -> InterpretationResult:
    cleaned_query = text.strip()
    ref = find_reference_phrase(cleaned_query)
    if ref is not None:
        matches = match_reference_candidates(ref, known_items, recent_items)
        if len(matches) == 1:
            rewritten = rewrite_reference_in_text(
                cleaned_query,
                ref,
                matches[0],
                is_query=True,
            )
            return QueryResult(type="query", query=rewritten)
        if len(matches) >= 2:
            return ambiguous_reference_clarification(ref, matches, language=language)
        return QueryResult(type="query", query=cleaned_query)

    stock_item = extract_stock_query_item(cleaned_query)
    if stock_item is not None:
        normalized_total = normalize_known_items_total(known_items_total)
        clean_known = build_item_candidates(known_items, ())
        item_candidates = build_item_candidates(known_items, recent_items)
        exact_match = find_exact_item_match(stock_item, item_candidates)
        alias_match = resolve_amharic_item_alias(stock_item, item_candidates)
        if item_candidates and exact_match is None and alias_match is None:
            typo_matches = find_stock_query_typo_matches(
                stock_item,
                item_candidates,
                max_matches=MAX_CLOSE_ITEM_MATCHES,
            )
            if len(typo_matches) == 1:
                rewritten = rewrite_stock_query_item(cleaned_query, stock_item, typo_matches[0])
                return QueryResult(type="query", query=rewritten)
            if len(typo_matches) >= 2:
                return ambiguous_stock_typo_clarification(
                    stock_item,
                    typo_matches,
                    language=language,
                )
        if (
            normalized_total is not None
            and (
                not clean_known
                or normalized_total == 0
                or len(clean_known) >= normalized_total
            )
            and exact_match is None
            and alias_match is None
        ):
            return unknown_stock_query_clarification(stock_item, language=language)

    period_clarification = _timeless_query_period_clarification(cleaned_query)
    if period_clarification is not None:
        return period_clarification

    return QueryResult(type="query", query=cleaned_query)


def finalize(
    draft: Draft,
    text: str,
    *,
    known_items: Sequence[str] = (),
    recent_items: Sequence[str] = (),
    known_items_total: int | None = None,
    confirmed_new_item: str | None = None,
    recent_event: RecentEvent | None = None,
    recent_events: Sequence[RecentEvent] = (),
    language: str = "en",
) -> InterpretationResult:
    """Apply source-text evidence, then accept an event or ask for what is missing."""
    evidence = analyze(text)
    if evidence.speech == "chitchat":
        return chitchat_clarification()
    if evidence.speech == "compound_request":
        return compound_request_clarification()
    if evidence.speech == "unsupported_profit":
        return unsupported_profit_clarification()
    if evidence.speech == "bulk_delete":
        return bulk_delete_confirmation_clarification(evidence.bulk_delete_scope or "all")
    if evidence.speech == "query" or (draft.kind == "query" and evidence.speech == "query"):
        return _finalize_query(
            text,
            known_items=known_items,
            recent_items=recent_items,
            known_items_total=known_items_total,
            language=language,
        )
    if draft.kind == "update_event":
        if recent_event is None:
            return targeted_unknown_clarification(evidence)
        return build_update_from_llm_draft(
            draft,
            text,
            recent_event,
            known_items=known_items,
            recent_items=recent_items,
        )
    if evidence.speech != "unknown":
        grounded = draft_from_evidence(evidence)
    else:
        grounded = ground_unrecognized(draft, evidence, text)
        if grounded.kind == "query":
            return _finalize_query(
                text,
                known_items=known_items,
                recent_items=recent_items,
                known_items_total=known_items_total,
                language=language,
            )
    return decide(
        grounded,
        evidence,
        known_items=known_items,
        recent_items=recent_items,
        known_items_total=known_items_total,
        confirmed_new_item=confirmed_new_item,
        recent_events=recent_events,
        language=language,
    )


def ground_unrecognized(draft: Draft, evidence: Evidence, text: str) -> Draft:
    """Drop model fields that the utterance does not support."""
    grounded = Draft(
        kind=draft.kind,
        confident=False,
        event_type=draft.event_type if draft.event_type in _EVENTS else None,
        item=_sanitize_model_item(draft.item, text),
        description=_phrase(draft.description, text),
        customer=_phrase(draft.customer, text),
        unit=_phrase(draft.unit, text),
        supplier=_phrase(draft.supplier, text),
        category=_phrase(draft.category, text),
        reason=_phrase(draft.reason, text),
        direction=_direction(draft.direction, text),
        note=_phrase(draft.note, text),
        query=text.strip() if draft.kind == "query" else None,
        discount_type=evidence.discount_type,
        discount_value=evidence.discount_value,
        discount_unclear=evidence.discount_unclear,
        is_credit=evidence.is_credit,
        owed_amount=evidence.owed_amount,
        exchange_rate=evidence.exchange_rate,
        exchange_rate_invalid=evidence.exchange_rate_invalid,
        etb_equivalent=evidence.etb_equivalent,
        etb_equivalent_is_unit=evidence.etb_equivalent_is_unit,
        fx_foreign_currency=evidence.fx_foreign_currency,
    )
    if (
        grounded.exchange_rate is None
        and not grounded.exchange_rate_invalid
        and draft.exchange_rate is not None
        and draft.exchange_rate.is_finite()
        and draft.exchange_rate > 0
        and draft.exchange_rate in evidence.numbers
    ):
        grounded.exchange_rate = draft.exchange_rate
    if evidence.paid_amount is not None:
        grounded.paid_amount = evidence.paid_amount
    elif evidence.is_credit:
        grounded.paid_amount = Decimal(0)
    elif (
        grounded.event_type == "sale"
        and draft.paid_amount is not None
        and draft.paid_amount.is_finite()
        and draft.paid_amount >= 0
        and (
            draft.paid_amount in evidence.numbers
            or (draft.paid_amount == 0 and evidence.is_credit)
        )
    ):
        grounded.paid_amount = draft.paid_amount
    if evidence.vague_item:
        grounded.item = None
        grounded.vague_item = True
    if evidence.vague_quantity:
        grounded.quantity = None
        grounded.vague_quantity = True
    elif evidence.quantity is not None:
        grounded.quantity = evidence.quantity
    if evidence.vague_amount or evidence.negative_amount:
        grounded.vague_amount = evidence.vague_amount
        grounded.amount = None
        grounded.unit_price = None
        grounded.amount_scope = "absent"
    elif evidence.amount_scope == "unit" and evidence.money is not None:
        grounded.unit_price = evidence.money
        grounded.amount_scope = "unit"
    elif evidence.amount_scope == "total" and evidence.money is not None:
        grounded.amount = evidence.money
        grounded.amount_scope = "total"
    elif evidence.amount_scope == "ambiguous":
        grounded.amount = None
        grounded.unit_price = None
        grounded.amount_scope = "ambiguous"
    else:
        # No unit or total cue. Keep a model amount only when this number is the
        # price the text named, and it is not also a quantity or a date piece.
        grounded.amount_scope = evidence.amount_scope or "absent"
        grounded.unit_price = None
        grounded.amount = _explicit_money_amount(draft, evidence)

    if evidence.currency is not None:
        grounded.currency = evidence.currency
    elif evidence.currency_surface is None:
        code = normalize_currency(draft.currency)
        grounded.currency = code if code and _currency_in_text(code, text) else None
    else:
        grounded.currency = None

    if evidence.date and not evidence.relative_date and not evidence.date_invalid:
        grounded.date = evidence.date
    elif evidence.relative_date or evidence.date_invalid:
        grounded.date = None
    elif draft.date:
        parsed_draft_date = parse_iso_date(draft.date)
        if parsed_draft_date is None:
            # Preserve invalid LLM dates so decide() clarifies instead of dropping them.
            grounded.date = draft.date
        elif is_future_date(parsed_draft_date) or draft.date in text:
            grounded.date = parsed_draft_date
        else:
            grounded.date = None
    else:
        grounded.date = None

    if grounded.event_type is None:
        grounded.kind = "clarification"
    return grounded


def _resolve_return_from_recent_sales(
    draft: Draft,
    recent_events: Sequence[RecentEvent],
    item_candidates: Sequence[str] = (),
) -> None:
    """Resolve 'refund the shirt sale' / 'undo last sale' against context.recent_events."""
    sales = [
        ev
        for ev in recent_events
        if ev.event_type == "sale"
        and ev.item
        and ev.quantity is not None
        and ev.quantity > 0
        and ev.amount is not None
        and ev.amount > 0
    ]
    if not sales:
        return
    if draft.customer:
        cust_matches = [
            ev
            for ev in sales
            if ev.customer and ev.customer.strip().lower() == draft.customer.strip().lower()
        ]
        if cust_matches:
            sales = cust_matches
    matched: RecentEvent | None = None
    if draft.item:
        target_item = resolve_amharic_item_alias(draft.item, item_candidates) or draft.item
        target_key = canonical_item_key(target_item)
        for ev in sales:
            if ev.item and canonical_item_key(ev.item) == target_key:
                matched = ev
                break
        if matched is None:
            target_words = {w for w in target_key.split(" ") if w}
            for ev in sales:
                if ev.item:
                    ev_words = set(canonical_item_key(ev.item).split(" "))
                    if target_words and target_words <= ev_words:
                        matched = ev
                        break
    else:
        matched = sales[0]
    if matched is None:
        return
    draft.item = matched.item
    if draft.quantity is None and matched.quantity is not None:
        draft.quantity = Decimal(str(matched.quantity))
    if draft.amount is None and draft.unit_price is None and matched.amount is not None:
        draft.amount = Decimal(str(matched.amount))
        draft.amount_scope = "total"
    if not draft.currency and matched.currency:
        draft.currency = matched.currency
    if not draft.customer and matched.customer:
        draft.customer = matched.customer
    if not draft.unit and matched.unit:
        draft.unit = matched.unit


def decide(
    draft: Draft,
    evidence: Evidence,
    *,
    known_items: Sequence[str] = (),
    recent_items: Sequence[str] = (),
    known_items_total: int | None = None,
    confirmed_new_item: str | None = None,
    recent_events: Sequence[RecentEvent] = (),
    language: str = "en",
) -> InterpretationResult:
    _sanitize_draft_numbers(draft)
    _sanitize_draft_item(draft)
    _enforce_inventory_direction(draft, evidence)
    if draft.event_type not in _EVENTS:
        return targeted_unknown_clarification(evidence)

    if draft.event_type in {"sale", "purchase"}:
        multi_clarification = detect_multi_item_trade(
            evidence.original,
            known_items=known_items,
            recent_items=recent_items,
            known_items_total=known_items_total,
            language=language,
        )
        if multi_clarification is not None:
            return multi_clarification

    if evidence.conflicting_amounts:
        surfaces = list(dict.fromkeys(evidence.money_surfaces))
        if len(surfaces) >= 2:
            question = f"Which amount is right: {surfaces[0]} or {surfaces[-1]}?"
        else:
            question = "Which amount is right?"
        return ClarificationResult(
            type="clarification",
            question=question,
            missing_fields=["amount"],
        )

    date_clarification = validate_event_date(
        draft.date,
        evidence,
        draft.event_type,
        language=language,
    )
    if date_clarification is not None:
        return date_clarification

    normalized_total = normalize_known_items_total(known_items_total)
    clean_recent = build_item_candidates(recent_items, ())
    item_candidates = build_item_candidates(recent_items, known_items)
    has_inventory_knowledge = normalized_total is not None or bool(item_candidates)

    if draft.event_type == "sale_return" and evidence.return_ref_sale:
        _resolve_return_from_recent_sales(draft, recent_events, item_candidates=item_candidates)
    elif draft.event_type == "sale_return" and draft.item and not draft.vague_item:
        alias_match = resolve_amharic_item_alias(draft.item, item_candidates)
        if alias_match is not None:
            draft.item = alias_match

    if (
        draft.event_type in {"sale", "purchase", "inventory_adjustment"}
        and not _is_confirmed_new_item(draft.item or "", confirmed_new_item)
    ):
        ref = find_reference_phrase(evidence.original)
        if ref is not None:
            ref_matches = match_reference_candidates(ref, known_items, recent_items)
            if len(ref_matches) >= 2:
                return ambiguous_reference_clarification(ref, ref_matches, language=language)
            if len(ref_matches) == 1:
                draft.item = ref_matches[0]
                draft.vague_item = False
                if (
                    ref.singular
                    and not ref.has_explicit_qty_before
                    and draft.quantity is None
                    and not draft.vague_quantity
                ):
                    draft.quantity = Decimal(1)
                    _enforce_inventory_direction(draft, evidence)
                    if (
                        draft.event_type in {"sale", "purchase"}
                        and draft.amount is None
                        and draft.unit_price is None
                        and evidence.money is not None
                        and evidence.money > 0
                        and not evidence.negative_amount
                        and not evidence.vague_amount
                    ):
                        draft.amount = evidence.money
                        draft.amount_scope = "total"

    truncated_prefix: str | None = None
    if (
        draft.event_type in {"sale", "purchase", "inventory_adjustment"}
        and draft.item
        and not draft.vague_item
        and not _is_confirmed_new_item(draft.item, confirmed_new_item)
    ):
        truncated_prefix = _extract_truncated_item_prefix(
            draft.item,
            evidence.original,
            item_candidates,
        )
        if truncated_prefix is not None:
            draft.item = None
        else:
            alias_match = resolve_amharic_item_alias(draft.item, item_candidates)
            if alias_match is not None:
                draft.item = alias_match

    ambiguous_matches: list[str] = []
    if (
        draft.event_type in {"sale", "purchase", "inventory_adjustment"}
        and not draft.item
        and not draft.vague_item
    ):
        text_matches = text_candidate_matches(
            item_candidates,
            evidence.original,
            truncated_prefix=truncated_prefix,
        )
        if len(text_matches) >= 2:
            ambiguous_matches = text_matches
        elif len(text_matches) == 1:
            draft.item = text_matches[0]
        elif truncated_prefix is None:
            if clean_recent:
                draft.item = clean_recent[0]
            elif len(item_candidates) == 1 and (
                normalized_total is None or normalized_total <= 1
            ):
                draft.item = item_candidates[0]

    if (
        evidence.container_unit is not None
        and evidence.container_quantity is not None
        and evidence.container_quantity > 0
        and draft.item
        and draft.event_type in {"sale", "purchase", "sale_return", "inventory_adjustment"}
    ):
        return container_unit_clarification(
            draft.item,
            evidence.container_unit,
            evidence.container_quantity,
        )

    _apply_unit_total(draft)
    _apply_discount(draft, evidence)
    payment_clarification = _reconcile_sale_payment(draft, evidence)
    if payment_clarification is not None:
        return payment_clarification
    missing = collect_missing(draft, evidence)
    if missing:
        options: list[str] | None = None
        item_options: list[str] | None = None
        if "amount_scope" in missing:
            options = ["Total", "Each"]
        elif "item" in missing and (ambiguous_matches or item_candidates):
            source_options = ambiguous_matches if ambiguous_matches else item_candidates
            item_options = source_options[:MAX_ITEM_OPTIONS]
            options = item_options
        return ClarificationResult(
            type="clarification",
            question=build_question(
                missing,
                draft,
                evidence,
                item_options=item_options,
                language=language,
            ),
            missing_fields=missing,
            options=options,
        )
    if draft.date is not None and parse_iso_date(draft.date) is None:
        return ClarificationResult(
            type="clarification",
            question="What date should I use? Please give a specific date as YYYY-MM-DD.",
            missing_fields=["date"],
        )
    fx_clarification = _apply_foreign_currency_conversion(draft, evidence, language=language)
    if fx_clarification is not None:
        return fx_clarification
    if (
        draft.event_type in {"sale", "sale_return", "inventory_adjustment"}
        and draft.item
        and has_inventory_knowledge
        and not _is_confirmed_new_item(draft.item, confirmed_new_item)
        and find_exact_item_match(draft.item, item_candidates) is None
    ):
        return _unknown_item_clarification(draft.item, item_candidates)
    if (
        draft.event_type == "purchase"
        and draft.item
        and has_inventory_knowledge
        and not _is_confirmed_new_item(draft.item, confirmed_new_item)
        and find_exact_item_match(draft.item, item_candidates) is None
        and find_strong_typo_matches(
            draft.item,
            item_candidates,
            max_matches=MAX_CLOSE_ITEM_MATCHES,
        )
    ):
        return _unknown_item_clarification(draft.item, item_candidates)
    return CreateEventResult(
        type="create_event",
        event_type=draft.event_type,  # type: ignore[arg-type]
        data=EventData(**_public_data(draft)),
    )


def _is_confirmed_new_item(item: str, confirmed_new_item: str | None) -> bool:
    if not confirmed_new_item:
        return False
    return canonical_item_key(item) == canonical_item_key(confirmed_new_item)


def _extract_truncated_item_prefix(
    item: str,
    original_text: str,
    candidates: Sequence[str],
) -> str | None:
    cleaned = item.strip()
    if not cleaned:
        return None
    has_ellipsis = (
        re.search(rf"(?<!\w){re.escape(cleaned)}(?:\.{{2,}}|…)", original_text, re.IGNORECASE)
        is not None
    )
    if has_ellipsis:
        return cleaned
    if (
        len(cleaned) == 1
        and cleaned.isalpha()
        and find_exact_item_match(cleaned, candidates) is None
    ):
        prefix_hits = [
            cand for cand in candidates if cand.lower().startswith(cleaned.lower())
        ]
        if len(prefix_hits) >= 2:
            return cleaned
    return None


def _unknown_item_clarification(
    named_item: str,
    item_candidates: Sequence[str],
) -> ClarificationResult:
    new_option = f"New item: {named_item}"
    close_matches = find_close_item_matches(
        named_item,
        item_candidates,
        max_matches=MAX_CLOSE_ITEM_MATCHES,
    )
    if close_matches:
        choices = _format_choice_list(close_matches)
        question = (
            f'I don\'t see "{named_item}" in your stock. '
            f'Did you mean {choices}, or is "{named_item}" a new item?'
        )
        options = [*close_matches, new_option]
    else:
        question = f'"{named_item}" is not in your stock yet. Record it as a new item?'
        options = [new_option, *item_candidates[:MAX_FALLBACK_ITEM_OPTIONS]]
    return ClarificationResult(
        type="clarification",
        question=question,
        missing_fields=["item"],
        options=options,
    )


def _is_zero_quantity(draft: Draft, evidence: Evidence) -> bool:
    return evidence.zero_quantity or (draft.quantity is not None and draft.quantity == 0)


def collect_missing(draft: Draft, evidence: Evidence) -> list[str]:
    event = draft.event_type
    missing: list[str] = []
    if event in {"sale", "purchase", "sale_return", "inventory_adjustment"} and not draft.item:
        missing.append("item")
    if event == "inventory_adjustment" and (draft.quantity is None or draft.quantity == 0):
        missing.append("quantity")
    if event in {"sale", "purchase", "sale_return"} and (
        draft.quantity is None or draft.quantity <= 0
    ):
        missing.append("quantity")

    zero_qty = (
        event in {"sale", "purchase", "sale_return", "inventory_adjustment"}
        and _is_zero_quantity(draft, evidence)
    )
    if (
        zero_qty
        and "item" not in missing
        and not evidence.negative_amount
        and not evidence.relative_date
        and not evidence.date_invalid
        and not evidence.currency_unrecognized
    ):
        return ["quantity"]

    if event in {"sale", "purchase", "sale_return"}:
        scope = draft.amount_scope or evidence.amount_scope
        explicit = scope in {"total", "unit"}
        if scope == "ambiguous" and "quantity" not in missing and draft.item:
            missing.append("amount_scope")
        elif (
            evidence.vague_quantity
            and evidence.money is not None
            and not explicit
            and "quantity" in missing
        ):
            missing.append("amount_scope")
        if "amount_scope" not in missing and not _amount_is_known(draft, evidence, scope, missing):
            missing.append("amount")
        if event == "sale":
            unpaid_pending = (
                draft.is_credit
                or evidence.owes_rest
                or (
                    draft.paid_amount is not None
                    and (draft.amount is None or draft.paid_amount < draft.amount)
                )
            )
            if unpaid_pending and not (draft.customer and draft.customer.strip()):
                missing.append("customer")

    if event == "expense":
        if not draft.description:
            missing.append("description")
        if draft.amount is None or draft.amount <= 0:
            missing.append("amount")
    if event == "customer_debt":
        if not draft.customer:
            missing.append("customer")
        scope = draft.amount_scope or evidence.amount_scope
        if scope == "ambiguous":
            missing.append("amount_scope")
        elif draft.amount is None or draft.amount <= 0:
            missing.append("amount")
        if draft.direction not in {"owed_to_business", "owed_by_business"}:
            missing.append("direction")
    if event == "debt_payment":
        if not (draft.customer and draft.customer.strip()):
            missing.append("customer")
        if draft.amount is None or draft.amount <= 0 or evidence.negative_amount:
            missing.append("amount")
    if event == "inventory_adjustment" and not draft.reason:
        missing.append("reason")
    if evidence.relative_date or evidence.date_invalid:
        missing.append("date")
    if evidence.currency_unrecognized:
        missing.append("currency")
    return [name for name in _ORDER if name in missing]


def build_question(
    missing: list[str],
    draft: Draft,
    evidence: Evidence,
    *,
    item_options: Sequence[str] | None = None,
    language: str = "en",
) -> str:
    event = draft.event_type or evidence.speech
    item = draft.item or "items"
    names = set(missing)

    if "amount_scope" in names and "quantity" not in names and "item" not in names:
        question = _scope_question(evidence, item, event=event)
        extras = [name for name in missing if name != "amount_scope"]
        if not extras:
            return question
        tail = _join_parts(
            extras,
            draft,
            evidence,
            item,
            item_options=item_options,
            language=language,
        )
        return f"{question} {tail}"

    has_multi_item_options = bool(item_options and len(item_options) > 1)
    if names == {"item", "quantity", "amount"} and not has_multi_item_options and event == "sale":
        return "What did you sell, how many, and for how much?"
    if (
        names == {"item", "quantity", "amount"}
        and not has_multi_item_options
        and event == "purchase"
    ):
        return "What did you buy, how many, and for how much?"
    if (
        names == {"item", "quantity", "amount"}
        and not has_multi_item_options
        and event == "sale_return"
    ):
        return "Which item was returned, how many, and how much did you refund?"
    if (
        names == {"quantity", "amount"}
        and event == "sale"
        and not evidence.negative_quantity
        and not _is_zero_quantity(draft, evidence)
        and not evidence.negative_amount
        and not (draft.discount_unclear or evidence.discount_unclear)
    ):
        return f"How many {item} did you sell, and for how much?"
    if (
        names == {"quantity", "amount"}
        and event == "purchase"
        and not evidence.negative_quantity
        and not _is_zero_quantity(draft, evidence)
        and not evidence.negative_amount
        and not (draft.discount_unclear or evidence.discount_unclear)
    ):
        return f"How many {item} did you buy, and for how much?"
    if (
        names == {"quantity", "amount"}
        and event == "sale_return"
        and not evidence.negative_quantity
        and not _is_zero_quantity(draft, evidence)
        and not evidence.negative_amount
    ):
        return f"How many {_plural_item(item)} were returned, and how much did you refund?"
    if names == {"description", "amount"}:
        return "What did you spend, and how much was it?"
    if names == {"quantity", "amount_scope"}:
        price = _money_phrase(evidence)
        if event == "sale_return":
            return (
                f"How many {item} were returned? "
                f"Say whether {price} is the total refund or the refund per {_singular(item)}."
            )
        verb = "buy" if event == "purchase" else "sell"
        return (
            f"How many {item} did you {verb}? "
            f"Say whether {price} is the total or the price per {_singular(item)}."
        )
    if len(missing) == 1:
        return _one_question(
            missing[0],
            draft,
            evidence,
            item,
            item_options=item_options,
            language=language,
        )
    return _join_parts(missing, draft, evidence, item, item_options=item_options, language=language)


def _apply_unit_total(draft: Draft) -> None:
    scope = draft.amount_scope
    if (
        draft.event_type not in {"sale", "purchase", "sale_return", "customer_debt"}
        or scope != "unit"
    ):
        return
    if draft.quantity is None or draft.quantity <= 0 or draft.unit_price is None:
        return
    try:
        draft.amount = multiply_unit_price(draft.quantity, draft.unit_price)
    except ArithmeticSafetyError:
        draft.amount = None


def _apply_discount(draft: Draft, evidence: Evidence) -> None:
    if draft.event_type not in {"sale", "purchase"}:
        return
    if draft.discount_unclear or evidence.discount_unclear:
        draft.discount_unclear = True
        return
    discount_type = draft.discount_type or evidence.discount_type
    discount_value = (
        draft.discount_value if draft.discount_value is not None else evidence.discount_value
    )
    if discount_type is None or discount_value is None:
        return
    if draft.amount is None or draft.amount <= 0:
        return
    try:
        if discount_type == "percent":
            draft.amount = apply_discount(draft.amount, percent=discount_value)
        elif discount_type == "fixed":
            draft.amount = apply_discount(draft.amount, fixed=discount_value)
    except ArithmeticSafetyError:
        draft.amount = None
        draft.discount_type = discount_type
        draft.discount_unclear = True


def _amount_is_known(
    draft: Draft,
    evidence: Evidence,
    scope: str,
    missing: list[str],
) -> bool:
    if evidence.negative_amount or draft.discount_unclear or evidence.discount_unclear:
        return False
    unit_known = draft.unit_price is not None and draft.unit_price > 0
    if scope == "unit" and "quantity" in missing and unit_known:
        return True
    if (
        scope == "ambiguous"
        and "quantity" in missing
        and evidence.money is not None
        and evidence.money > 0
    ):
        return True
    return draft.amount is not None and draft.amount > 0


def _reconcile_sale_payment(
    draft: Draft,
    evidence: Evidence,
) -> ClarificationResult | None:
    """Validate partial-payment / credit math on sales and clarify mismatches."""
    if draft.event_type != "sale":
        return None
    if evidence.credit_payment_invalid:
        return ClarificationResult(
            type="clarification",
            question="Please provide valid paid and owed amounts for the sale.",
            missing_fields=["amount"],
        )
    if draft.amount is None or draft.amount <= 0:
        return None
    currency = draft.currency or "ETB"
    total = draft.amount
    if draft.paid_amount is not None and draft.owed_amount is not None:
        if draft.paid_amount < 0 or draft.owed_amount < 0:
            return ClarificationResult(
                type="clarification",
                question="Please provide valid non-negative paid and owed amounts.",
                missing_fields=["amount"],
            )
        if draft.paid_amount + draft.owed_amount != total:
            paid_s = to_json_number(draft.paid_amount)
            owed_s = to_json_number(draft.owed_amount)
            sum_s = to_json_number(draft.paid_amount + draft.owed_amount)
            total_s = to_json_number(total)
            return ClarificationResult(
                type="clarification",
                question=(
                    f"{paid_s} paid plus {owed_s} owed equals {sum_s} {currency}, "
                    f"which does not match the {total_s} {currency} total. "
                    "How much was paid and how much is still owed?"
                ),
                missing_fields=["amount"],
            )
        return None
    if draft.paid_amount is not None:
        if draft.paid_amount < 0 or draft.paid_amount > total:
            paid_s = to_json_number(draft.paid_amount)
            total_s = to_json_number(total)
            return ClarificationResult(
                type="clarification",
                question=(
                    f"The amount paid ({paid_s} {currency}) cannot exceed the "
                    f"{total_s} {currency} total. How much was paid?"
                ),
                missing_fields=["amount"],
            )
        return None
    if draft.owed_amount is not None:
        if draft.owed_amount < 0 or draft.owed_amount > total:
            owed_s = to_json_number(draft.owed_amount)
            total_s = to_json_number(total)
            return ClarificationResult(
                type="clarification",
                question=(
                    f"The amount owed ({owed_s} {currency}) cannot exceed the "
                    f"{total_s} {currency} total. How much was paid and how much is owed?"
                ),
                missing_fields=["amount"],
            )
        draft.paid_amount = total - draft.owed_amount
        return None
    if draft.is_credit:
        draft.paid_amount = Decimal(0)
    return None


def _exchange_rate_clarification(
    currency: str,
    amount_label: str,
    *,
    invalid: bool,
    amharic: bool,
) -> ClarificationResult:
    if amharic:
        if invalid:
            question = (
                f"የምንዛሬ ተመኑ ከዜሮ በላይ መሆን አለበት። ለ{amount_label} {currency} "
                f"በ1 {currency} ስንት ብር የምንዛሬ ተመን ልጠቀም (ወይም ጠቅላላውን በብር ያስገቡ)?"
            )
        else:
            question = (
                f"መዝገብዎ በብር (ETB) ነው፤ ቀጥታ የምንዛሬ ተመን የለኝም። "
                f"ለ{amount_label} {currency} በ1 {currency} ስንት ብር የምንዛሬ ተመን ልጠቀም "
                "(ወይም ጠቅላላውን በብር ያስገቡ)?"
            )
    else:
        if invalid:
            question = (
                f"Exchange rate must be greater than zero. What ETB exchange rate per 1 {currency} "
                f"should I use for {amount_label} {currency} (or enter the total in ETB)?"
            )
        else:
            question = (
                "Your records are in ETB and I don't have live exchange rates. "
                f"What ETB exchange rate per 1 {currency} should I use for "
                f"{amount_label} {currency} (or enter the total in ETB)?"
            )
    return ClarificationResult(
        type="clarification",
        question=question,
        missing_fields=["exchange_rate"],
    )


def _apply_foreign_currency_conversion(
    draft: Draft,
    evidence: Evidence,
    *,
    language: str = "en",
) -> ClarificationResult | None:
    """Convert non-ETB amounts to ETB using user-supplied FX rate or ETB equivalent."""
    if draft.event_type not in {
        "sale",
        "sale_return",
        "purchase",
        "expense",
        "customer_debt",
        "debt_payment",
    }:
        return None
    if draft.amount is None or draft.amount <= 0:
        return None
    cur = (draft.currency or "ETB").upper()
    if cur == "ETB":
        return None

    foreign_amount = draft.amount
    amt_label = str(to_json_number(foreign_amount))
    amharic = is_amharic_language(language) or (_ETHIOPIC_RE.search(evidence.original) is not None)

    if draft.fx_foreign_currency and draft.fx_foreign_currency != cur:
        return _exchange_rate_clarification(cur, amt_label, invalid=False, amharic=amharic)

    if draft.exchange_rate_invalid:
        return _exchange_rate_clarification(cur, amt_label, invalid=True, amharic=amharic)

    if draft.exchange_rate is not None:
        if draft.exchange_rate <= 0:
            return _exchange_rate_clarification(cur, amt_label, invalid=True, amharic=amharic)
        try:
            converted = convert_foreign_amount(foreign_amount, draft.exchange_rate)
        except ArithmeticSafetyError:
            return _exchange_rate_clarification(cur, amt_label, invalid=True, amharic=amharic)
        draft.original_amount = foreign_amount
        draft.original_currency = cur
        draft.amount = converted
        draft.currency = "ETB"
        if draft.event_type == "sale" and draft.paid_amount is not None and draft.paid_amount > 0:
            try:
                converted_paid = convert_foreign_amount(draft.paid_amount, draft.exchange_rate)
                draft.paid_amount = min(converted_paid, converted)
            except ArithmeticSafetyError:
                pass
        return None

    if draft.etb_equivalent is not None:
        if (
            not draft.etb_equivalent.is_finite()
            or draft.etb_equivalent <= 0
            or draft.etb_equivalent > MAX_AMOUNT
        ):
            return _exchange_rate_clarification(cur, amt_label, invalid=True, amharic=amharic)
        etb_total = draft.etb_equivalent
        if (
            draft.etb_equivalent_is_unit
            and draft.amount_scope == "unit"
            and draft.quantity is not None
            and draft.quantity > 0
        ):
            try:
                etb_total = multiply_unit_price(draft.quantity, draft.etb_equivalent)
            except ArithmeticSafetyError:
                return _exchange_rate_clarification(cur, amt_label, invalid=True, amharic=amharic)
        draft.original_amount = foreign_amount
        draft.original_currency = cur
        draft.amount = etb_total
        draft.currency = "ETB"
        draft.exchange_rate = None
        return None

    return _exchange_rate_clarification(cur, amt_label, invalid=False, amharic=amharic)


def _public_data(draft: Draft) -> dict[str, object]:
    event = draft.event_type
    data: dict[str, object] = {}
    if event in {"sale", "purchase", "sale_return", "inventory_adjustment"}:
        data["item"] = draft.item
        data["quantity"] = to_json_number(draft.quantity) if draft.quantity is not None else None
    if event in {"sale", "purchase", "sale_return", "expense", "customer_debt", "debt_payment"}:
        data["amount"] = to_json_number(draft.amount) if draft.amount is not None else None
    if event == "expense":
        data["description"] = draft.description
        if draft.category:
            data["category"] = draft.category
    if event == "inventory_adjustment":
        data["reason"] = draft.reason
    if event == "customer_debt":
        data["customer"] = draft.customer
        data["direction"] = draft.direction
    if event == "debt_payment":
        data["customer"] = draft.customer
        if draft.note:
            data["note"] = draft.note
    if event == "sale":
        if draft.customer:
            data["customer"] = draft.customer
        if (
            draft.paid_amount is not None
            and draft.amount is not None
            and draft.paid_amount < draft.amount
        ):
            data["paid_amount"] = to_json_number(draft.paid_amount)
    if event == "sale_return":
        if draft.customer:
            data["customer"] = draft.customer
        if draft.unit:
            data["unit"] = draft.unit
    if event == "purchase" and draft.supplier:
        data["supplier"] = draft.supplier
    if event in {"sale", "purchase", "sale_return", "expense", "customer_debt", "debt_payment"}:
        data["currency"] = draft.currency or "ETB"
        if draft.original_amount is not None:
            data["original_amount"] = to_json_number(draft.original_amount)
        if draft.original_currency:
            data["original_currency"] = draft.original_currency
        if draft.exchange_rate is not None:
            data["exchange_rate"] = to_json_number(draft.exchange_rate)
    if draft.date:
        data["date"] = draft.date
    return {key: value for key, value in data.items() if value is not None}


def _scope_question(evidence: Evidence, item: str, *, event: str | None = None) -> str:
    money = _money_phrase(evidence)
    quantity = evidence.quantity_surface or (
        to_json_number(evidence.quantity) if evidence.quantity is not None else "them"
    )
    if event == "sale_return":
        return (
            f"Is {money} the total refund for all {quantity} {item}, "
            f"or {money} per {_singular(item)}?"
        )
    return (
        f"Is {money} the total for all {quantity} {item}, "
        f"or {money} per {_singular(item)}?"
    )


def _money_phrase(evidence: Evidence) -> str:
    money = evidence.money_surface
    if money is None and evidence.money is not None:
        money = str(to_json_number(evidence.money))
    if money is None:
        money = "that price"
    if evidence.currency_surface:
        return f"{money} {evidence.currency_surface}"
    return str(money)


def _format_choice_list(options: Sequence[str]) -> str:
    items = list(options)
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} or {items[1]}"
    return ", ".join(items[:-1]) + f", or {items[-1]}"


def _zero_quantity_question(
    event: str | None,
    draft: Draft,
    evidence: Evidence,
    item: str,
    *,
    language: str = "en",
) -> str:
    amharic = is_amharic_language(language) or (_ETHIOPIC_RE.search(evidence.original) is not None)
    if amharic:
        if event == "purchase":
            return f"ብዛቱ ከዜሮ በላይ መሆን አለበት። ስንት {item} ገዙ?"
        if event == "sale_return":
            return f"ብዛቱ ከዜሮ በላይ መሆን አለበት። ስንት {item} ተመለሱ?"
        if event == "inventory_adjustment":
            return f"ብዛቱ ከዜሮ በላይ መሆን አለበት። ስንት {item} ነው የተለወጠው?"
        return f"ብዛቱ ከዜሮ በላይ መሆን አለበት። ስንት {item} ሸጡ?"
    if event == "purchase":
        return f"Quantity must be greater than zero. How many {item} did you buy?"
    if event == "sale_return":
        return f"Quantity must be greater than zero. How many {item} were returned?"
    if event == "inventory_adjustment":
        if draft.reason and draft.reason != "adjustment":
            return f"Quantity must be greater than zero. How many {item} were {draft.reason}?"
        return f"Quantity must be greater than zero. How many {item} changed?"
    return f"Quantity must be greater than zero. How many {item} did you sell?"


def _one_question(
    name: str,
    draft: Draft,
    evidence: Evidence,
    item: str,
    *,
    item_options: Sequence[str] | None = None,
    language: str = "en",
) -> str:
    event = draft.event_type or evidence.speech
    if name == "item":
        if event == "purchase":
            stem = "Which item did you buy"
        elif event == "sale_return":
            stem = "Which item was returned"
        elif event == "inventory_adjustment":
            stem = "Which item changed"
        else:
            stem = "Which item did you sell"
        if item_options and len(item_options) > 1:
            return f"{stem}: {_format_choice_list(item_options)}?"
        return f"{stem}?"
    if name == "description":
        return "What was the expense for?"
    if name == "quantity":
        if _is_zero_quantity(draft, evidence):
            return _zero_quantity_question(event, draft, evidence, item, language=language)
        if evidence.negative_quantity:
            if event == "purchase":
                return f"Please provide a valid positive quantity of {item} bought."
            if event == "sale_return":
                return f"Please provide a valid positive quantity of {item} returned."
            return f"Please provide a valid positive quantity of {item} sold."
        if event == "purchase":
            return f"How many {item} did you buy?"
        if event == "sale_return":
            return f"How many {item} were returned?"
        if event == "inventory_adjustment":
            reason = draft.reason or "changed"
            return f"How many {item} were {reason}?"
        return f"How many {item} did you sell?"
    if name == "amount":
        if evidence.negative_amount:
            if event == "purchase":
                return "Please provide a valid positive price for the purchase."
            if event == "sale_return":
                return "Please provide a valid positive refund amount."
            if event == "expense":
                return "Please provide a valid positive amount for the expense."
            if event == "customer_debt":
                return "Please provide a valid positive amount for the debt."
            if event == "debt_payment":
                return "Please provide a valid positive amount for the payment."
            return "Please provide a valid positive price for the sale."
        if draft.discount_unclear or evidence.discount_unclear:
            if draft.discount_type is not None:
                return (
                    "The discount is greater than or equal to the total price. "
                    "What was the final amount?"
                )
            return "How much was the discount, or what was the final amount?"
        if event == "purchase":
            return "How much was the purchase?"
        if event == "sale_return":
            if draft.quantity is not None and draft.quantity > 0 and draft.item:
                qty_s = to_json_number(draft.quantity)
                return f"How much did you refund for the {qty_s} {draft.item}?"
            if draft.item:
                return f"How much did you refund for the {draft.item}?"
            return "How much did you refund?"
        if event == "expense":
            return "How much was the expense?"
        if event == "customer_debt":
            return _debt_amount_question(draft)
        if event == "debt_payment":
            if draft.customer:
                return f"How much did {draft.customer} pay?"
            return "How much was the payment?"
        return "How much was the sale?"
    if name == "customer":
        if (
            event == "sale"
            and draft.amount is not None
            and draft.paid_amount is not None
            and draft.paid_amount < draft.amount
        ):
            unpaid = to_json_number(draft.amount - draft.paid_amount)
            currency = draft.currency or "ETB"
            return f"Who owes the remaining {unpaid} {currency}?"
        if event == "debt_payment":
            return "Who made the payment?"
        return "Who is the customer?"
    if name == "direction":
        if draft.customer:
            return f"Does {draft.customer} owe you, or do you owe {draft.customer}?"
        return "Who owes whom?"
    if name == "reason":
        return "Why did the inventory change?"
    if name == "currency":
        return "Which currency was that?"
    if name == "date":
        return "What date should I use? Please give a specific date as YYYY-MM-DD."
    if name == "amount_scope":
        return _scope_question(evidence, item, event=event)
    return "Please state the missing detail."


def _join_parts(
    names: list[str],
    draft: Draft,
    evidence: Evidence,
    item: str,
    *,
    item_options: Sequence[str] | None = None,
    language: str = "en",
) -> str:
    parts = [
        _one_question(
            name,
            draft,
            evidence,
            item,
            item_options=item_options,
            language=language,
        )
        for name in names
    ]
    return " ".join(parts)


def _debt_amount_question(draft: Draft) -> str:
    name = draft.customer or "the customer"
    if draft.direction == "owed_to_business":
        return f"How much does {name} owe you?"
    if draft.direction == "owed_by_business":
        return f"How much do you owe {name}?"
    return "How much is the debt?"


def _singular(noun: str) -> str:
    if " of " in noun:
        head, tail = noun.split(" of ", 1)
        return f"{_singular(head)} of {tail}"
    if noun.endswith("sses"):
        return noun[:-2]
    if len(noun) > 2 and noun.endswith("s") and not noun.endswith("ss"):
        return noun[:-1]
    return noun


def _plural_item(noun: str) -> str:
    if not noun or _ETHIOPIC_RE.search(noun) is not None:
        return noun
    if noun.endswith("s"):
        return noun
    return f"{noun}s"


def _phrase(value: str | None, text: str) -> str | None:
    if value is None:
        return None
    cleaned = re.sub(r"\s+", " ", value).strip(" \t\r\n.,!?:;\"'")
    if not cleaned or len(cleaned) > _PHRASE_LIMIT:
        return None
    if cleaned.lower() not in text.lower():
        return None
    return cleaned


_LEADING_NUMBER_RE = re.compile(r"^\d[\d,]*(?:\.\d+)?\s+(.+)$")


def _sanitize_model_item(value: str | None, text: str) -> str | None:
    phrase = _phrase(value, text)
    if phrase is None:
        return None
    lead_num = _LEADING_NUMBER_RE.match(phrase)
    if lead_num is not None:
        stripped, _unit = strip_unit_from_item(lead_num.group(1), after_quantity=True)
    else:
        after_qty = (
            re.search(
                rf"\b\d[\d,]*(?:\.\d+)?\s+{re.escape(phrase)}\b",
                text,
                re.IGNORECASE,
            )
            is not None
        )
        stripped, _unit = strip_unit_from_item(phrase, after_quantity=after_qty)
    if not stripped or is_unit_word(stripped) or stripped.lower() in VAGUE_ITEMS:
        return None
    return stripped


def _sanitize_draft_item(draft: Draft) -> None:
    if not draft.item:
        return
    stripped, _unit = strip_unit_from_item(draft.item, after_quantity=False)
    if not stripped or is_unit_word(stripped) or stripped.lower() in VAGUE_ITEMS:
        draft.item = None
    else:
        draft.item = stripped


def _sanitize_draft_numbers(draft: Draft) -> None:
    if draft.quantity is not None and (
        not draft.quantity.is_finite() or abs(draft.quantity) > MAX_QUANTITY
    ):
        draft.quantity = None
    if draft.amount is not None and (
        not draft.amount.is_finite() or draft.amount <= 0 or draft.amount > MAX_AMOUNT
    ):
        draft.amount = None
    if draft.unit_price is not None and (
        not draft.unit_price.is_finite()
        or draft.unit_price <= 0
        or draft.unit_price > MAX_AMOUNT
    ):
        draft.unit_price = None
    if draft.paid_amount is not None and (
        not draft.paid_amount.is_finite()
        or draft.paid_amount < 0
        or draft.paid_amount > MAX_AMOUNT
    ):
        draft.paid_amount = None
    if draft.owed_amount is not None and (
        not draft.owed_amount.is_finite()
        or draft.owed_amount < 0
        or draft.owed_amount > MAX_AMOUNT
    ):
        draft.owed_amount = None
    if draft.exchange_rate is not None and (
        not draft.exchange_rate.is_finite()
        or draft.exchange_rate <= 0
        or draft.exchange_rate > MAX_AMOUNT
    ):
        draft.exchange_rate_invalid = True
        draft.exchange_rate = None


def _direction(value: str | None, text: str) -> str | None:
    if re.search(r"\bowes\s+me\b|\bowed\s+me\b", text, re.IGNORECASE):
        return "owed_to_business"
    if re.search(r"\bi\s+owe\b", text, re.IGNORECASE):
        return "owed_by_business"
    if value in {"owed_to_business", "owed_by_business"} and re.search(r"\bowes?\b", text, re.I):
        return None
    return None


def _enforce_inventory_direction(draft: Draft, evidence: Evidence) -> None:
    """The utterance, not the model, decides whether stock went up or down."""
    if draft.event_type != "inventory_adjustment":
        return
    polarity = inventory_polarity(evidence.original)
    reason = inventory_reason(evidence.original)
    if polarity == "loss":
        if draft.quantity is not None:
            draft.quantity = -abs(draft.quantity)
        if reason is not None:
            draft.reason = reason
        return
    if polarity == "gain":
        if draft.quantity is not None:
            draft.quantity = abs(draft.quantity)
        if reason is not None:
            draft.reason = reason
        return
    if evidence.zero_quantity or draft.reason == "adjustment":
        draft.reason = draft.reason or "adjustment"
        return
    draft.quantity = None
    draft.reason = None
    if polarity != "ambiguous":
        draft.event_type = None


def _explicit_money_amount(draft: Draft, evidence: Evidence) -> Decimal | None:
    """Accept an amount only when the text calls that number a price.

    A quantity, a date piece, or any other number that merely occurs in the
    utterance is not an amount. Unit-price totals are applied later from the
    parsed quantity and the explicit unit price.
    """
    if evidence.vague_amount or evidence.money is None or draft.amount is None:
        return None
    if evidence.quantity is not None:
        return None
    if draft.amount != evidence.money:
        return None
    if any(draft.amount == number for number in evidence.quantity_values):
        return None
    return evidence.money


def _currency_in_text(code: str, text: str) -> bool:
    if code == "ETB":
        return (
            re.search(r"\b(birr|br|etb|ethiopian\s+birr)\b", text, re.IGNORECASE) is not None
            or "ብር" in text
        )
    if code == "USD":
        return (
            "$" in text
            or "ዶላር" in text
            or re.search(r"\b(?:usd|us\s+dollars?|dollars?)\b", text, re.IGNORECASE) is not None
        )
    if code == "EUR":
        return (
            "€" in text
            or "ዩሮ" in text
            or re.search(r"\b(?:eur|euros?)\b", text, re.IGNORECASE) is not None
        )
    if code == "GBP":
        return (
            "£" in text
            or "ፓውንድ" in text
            or re.search(r"\b(?:gbp|pounds?)\b", text, re.IGNORECASE) is not None
        )
    if code == "KES":
        return (
            re.search(r"\b(?:kes|kenyan\s+shillings?)\b", text, re.IGNORECASE) is not None
        )
    return code.lower() in text.lower()
