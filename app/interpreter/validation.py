"""Semantic checks that run after rules or the model. The model is not the only gate."""

from __future__ import annotations

import re
from collections.abc import Sequence
from decimal import Decimal

from app.interpreter.followup import build_update_from_llm_draft
from app.interpreter.normalization import (
    MAX_AMOUNT,
    MAX_QUANTITY,
    ArithmeticSafetyError,
    apply_discount,
    multiply_unit_price,
    normalize_currency,
    parse_iso_date,
    to_json_number,
)
from app.interpreter.raw import Draft
from app.interpreter.rules import (
    VAGUE_ITEMS,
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
    is_unit_word,
    normalize_known_items_total,
    resolve_amharic_item_alias,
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
_EVENTS = {"sale", "expense", "purchase", "inventory_adjustment", "customer_debt", "debt_payment"}
_PHRASE_LIMIT = 80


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


def finalize(
    draft: Draft,
    text: str,
    *,
    known_items: Sequence[str] = (),
    recent_items: Sequence[str] = (),
    known_items_total: int | None = None,
    confirmed_new_item: str | None = None,
    recent_event: RecentEvent | None = None,
) -> InterpretationResult:
    """Apply source-text evidence, then accept an event or ask for what is missing."""
    evidence = analyze(text)
    if evidence.speech == "chitchat":
        return chitchat_clarification()
    if evidence.speech == "compound_request":
        return compound_request_clarification()
    if evidence.speech == "unsupported_profit":
        return unsupported_profit_clarification()
    if evidence.speech == "query" or (draft.kind == "query" and evidence.speech == "query"):
        return QueryResult(type="query", query=text.strip())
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
            return QueryResult(type="query", query=text.strip())
    return decide(
        grounded,
        evidence,
        known_items=known_items,
        recent_items=recent_items,
        known_items_total=known_items_total,
        confirmed_new_item=confirmed_new_item,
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
    )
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
    else:
        grounded.date = parse_iso_date(draft.date) if draft.date and draft.date in text else None
        if evidence.relative_date or evidence.date_invalid:
            grounded.date = None

    if grounded.event_type is None:
        grounded.kind = "clarification"
    return grounded


def decide(
    draft: Draft,
    evidence: Evidence,
    *,
    known_items: Sequence[str] = (),
    recent_items: Sequence[str] = (),
    known_items_total: int | None = None,
    confirmed_new_item: str | None = None,
) -> InterpretationResult:
    _sanitize_draft_numbers(draft)
    _sanitize_draft_item(draft)
    _enforce_inventory_direction(draft, evidence)
    if draft.event_type not in _EVENTS:
        return targeted_unknown_clarification(evidence)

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

    normalized_total = normalize_known_items_total(known_items_total)
    clean_recent = build_item_candidates(recent_items, ())
    item_candidates = build_item_candidates(recent_items, known_items)
    has_inventory_knowledge = normalized_total is not None or bool(item_candidates)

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
            question=build_question(missing, draft, evidence, item_options=item_options),
            missing_fields=missing,
            options=options,
        )
    if draft.date is not None and parse_iso_date(draft.date) is None:
        return ClarificationResult(
            type="clarification",
            question="What date should I use? Please give a specific date as YYYY-MM-DD.",
            missing_fields=["date"],
        )
    if (
        draft.event_type in {"sale", "inventory_adjustment"}
        and draft.item
        and has_inventory_knowledge
        and not _is_confirmed_new_item(draft.item, confirmed_new_item)
        and find_exact_item_match(draft.item, item_candidates) is None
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


def collect_missing(draft: Draft, evidence: Evidence) -> list[str]:
    event = draft.event_type
    missing: list[str] = []
    if event in {"sale", "purchase", "inventory_adjustment"} and not draft.item:
        missing.append("item")
    if event == "inventory_adjustment" and (draft.quantity is None or draft.quantity == 0):
        missing.append("quantity")
    if event in {"sale", "purchase"} and (draft.quantity is None or draft.quantity <= 0):
        missing.append("quantity")

    if event in {"sale", "purchase"}:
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
) -> str:
    event = draft.event_type or evidence.speech
    item = draft.item or "items"
    names = set(missing)

    if "amount_scope" in names and "quantity" not in names and "item" not in names:
        question = _scope_question(evidence, item)
        extras = [name for name in missing if name != "amount_scope"]
        if not extras:
            return question
        return f"{question} {_join_parts(extras, draft, evidence, item, item_options=item_options)}"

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
        names == {"quantity", "amount"}
        and event == "sale"
        and not evidence.negative_quantity
        and not evidence.negative_amount
        and not (draft.discount_unclear or evidence.discount_unclear)
    ):
        return f"How many {item} did you sell, and for how much?"
    if (
        names == {"quantity", "amount"}
        and event == "purchase"
        and not evidence.negative_quantity
        and not evidence.negative_amount
        and not (draft.discount_unclear or evidence.discount_unclear)
    ):
        return f"How many {item} did you buy, and for how much?"
    if names == {"description", "amount"}:
        return "What did you spend, and how much was it?"
    if names == {"quantity", "amount_scope"}:
        price = _money_phrase(evidence)
        verb = "buy" if event == "purchase" else "sell"
        return (
            f"How many {item} did you {verb}? "
            f"Say whether {price} is the total or the price per {_singular(item)}."
        )
    if len(missing) == 1:
        return _one_question(missing[0], draft, evidence, item, item_options=item_options)
    return _join_parts(missing, draft, evidence, item, item_options=item_options)


def _apply_unit_total(draft: Draft) -> None:
    scope = draft.amount_scope
    if draft.event_type not in {"sale", "purchase", "customer_debt"} or scope != "unit":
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


def _public_data(draft: Draft) -> dict[str, object]:
    event = draft.event_type
    data: dict[str, object] = {}
    if event in {"sale", "purchase", "inventory_adjustment"}:
        data["item"] = draft.item
        data["quantity"] = to_json_number(draft.quantity) if draft.quantity is not None else None
    if event in {"sale", "purchase", "expense", "customer_debt", "debt_payment"}:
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
    if event == "purchase" and draft.supplier:
        data["supplier"] = draft.supplier
    if event in {"sale", "purchase", "expense", "customer_debt", "debt_payment"}:
        data["currency"] = draft.currency or "ETB"
    if draft.date:
        data["date"] = draft.date
    return {key: value for key, value in data.items() if value is not None}


def _scope_question(evidence: Evidence, item: str) -> str:
    money = _money_phrase(evidence)
    quantity = evidence.quantity_surface or (
        to_json_number(evidence.quantity) if evidence.quantity is not None else "them"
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


def _one_question(
    name: str,
    draft: Draft,
    evidence: Evidence,
    item: str,
    *,
    item_options: Sequence[str] | None = None,
) -> str:
    event = draft.event_type or evidence.speech
    if name == "item":
        if event == "purchase":
            stem = "Which item did you buy"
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
        if evidence.negative_quantity:
            if event == "purchase":
                return f"Please provide a valid positive quantity of {item} bought."
            return f"Please provide a valid positive quantity of {item} sold."
        if event == "purchase":
            return f"How many {item} did you buy?"
        if event == "inventory_adjustment":
            reason = draft.reason or "changed"
            return f"How many {item} were {reason}?"
        return f"How many {item} did you sell?"
    if name == "amount":
        if evidence.negative_amount:
            if event == "purchase":
                return "Please provide a valid positive price for the purchase."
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
        return _scope_question(evidence, item)
    return "Please state the missing detail."


def _join_parts(
    names: list[str],
    draft: Draft,
    evidence: Evidence,
    item: str,
    *,
    item_options: Sequence[str] | None = None,
) -> str:
    parts = [
        _one_question(name, draft, evidence, item, item_options=item_options)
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
    return code.lower() in text.lower()
