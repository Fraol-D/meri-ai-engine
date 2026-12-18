"""Combine a caller-supplied clarification with the user's answer.

The service stays stateless. Nothing here is stored. The caller either sends
``context`` or the single text block the Meri frontend already builds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from app.interpreter.corrections import (
    normalize_inline_corrections,
    partition_corrections,
    revise_corrections,
)
from app.interpreter.multi_item import parse_multi_item_reply
from app.interpreter.normalization import (
    MAX_QUANTITY,
    find_concrete_dates,
    mask_spans,
    scan_concrete_dates,
    strip_concrete_dates,
    to_json_number,
)
from app.interpreter.references import (
    extract_stock_query_item,
    find_reference_phrase,
    rewrite_reference_in_text,
)
from app.interpreter.rules import (
    _BUSINESS_SUMMARY_QUERY_RE,
    _ETB_CUR_EXPR,
    _FX_EQUATION_RE,
    _FX_PAREN_ETB_RE,
    _FX_PER_RE,
    _FX_RATE_KEYWORD_RE,
    _INVENTORY_VALUE_QUERY_RE,
    _OMITTED_DATE_RE,
    _YESTERDAY_DATE_RE,
    CURRENCY_RE,
    FUTURE_RELATIVE_DATE_RE,
    NUMBER_EXPR,
    NUMBER_RE,
    RELATIVE_DATE_RE,
    TOTAL_RE,
    UNIT_CUE_RE,
    VAGUE_ITEMS,
    BulkDeleteScope,
    Evidence,
    _is_money,
    _parse_number,
    analyze,
    detect_bulk_delete_scope,
    is_query,
)
from app.interpreter.units import (
    CONTAINER_UNITS,
    UNIT_WORDS,
    canonical_item_key,
    is_unit_word,
)
from app.schemas.requests import RecentEvent

# The production frontend posts one string. It has no context object.
_FRONTEND_CONTINUATION_RE = re.compile(
    r"\A\s*Original user statement:\s*(?P<original>\S.*?)\n"
    r"(?:\s*Clarification question:\s*(?P<question>.*?)\n)?"
    r"(?:\s*Missing fields:\s*(?P<fields>.*?)\n)?"
    r"\s*User clarification answer:\s*(?P<answer>.*?)"
    r"(?:\n\s*Resolve the original request using the clarification answer\.?)?\s*\Z",
    re.IGNORECASE | re.DOTALL,
)
_POLITE_PREFIX_RE = re.compile(
    r"^(?:(?:okay|ok|yes|yeah|yep|sure|alright|right)(?:\s*[,!:.]\s*|\s+))+",
    re.IGNORECASE,
)
_STANDALONE_POLITE_RE = re.compile(
    r"^(?:okay|ok|yes|yeah|yep|sure|alright|right)\s*[.!?]*$",
    re.IGNORECASE,
)
_ANSWER_PART_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\r?\n+")
_SCOPE_ANSWER_RE = re.compile(
    r"^(?:(?:it(?:'s|\s+(?:is|was))|that(?:'s|\s+(?:is|was))|"
    r"(?:the\s+)?(?:price|cost|amount)\s+(?:is|was))\s+)?"
    r"(?P<cue>"
    r"(?:for\s+)?each(?:\s+(?:one|[a-z]+))?|"
    r"apiece|a\s+piece|per\s+[a-z]+(?:\s+of\s+[a-z]+)?|"
    r"(?:the\s+|a\s+)?unit\s+(?:price|cost)|"
    r"(?:the\s+)?total(?:\s+(?:amount|price|cost))?(?:\s+for\s+all(?:\s+\S+){0,3})?|"
    r"in\s+total|all\s+together|altogether|"
    r"for\s+all(?:\s+\S+){0,3}|for\s+both(?:\s+\S+){0,3}|all\s+of\s+them|"
    r"እያንዳንዱ|በአንዱ|ለአንዱ|በጠቅላላ|ጠቅላላ|በአጠቃላይ|አጠቃላይ"
    r")\s*[.!?]*$",
    re.IGNORECASE,
)
_SCOPE_QUESTION_PARTS_RE = re.compile(
    r"^\s*Is\s+"
    r"(?P<price>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?[kK]?"
    r"(?:\s+(?:ethiopian\s+birr|birr|etb|br|us\s+dollars?|dollars?|usd|"
    r"euros?|eur|pounds?|gbp|kenyan\s+shillings?|kes|ብር|ዶላር|ዩሮ|ፓውንድ))?)"
    r"\s+the\s+total(?:\s+refund)?\s+for\s+all\s+"
    r"(?P<qty>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|[A-Za-z\u1200-\u137F]+)\s+"
    r"(?P<item>.+?),\s+or\s+(?P=price)\s+per\s+",
    re.IGNORECASE,
)
_BARE_NUMBER_RE = re.compile(
    rf"^(?P<number>{NUMBER_RE.pattern})\s*[.!?]*$",
    re.IGNORECASE,
)
_VAGUE_QUANTIFIER_PREFIX_RE = r"(?:(?:a\s+few|a\s+lot\s+of|lots\s+of|some|many|several)\s+)?"
_NEW_REQUEST_RE = re.compile(
    r"^(?:how\b|what(?:'s|s)?\b|who\b|where\b|when\b|which\b|why\b|"
    r"(?:did|do|have|am|is|are)\s+(?:i|we|you|there)\b|"
    r"(?:i|we)\s+(?:just\s+|have\s+|had\s+)?"
    r"(?:sold|bought|spent|lost|found|owe|paid|repaid|settled|purchased|"
    r"refunded|returned|stocked\s+in)\b|"
    r"(?:customer|client|buyer)\s+(?:returned|brought\s+back)\b|"
    r"(?:refund(?:ed)?|return(?:ed)?|undo)\s+|"
    r"cancel\s+(?:(?:the|last|that|this)\s+)*(?:.+?\s+)?sale\b|"
    r"stock(?:ed|ing)?\s+in\b|"
    r"(?:record(?!\s+(?:it\s+)?as\b)|add)\s+|"
    r"(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|"
    r"thanks|thank\s+you|yo|sup)\b)",
    re.IGNORECASE,
)
_CONVERSATIONAL_CHITCHAT_RE = re.compile(
    r"^(?:what(?:'s|s|\s+is)\s+up\b|how\s+are\s+(?:you|u)\b|"
    r"how(?:'s|s|\s+is)\s+it\s+going\b|who\s+are\s+(?:you|u)\b|"
    r"what\s+can\s+you\s+do\b|are\s+you\s+there\b|"
    r"hi\b|hello\b|hey\b|good\s+(?:morning|afternoon|evening)\b|"
    r"thanks\b|thank\s+you\b|yo\b|sup\b|"
    r"never\s*mind\b|cancel\s*[.!?]*$|forget\s+it\b)",
    re.IGNORECASE,
)
_LEADING_PRICE_RE = re.compile(
    r"^(?:(?:with\s+(?:a\s+)?(?:unit\s+)?price(?:\s+of)?|at\s+(?:a\s+)?(?:unit\s+)?price(?:\s+of)?|"
    r"for|at)\s+)",
    re.IGNORECASE,
)
_NEW_ITEM_PREFIX_RE = re.compile(
    r"^new\s+item\s*:\s*(?P<item>.+?)\s*[.!?]*$",
    re.IGNORECASE,
)
_CONFIRM_NEW_ITEM_RE = re.compile(
    r"^(?:"
    r"(?:yes|yeah|yep|sure|ok|okay)"
    r"(?:[\s,!.:]+(?:(?:it(?:'s|\s+is)\s+(?:a\s+)?)?new(?:\s+item)?|"
    r"(?:record|add)(?:\s+it)?\s+as\s+(?:a\s+)?new(?:\s+item)?))?|"
    r"(?:it(?:'s|\s+is)\s+(?:a\s+)?)?new(?:\s+item)?|"
    r"(?:record|add)(?:\s+it)?\s+as\s+(?:a\s+)?new(?:\s+item)?"
    r")\s*[.!?]*$",
    re.IGNORECASE,
)
_UNKNOWN_ITEM_QUESTION_RES = (
    re.compile(r'I don\'t see "(?P<item>[^"]+)" in your stock', re.IGNORECASE),
    re.compile(r'^"(?P<item>[^"]+)" is not in your stock yet', re.IGNORECASE),
    re.compile(r'^"(?P<item>[^"]+)" በክምችትዎ ውስጥ አልተገኘም'),
)
_FX_QUESTION_AMOUNT_RE = re.compile(
    r"(?:should\s+I\s+use\s+for\s+|ለ)(?P<amt>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s+(?P<cur>[A-Z]{3})\b",
)
_FX_REPLY_ETB_TOTAL_RE = re.compile(
    r"^(?:(?:it(?:'s|\s+(?:is|was))|that(?:'s|\s+(?:is|was))|"
    r"(?:the\s+)?total(?:\s+(?:is|was))?|about|around|equals?|=)\s+)*"
    rf"(?P<num>{NUMBER_EXPR})\s*{_ETB_CUR_EXPR}"
    r"(?:\s+(?:total|in\s+total|ጠቅላላ|በጠቅላላ))?\s*[.!?]*$",
    re.IGNORECASE,
)
_FX_REPLY_BARE_RATE_RE = re.compile(
    r"^(?:(?:it(?:'s|\s+(?:is|was))|that(?:'s|\s+(?:is|was))|at|use|@)\s+)*"
    rf"(?P<num>{NUMBER_EXPR})\s*[.!?]*$",
    re.IGNORECASE,
)
_FX_REPLY_CUE_PREFIX_RE = re.compile(
    r"^(?:(?:actually|sorry|no+|nope|i\s+meant?|make\s+it|use)\s*[,:\-]*\s*)+",
    re.IGNORECASE,
)
_PERIOD_ANSWER_PREFIX_RE = re.compile(
    r"^(?:(?:please|for|in|during|from|on|of|show|check|make\s+it)\s+)+",
    re.IGNORECASE,
)
_PERIOD_ANSWER_SUFFIX_RE = re.compile(r"(?:\s+please)+$", re.IGNORECASE)
_PERIOD_ANSWER_RE = re.compile(
    r"^(?:"
    r"today|tonight|yesterday|tomorrow|"
    r"(?:this|the|last|next|past)\s+(?:week|month|year|day|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"(?:last|past|next|in)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:days?|weeks?|months?|years?)|"
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:days?|weeks?|months?|years?)\s+ago|"
    r"all[\s-]+time|overall|so\s+far|ever|lifetime|"
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
    r"(?:\s+\d{1,2}(?:st|nd|rd|th)?)?(?:,?\s+\d{4})?|"
    r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4}|"
    r"ዛሬ|ትናንትና|ትላንትና|ትናንት|ትላንት|ነገ|"
    r"ይህ\s+(?:ሳምንት|ወር|ዓመት)|ባለፈው\s+(?:ሳምንት|ወር|ዓመት)|"
    r"የሚቀጥለው\s+(?:ሳምንት|ወር|ዓመት)|ሁልጊዜ"
    r")$",
    re.IGNORECASE,
)
_TOTAL_CUES = {
    "total",
    "the total",
    "total amount",
    "the total amount",
    "total price",
    "the total price",
    "in total",
    "all together",
    "altogether",
    "for all",
    "for all of them",
    "for both",
    "for both of them",
    "all of them",
    "በጠቅላላ",
    "ጠቅላላ",
    "በአጠቃላይ",
    "አጠቃላይ",
}
_UNIT_CUES = {
    "each",
    "each one",
    "unit price",
    "the unit price",
    "a unit price",
    "per unit",
    "እያንዳንዱ",
    "በአንዱ",
    "ለአንዱ",
}


_BULK_DELETE_CANCEL_REPLIES = frozenset(
    {
        "cancel",
        "no",
        "nope",
        "never mind",
        "nevermind",
        "stop",
        "abort",
        "don't",
        "dont",
        "do not",
        "keep them",
        "keep my records",
        "አይ",
        "ተወው",
        "አታጥፋ",
        "ይቅር",
    }
)
_BULK_DELETE_CONFIRM_REPLIES = frozenset(
    {
        "yes delete all",
        "yes delete all sales",
        "yes delete all expenses",
        "yes delete all purchases",
        "yes delete all debts",
        "yes delete all customer debts",
        "yes delete all inventory adjustments",
        "yes delete all stock adjustments",
        "confirm",
        "confirm delete",
        "confirm delete all",
        "yes",
        "yes please",
        "delete all",
        "አዎ",
        "አዎ ሁሉንም አጥፋ",
        "አዎ ሁሉንም ሰርዝ",
        "አዎ ሰርዝ",
        "አዎ አጥፋ",
    }
)
_BULK_DELETE_QUESTION_SCOPES: tuple[tuple[BulkDeleteScope, str], ...] = (
    ("inventory_adjustment", "inventory adjustment"),
    ("customer_debt", "customer debt"),
    ("sale", "sales record"),
    ("expense", "expense"),
    ("purchase", "purchase"),
)


@dataclass(frozen=True)
class Continuation:
    """Original utterance and optional item/event context supplied by the caller."""

    original_text: str = ""
    missing_fields: tuple[str, ...] = ()
    question: str | None = None
    known_items: tuple[str, ...] = ()
    recent_items: tuple[str, ...] = ()
    known_items_total: int | None = None
    recent_event: RecentEvent | None = None
    recent_events: tuple[RecentEvent, ...] = ()


@dataclass(frozen=True)
class ResolvedUtterance:
    """One utterance, or a correction that named no replacement."""

    text: str
    unresolved_correction: bool = False
    ambiguous_number: str | None = None
    unrelated_message: bool = False
    confirmed_new_item: str | None = None
    cancelled_multi_item: bool = False
    bulk_delete_action: Literal["confirm", "cancel", "reask"] | None = None
    bulk_delete_scope: BulkDeleteScope | None = None


@dataclass(frozen=True)
class _ComposeResult:
    text: str
    unresolved: bool = False
    ambiguous_number: str | None = None
    unrelated: bool = False
    confirmed_new_item: str | None = None
    cancelled_multi_item: bool = False
    bulk_delete_action: Literal["confirm", "cancel", "reask"] | None = None
    bulk_delete_scope: BulkDeleteScope | None = None


@dataclass(frozen=True)
class _ParsedContinuation:
    original: str
    answer: str
    missing_fields: tuple[str, ...]
    question: str | None = None


def resolve_utterance(text: str, continuation: Continuation | None = None) -> ResolvedUtterance:
    """Return one utterance the existing rules can interpret."""
    normalized = text.replace("\r\n", "\n").strip()
    parsed = _parse_frontend_continuation(normalized)
    has_continuation = continuation is not None and (
        bool(continuation.original_text.strip())
        or "bulk_delete_confirmation"
        in {field.strip().lower() for field in continuation.missing_fields}
    )
    if has_continuation and continuation is not None:
        original = continuation.original_text.strip()
        missing = continuation.missing_fields
        question = continuation.question
        answer = normalized
        if parsed is not None:
            answer = parsed.answer
            if not missing:
                missing = parsed.missing_fields
            if not question:
                question = parsed.question
        composed = _compose(original, answer, missing, question=question)
    elif parsed is not None:
        composed = _compose(
            parsed.original,
            parsed.answer,
            parsed.missing_fields,
            question=parsed.question,
        )
    else:
        composed = _ComposeResult(normalized)
    if composed.bulk_delete_action is not None:
        return ResolvedUtterance(
            composed.text,
            bulk_delete_action=composed.bulk_delete_action,
            bulk_delete_scope=composed.bulk_delete_scope,
        )
    if composed.cancelled_multi_item:
        return ResolvedUtterance(composed.text, cancelled_multi_item=True)
    if composed.unrelated:
        return ResolvedUtterance(composed.text, unrelated_message=True)
    if composed.unresolved:
        return ResolvedUtterance(
            composed.text,
            unresolved_correction=True,
            ambiguous_number=composed.ambiguous_number,
        )
    # A raw utterance can carry the correction in a later sentence.
    revised = revise_corrections(composed.text)
    return ResolvedUtterance(
        revised.text,
        unresolved_correction=revised.unresolved,
        ambiguous_number=revised.ambiguous_number,
        confirmed_new_item=composed.confirmed_new_item,
    )


def _parse_frontend_continuation(text: str) -> _ParsedContinuation | None:
    match = _FRONTEND_CONTINUATION_RE.match(text)
    if match is None:
        return None
    raw_fields = match.group("fields") or ""
    fields = tuple(
        field.strip()
        for field in raw_fields.split(",")
        if field.strip()
    )
    raw_question = (match.group("question") or "").strip()
    return _ParsedContinuation(
        original=match.group("original").strip(),
        answer=match.group("answer").strip(),
        missing_fields=fields,
        question=raw_question or None,
    )


def _compose(
    original: str,
    answer: str,
    missing: tuple[str, ...],
    *,
    question: str | None = None,
) -> _ComposeResult:
    original = original.strip()
    answer = normalize_inline_corrections(answer.strip())
    if not answer:
        return _ComposeResult(original)
    missing_set = {field.strip().lower() for field in missing if field.strip()}
    if "intent" in missing_set:
        # Prior turn had no active transaction (chitchat, profit, or unknown).
        return _ComposeResult(answer)
    if "bulk_delete_confirmation" in missing_set:
        return _handle_bulk_delete_confirmation_answer(
            original,
            answer,
            question=question,
        )
    multi_reply = parse_multi_item_reply(original, answer, question=question)
    if multi_reply is not None:
        if multi_reply.cancelled:
            return _ComposeResult(answer, cancelled_multi_item=True)
        if multi_reply.rewritten:
            return _ComposeResult(multi_reply.rewritten)
    if _is_unrelated_conversational(answer):
        return _ComposeResult(answer, unrelated=True)
    if _is_new_request(answer):
        # A pending clarification must not reclassify a complete new utterance.
        # "I just sold ..." does not match the frontend's "i sold " prefix, so
        # the frontend wraps it. The answer itself is the request.
        return _ComposeResult(answer)
    if not original:
        return _ComposeResult(answer)

    if "period" in missing_set:
        return _handle_period_clarification_answer(original, answer)

    container_prefix = _try_resolve_container_prefix(original, answer, missing_set)
    if container_prefix is not None:
        original, remaining_answer = container_prefix
        if not remaining_answer:
            return _ComposeResult(original)
        answer = remaining_answer

    original = _apply_scope_question_context(original, answer, missing_set, question)

    if "exchange_rate" in missing_set and len(_split_answer_parts(answer)) == 1:
        fx_direct = _handle_exchange_rate_clarification_answer(
            original,
            answer,
            question=question,
        )
        if fx_direct is not None:
            return fx_direct

    # Peel a correction before a price answer is glued onto the original.
    # Otherwise "price is 2000" becomes another number beside the old price.
    head, clauses = partition_corrections(answer)
    if clauses:
        if head:
            nested = _compose(original, head, ())
            if nested.unresolved or nested.unrelated:
                return nested
            base = nested.text
        else:
            base = original
        revised = revise_corrections(_join_clauses(base, clauses))
        return _ComposeResult(
            revised.text,
            unresolved=revised.unresolved,
            ambiguous_number=revised.ambiguous_number,
        )

    parts = _split_answer_parts(answer)
    if len(parts) > 1:
        current = original
        confirmed_new_item: str | None = None
        last_index = len(parts) - 1
        for index, part in enumerate(parts):
            is_final = index == last_index
            part_missing = missing if is_final else ()
            step = _compose_single(
                current,
                part,
                part_missing,
                is_final=is_final,
                question=question if is_final else None,
            )
            if step.unresolved or step.unrelated:
                return step
            current = step.text
            if step.confirmed_new_item:
                confirmed_new_item = step.confirmed_new_item
        return _ComposeResult(current, confirmed_new_item=confirmed_new_item)

    result = _compose_single(original, answer, missing, is_final=True, question=question)
    if not result.unresolved and not result.unrelated:
        recovered = _recover_missing_scope_qty(result.text, missing_set, question)
        if recovered != result.text:
            return _ComposeResult(recovered, confirmed_new_item=result.confirmed_new_item)
    return result


def _compose_single(
    original: str,
    answer: str,
    missing: tuple[str, ...],
    *,
    is_final: bool,
    question: str | None = None,
) -> _ComposeResult:
    names = {field.strip().lower() for field in missing if field.strip()}
    if "exchange_rate" in names:
        fx_reply = _handle_exchange_rate_clarification_answer(
            original,
            answer,
            question=question,
        )
        if fx_reply is not None:
            return fx_reply
    if "item" in names:
        item_reply = _handle_item_clarification_answer(original, answer, question=question)
        if item_reply is not None:
            return item_reply
    if "date" in names:
        date_reply = _handle_date_clarification_answer(original, answer)
        if date_reply is not None:
            return date_reply
    container_reply = _handle_container_quantity_answer(
        original,
        answer,
        explicit_only="quantity" not in names and bool(names),
    )
    if container_reply is not None:
        return container_reply

    cleaned_answer = _strip_polite_prefix(answer)
    scope = _SCOPE_ANSWER_RE.match(cleaned_answer)
    if scope is not None:
        return _ComposeResult(_ensure_cue(original, _scope_cue(scope.group("cue"))))

    if _is_non_price_container_count(original, cleaned_answer):
        return _ComposeResult(original)

    bare = _BARE_NUMBER_RE.match(cleaned_answer)
    if bare is not None:
        attached = _attach_bare_number(
            original,
            bare.group("number"),
            missing,
            is_final=is_final,
        )
        if attached is not None:
            return _ComposeResult(attached)

    if "quantity" in names and "amount" not in names:
        qty_lead = re.match(rf"^(?P<number>{NUMBER_RE.pattern})\s+\S+", cleaned_answer)
        if qty_lead is not None and analyze(cleaned_answer).money is None:
            attached = _attach_bare_number(
                original,
                qty_lead.group("number"),
                missing,
                is_final=is_final,
            )
            if attached is not None:
                return _ComposeResult(attached)

    if analyze(cleaned_answer).money is None:
        names = {field.strip().lower() for field in missing if field.strip()}
        if "customer" in names:
            attached_customer = _attach_customer(original, cleaned_answer)
            if attached_customer is not None:
                return _ComposeResult(attached_customer)
        if "item" in names:
            attached_item = _attach_item(original, cleaned_answer)
            if attached_item is not None:
                return _ComposeResult(attached_item)
        base = original.rstrip().rstrip(".!?")
        return _ComposeResult(f"{base}. {answer.rstrip('.!?')}.")

    phrase = _LEADING_PRICE_RE.sub("", cleaned_answer).rstrip(".!? ")
    has_unit = UNIT_CUE_RE.search(phrase) is not None
    has_total = TOTAL_RE.search(phrase) is not None
    if not has_unit and not has_total and _price_is_the_total(original, missing):
        phrase = f"{phrase} total"
        has_total = True
    if _same_price(original, phrase):
        if has_unit:
            return _ComposeResult(_ensure_cue(original, "each"))
        if has_total:
            return _ComposeResult(_ensure_cue(original, "total"))
        finished = original if original.endswith(".") else f"{original.rstrip('.!?')}."
        return _ComposeResult(finished)
    names = {field.strip().lower() for field in missing if field.strip()}
    original_ev = analyze(original)
    if (
        not has_unit
        and not has_total
        and original_ev.money is not None
        and ("amount_scope" in names or original_ev.amount_scope == "ambiguous")
    ):
        answer_ev = analyze(phrase)
        if answer_ev.money_surface is not None:
            return _ComposeResult(
                _replace_money_preserving_scope(original, answer_ev.money_surface)
            )
    return _ComposeResult(_attach_price(original, phrase))


def _split_answer_parts(answer: str) -> list[str]:
    """Split accumulated multi-turn clarification answers into ordered parts."""
    raw_parts = [
        part.strip() for part in _ANSWER_PART_SPLIT_RE.split(answer.strip()) if part.strip()
    ]
    if len(raw_parts) == 1:
        comma_parts = [part.strip() for part in re.split(r",\s+", raw_parts[0]) if part.strip()]
        if len(comma_parts) == 2 and _is_number_and_scope_pair(comma_parts[0], comma_parts[1]):
            return comma_parts
        return raw_parts
    non_filler = [part for part in raw_parts if _STANDALONE_POLITE_RE.match(part) is None]
    return non_filler or raw_parts


def _is_number_and_scope_pair(left: str, right: str) -> bool:
    left_clean = _strip_polite_prefix(left)
    right_clean = _strip_polite_prefix(right)
    left_num = _BARE_NUMBER_RE.match(left_clean) is not None
    right_num = _BARE_NUMBER_RE.match(right_clean) is not None
    left_scope = _SCOPE_ANSWER_RE.match(left_clean) is not None
    right_scope = _SCOPE_ANSWER_RE.match(right_clean) is not None
    return (left_num and right_scope) or (left_scope and right_num)


def _join_clauses(base: str, clauses: list[str]) -> str:
    prefix = base.strip()
    tail = " ".join(clause.strip() for clause in clauses)
    if not prefix:
        return tail
    if prefix[-1] not in ".!?":
        prefix += "."
    return f"{prefix} {tail}"


def _apply_scope_question_context(
    original: str,
    answer: str,
    missing_set: set[str],
    question: str | None,
) -> str:
    """Recover the user-supplied amount/quantity echoed in a pending scope question.

    Only applies when the caller sent an amount_scope clarification whose
    previous turn already supplied the missing price (or quantity) and the
    current answer line carries only the latest reply (e.g. "Okay, per shoe").
    """
    if not question or (missing_set and "amount_scope" not in missing_set):
        return original
    q_match = _SCOPE_QUESTION_PARTS_RE.match(question)
    if q_match is None:
        return original
    q_price = q_match.group("price").strip()
    q_qty_raw = q_match.group("qty").strip()
    q_qty = q_qty_raw if _parse_number(q_qty_raw) is not None else None
    orig_ev = analyze(original)
    answer_has_number = NUMBER_RE.search(answer) is not None
    updated = original

    if (
        orig_ev.container_unit is not None
        and orig_ev.item
        and q_qty is not None
    ):
        q_qty_dec = _parse_number(q_qty)
        if q_qty_dec is not None and q_qty_dec > 0:
            updated = _replace_container_quantity(
                updated,
                orig_ev.container_unit,
                orig_ev.item,
                q_qty_dec,
            )
            orig_ev = analyze(updated)

    if (
        orig_ev.money is None
        and "amount" not in missing_set
        and orig_ev.speech in {"sale", "purchase", "sale_return", "customer_debt"}
    ):
        if not answer_has_number:
            updated = _attach_price(updated, q_price)
        else:
            bare = _BARE_NUMBER_RE.match(_strip_polite_prefix(answer))
            q_price_num = NUMBER_RE.search(q_price)
            if (
                bare is not None
                and q_price_num is not None
                and _parse_number(bare.group("number")) == _parse_number(q_price_num.group(1))
            ):
                updated = _attach_price(updated, q_price)

    if (
        not answer_has_number
        and "quantity" not in missing_set
        and (orig_ev.quantity is None or orig_ev.vague_quantity)
        and q_qty is not None
        and orig_ev.speech in {"sale", "purchase", "sale_return"}
        and orig_ev.item
    ):
        attached = _attach_bare_number(updated, q_qty, ("quantity",))
        if attached is not None:
            updated = attached

    return updated


def _recover_missing_scope_qty(
    text: str,
    missing_set: set[str],
    question: str | None,
) -> str:
    if (
        not question
        or "quantity" in missing_set
        or (missing_set and "amount_scope" not in missing_set)
    ):
        return text
    q_match = _SCOPE_QUESTION_PARTS_RE.match(question)
    if q_match is None:
        return text
    q_qty_raw = q_match.group("qty").strip()
    if _parse_number(q_qty_raw) is None:
        return text
    ev = analyze(text)
    if (
        (ev.quantity is None or ev.vague_quantity)
        and ev.speech in {"sale", "purchase", "sale_return"}
        and ev.item
    ):
        attached = _attach_bare_number(text, q_qty_raw, ("quantity",))
        if attached is not None:
            return attached
    return text


def _price_is_the_total(
    original: str,
    missing: tuple[str, ...],
) -> bool:
    """Only assume total for a bare price when the trade has quantity == 1.

    For multi-item sales/purchases (quantity > 1) or unknown quantity, a bare
    price with no total/each cue stays ambiguous so the engine asks scope
    instead of guessing total.
    """
    names = {field.strip().lower() for field in missing}
    if "amount_scope" in names:
        return False
    evidence = analyze(original)
    if evidence.speech in {"sale", "purchase", "sale_return", "customer_debt"}:
        if evidence.quantity is not None and (
            evidence.quantity == 1 or evidence.single_pack_quantity
        ):
            return True
        return False
    if evidence.money is None:
        return True
    return "amount" in names


def _strip_polite_prefix(text: str) -> str:
    stripped = _POLITE_PREFIX_RE.sub("", text.strip())
    return stripped or text.strip()


def _attach_bare_number(
    original: str,
    number_surface: str,
    missing: tuple[str, ...],
    *,
    is_final: bool = True,
) -> str | None:
    """Attach a bare numeric clarification answer only when unambiguous.

    Requires exactly one of ``amount`` or ``quantity`` to be missing so a bare
    number is never guessed when both are missing. When ``amount_scope`` is
    pending, a bare number never assumes total or per-unit; it keeps scope
    ambiguous so the engine re-asks.
    """
    parsed = _parse_number(number_surface)
    if parsed is None or parsed <= 0:
        return None
    names = {field.strip().lower() for field in missing if field.strip()}
    evidence = analyze(original)
    if "amount_scope" in names and "quantity" not in names and "amount" not in names:
        if not is_final:
            return original
        if evidence.speech in {"sale", "purchase", "sale_return", "customer_debt"}:
            if evidence.money is not None:
                if parsed == evidence.money:
                    return original
                return _replace_money_preserving_scope(original, number_surface)
            return _attach_price(original, number_surface)
        return None

    if "amount" in names and "quantity" in names:
        return None
    if "amount" in names:
        role = "amount"
    elif "quantity" in names:
        role = "quantity"
    elif not names:
        missing_amount = evidence.money is None and evidence.speech in {
            "sale",
            "purchase",
            "sale_return",
            "expense",
            "customer_debt",
        }
        missing_qty = (
            (
                evidence.quantity is None
                or evidence.vague_quantity
                or evidence.zero_quantity
                or evidence.negative_quantity
            )
            and evidence.speech in {"sale", "purchase", "sale_return", "inventory_adjustment"}
        )
        if not missing_amount and not missing_qty:
            if (
                is_final
                and evidence.speech in {"sale", "purchase", "sale_return", "customer_debt"}
                and evidence.amount_scope == "ambiguous"
                and evidence.money is not None
            ):
                if parsed == evidence.money:
                    return original
                return _replace_money_preserving_scope(original, number_surface)
            if not is_final and evidence.money is not None and parsed == evidence.money:
                return original
            return None
        if missing_amount == missing_qty:
            return None
        role = "amount" if missing_amount else "quantity"
    else:
        return None

    if role == "amount":
        if evidence.speech in {"sale", "purchase", "sale_return"} and _price_is_the_total(
            original, missing
        ):
            return _attach_price(original, f"{number_surface} total")
        return _attach_price(original, number_surface)

    if (
        evidence.quantity_surface
        and (
            evidence.zero_quantity
            or evidence.negative_quantity
            or (evidence.quantity is not None and evidence.quantity <= 0)
        )
    ):
        qty_surf = re.escape(evidence.quantity_surface)
        if evidence.item:
            before_item = re.compile(
                rf"(?<!\w){qty_surf}(?!\w)(?=\s+{re.escape(evidence.item)})",
                re.IGNORECASE,
            )
            if before_item.search(original) is not None:
                rewritten = before_item.sub(number_surface, original, count=1)
                return rewritten if rewritten.endswith(".") else f"{rewritten.rstrip('.!?')}."
        any_qty = re.compile(rf"(?<!\w){qty_surf}(?!\w)", re.IGNORECASE)
        if any_qty.search(original) is not None:
            rewritten = any_qty.sub(number_surface, original, count=1)
            return rewritten if rewritten.endswith(".") else f"{rewritten.rstrip('.!?')}."

    if not evidence.item:
        return None
    pattern = re.compile(
        rf"\b{_VAGUE_QUANTIFIER_PREFIX_RE}({re.escape(evidence.item)})\b",
        re.IGNORECASE,
    )
    if pattern.search(original) is None:
        return None
    rewritten = pattern.sub(f"{number_surface} \\1", original, count=1)
    return rewritten if rewritten.endswith(".") else f"{rewritten.rstrip('.!?')}."


def _replace_money_preserving_scope(original: str, number_surface: str) -> str:
    _, _, date_spans = find_concrete_dates(original)
    masked = mask_spans(original, date_spans)
    for match in NUMBER_RE.finditer(masked):
        after = masked[match.end() : match.end() + 32]
        before = masked[max(0, match.start() - 24) : match.start()]
        full_before = masked[: match.start()]
        if _is_money(before, after, full_before):
            replaced = original[: match.start()] + number_surface + original[match.end() :]
            return replaced if replaced.endswith(".") else f"{replaced.rstrip('.!?')}."
    bare_span = analyze(original).bare_money_span
    if bare_span is not None:
        replaced = original[: bare_span[0]] + number_surface + original[bare_span[1] :]
        return replaced if replaced.endswith(".") else f"{replaced.rstrip('.!?')}."
    return _attach_price(original, number_surface)


def _is_new_request(answer: str) -> bool:
    stripped = answer.strip()
    return (
        _NEW_REQUEST_RE.match(stripped) is not None
        or _INVENTORY_VALUE_QUERY_RE.match(stripped) is not None
        or _BUSINESS_SUMMARY_QUERY_RE.match(stripped) is not None
    )


def _is_unrelated_conversational(answer: str) -> bool:
    return _CONVERSATIONAL_CHITCHAT_RE.match(answer.strip()) is not None


def _scope_cue(cue: str) -> str:
    normalized = re.sub(r"\s+", " ", cue.strip().lower())
    if (
        normalized in _TOTAL_CUES
        or normalized.startswith("total")
        or normalized.startswith("the total")
        or normalized.startswith("for all")
        or normalized.startswith("for both")
        or normalized in {"in total", "all together", "altogether", "all of them"}
    ):
        return "total"
    if (
        normalized in _UNIT_CUES
        or normalized.startswith("for each")
        or normalized.startswith("each")
        or normalized.startswith("per ")
        or normalized.endswith("unit price")
        or normalized.endswith("unit cost")
    ):
        return "each"
    return normalized


def _ensure_cue(original: str, cue: str) -> str:
    base = original.strip().rstrip(".!?")
    if cue == "total":
        base = re.sub(
            r"\s*\b(?:each(?:\s+one)?|apiece|a\s+piece\b(?!\s+of\b)|unit\s+price|"
            r"per\s+(?!the\b|our\b|a\b|an\b|this\b|that\b|my\b|your\b|"
            r"dollar\b|dollars\b|usd\b|euro\b|euros\b|eur\b|pound\b|pounds\b|gbp\b|"
            r"kes\b|shilling\b|shillings\b|kenyan\b)[A-Za-z]+)\b",
            "",
            base,
            flags=re.IGNORECASE,
        ).strip()
        if TOTAL_RE.search(base):
            return f"{base}."
        return f"{base} total."
    base = re.sub(
        r"\s*\b(?:in\s+total|all\s+together|altogether|for\s+all(?:\s+of\s+them)?|"
        r"for\s+both(?:\s+of\s+them)?|total)\b",
        "",
        base,
        flags=re.IGNORECASE,
    ).strip()
    if UNIT_CUE_RE.search(base):
        return f"{base}."
    return f"{base} {cue}."


def _same_price(original: str, phrase: str) -> bool:
    original_money = analyze(original).money
    answer_money = analyze(phrase).money
    return original_money is not None and original_money == answer_money


def _attach_price(original: str, phrase: str) -> str:
    base = original.strip().rstrip(".!?")
    if re.search(r"\b(?:for|at)\b", base, re.IGNORECASE):
        return f"{base} {phrase}."
    return f"{base} for {phrase}."


_UNIT_ALT = "|".join(sorted(UNIT_WORDS, key=len, reverse=True))
_QTY_UNIT_RE = re.compile(
    rf"(?P<qty>{NUMBER_RE.pattern})\s+(?P<unit>{_UNIT_ALT})\b(?:\s+of\b)?",
    re.IGNORECASE,
)


_CUSTOMER_LEAD_RE = re.compile(
    r"^(?:(?:it(?:'s|\s+(?:is|was))|that(?:'s|\s+(?:is|was))|"
    r"(?:the\s+)?customer(?:\s+name)?\s*(?:is|was|:)|"
    r"(?:his|her|their)\s+name\s+(?:is|was)|"
    r"name\s*(?:is|was|:)|"
    r"to|for|from)\s+)+",
    re.IGNORECASE,
)
_CUSTOMER_PLACEHOLDER_RE = re.compile(
    r"\b(?:(?:the|a)\s+)?(?:customer|client|buyer|someone|somebody|lady|man|woman)\b",
    re.IGNORECASE,
)
_CUSTOMER_ANSWER_STOP = frozenset(
    {
        "customer",
        "client",
        "buyer",
        "someone",
        "somebody",
        "him",
        "her",
        "them",
        "he",
        "she",
        "they",
        "me",
        "us",
        "i",
        "we",
        "yes",
        "no",
        "nope",
        "unknown",
        "none",
        "nobody",
    }
)


def _attach_customer(original: str, answer: str) -> str | None:
    """Attach a clarified customer name into a pending credit sale or repayment."""
    stripped = _CUSTOMER_LEAD_RE.sub("", answer.strip())
    candidate = re.sub(r"\s+", " ", stripped).strip(" \t\r\n.,!?:;\"'")
    if not candidate or len(candidate) > 80:
        return None
    if candidate.lower() in _CUSTOMER_ANSWER_STOP or candidate.lower() in VAGUE_ITEMS:
        return None
    if NUMBER_RE.search(candidate) is not None:
        return None
    if _SCOPE_ANSWER_RE.match(candidate) is not None:
        return None
    # Single or two-word name (Latin or Ethiopic).
    tokens = candidate.split(" ")
    if len(tokens) > 3:
        return None
    if _CUSTOMER_PLACEHOLDER_RE.search(original) is not None:
        rewritten = _CUSTOMER_PLACEHOLDER_RE.sub(lambda _m: candidate, original, count=1)
        return rewritten if rewritten.endswith(".") else f"{rewritten.rstrip('.!?')}."
    orig_ev = analyze(original)
    base = original.rstrip().rstrip(".!?")
    if orig_ev.speech in {"debt_payment", "customer_debt"}:
        return f"{candidate} {base}."
    return f"{base} to {candidate}."


def _attach_item(original: str, answer: str) -> str | None:
    """Insert a clarified item name into an utterance whose item was missing."""
    candidate = re.sub(r"\s+", " ", answer).strip(" \t\r\n.,!?:;\"'")
    if not candidate or len(candidate) > 80:
        return None
    if is_unit_word(candidate) or candidate.lower() in VAGUE_ITEMS:
        return None
    if NUMBER_RE.search(candidate) is not None:
        return None
    ev = analyze(original)
    if ev.speech not in {"sale", "purchase", "sale_return", "inventory_adjustment"} or ev.item:
        return None
    qty_unit = _QTY_UNIT_RE.search(original)
    if qty_unit is not None:
        rewritten = (
            f"{original[:qty_unit.end()]} of {candidate}{original[qty_unit.end():]}"
            if not qty_unit.group(0).lower().endswith(" of")
            else f"{original[:qty_unit.end()]} {candidate}{original[qty_unit.end():]}"
        )
        return rewritten if rewritten.endswith(".") else f"{rewritten.rstrip('.!?')}."
    if ev.quantity_surface:
        pattern = re.compile(rf"\b({re.escape(ev.quantity_surface)})\b", re.IGNORECASE)
        if pattern.search(original) is not None:
            rewritten = pattern.sub(f"\\1 {candidate}", original, count=1)
            return rewritten if rewritten.endswith(".") else f"{rewritten.rstrip('.!?')}."
    return None


def _extract_unknown_item_from_question(question: str | None) -> str | None:
    if not question:
        return None
    stripped = question.strip()
    for pattern in _UNKNOWN_ITEM_QUESTION_RES:
        match = pattern.search(stripped)
        if match is not None:
            found = match.group("item").strip()
            if found:
                return found
    return None


def _clean_item_answer(value: str, *, allow_numbers: bool) -> str | None:
    candidate = re.sub(r"\s+", " ", value).strip(" \t\r\n.,!?:;\"'")
    if not candidate or len(candidate) > 80:
        return None
    if is_unit_word(candidate) or candidate.lower() in VAGUE_ITEMS:
        return None
    if not allow_numbers and NUMBER_RE.search(candidate) is not None:
        return None
    return candidate


def _is_truncated_in_text(item: str, text: str) -> bool:
    return (
        re.search(rf"(?<!\w){re.escape(item)}(?:\.{{2,}}|…)", text, re.IGNORECASE)
        is not None
    )


def _replace_item_in_text(original: str, old_item: str, new_item: str) -> str:
    ellipsis_re = re.compile(
        rf"(?<!\w){re.escape(old_item)}(?:\.{{2,}}|…)",
        re.IGNORECASE,
    )
    if ellipsis_re.search(original) is not None:
        return ellipsis_re.sub(lambda _m: new_item, original, count=1)
    exact_re = re.compile(rf"(?<!\w){re.escape(old_item)}(?!\w)", re.IGNORECASE)
    if exact_re.search(original) is not None:
        return exact_re.sub(lambda _m: new_item, original, count=1)
    return original


_DATE_ANSWER_PREFIX_RE = re.compile(
    r"^(?:(?:it(?:'s|\s+(?:is|was))|that(?:'s|\s+(?:is|was))|"
    r"(?:the\s+)?date\s+(?:is|was|should\s+be|:)|"
    r"on)\s+)+",
    re.IGNORECASE,
)


def _strip_all_dates(text: str) -> str:
    cleaned = strip_concrete_dates(text)
    cleaned = FUTURE_RELATIVE_DATE_RE.sub(" ", cleaned)
    cleaned = RELATIVE_DATE_RE.sub(" ", cleaned)
    cleaned = _YESTERDAY_DATE_RE.sub(" ", cleaned)
    cleaned = _OMITTED_DATE_RE.sub(" ", cleaned)
    cleaned = re.sub(
        r"\b(?:on|dated)\s+(?=(?:for|at|to|from)\b|[.!?]*$)",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" \t\r\n.,!?")
    return cleaned


def _strip_inline_fx(text: str) -> str:
    cleaned = text
    for pattern in (_FX_EQUATION_RE, _FX_PER_RE, _FX_RATE_KEYWORD_RE, _FX_PAREN_ETB_RE):
        cleaned = pattern.sub(" ", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip(" \t\r\n.,!?")


def _apply_fx_question_scope_context(original: str, question: str | None) -> str:
    if not question:
        return original
    q_match = _FX_QUESTION_AMOUNT_RE.search(question)
    if q_match is None:
        return original
    q_amt = _parse_number(q_match.group("amt"))
    if q_amt is None or q_amt <= 0:
        return original
    orig_ev = analyze(original)
    if (
        orig_ev.amount_scope == "ambiguous"
        and orig_ev.quantity is not None
        and orig_ev.quantity > 0
        and orig_ev.money is not None
        and orig_ev.money > 0
    ):
        if q_amt == orig_ev.money:
            return _ensure_cue(original, "total")
        if q_amt == orig_ev.money * orig_ev.quantity:
            return _ensure_cue(original, "each")
    return original


def _handle_exchange_rate_clarification_answer(
    original: str,
    answer: str,
    *,
    question: str | None = None,
) -> _ComposeResult | None:
    cleaned = _strip_polite_prefix(answer)
    cleaned = _FX_REPLY_CUE_PREFIX_RE.sub("", cleaned).strip()
    if not cleaned:
        return None

    base = _strip_inline_fx(_apply_fx_question_scope_context(original, question))
    if not base:
        return None

    eq_m = _FX_EQUATION_RE.fullmatch(cleaned.rstrip(".!? "))
    if eq_m is not None:
        raw_rate = (eq_m.group("rate1") or eq_m.group("rate2") or "").strip()
        raw_fcur = (
            eq_m.group("fcur1")
            or eq_m.group("fcur2")
            or eq_m.group("fcur3")
            or eq_m.group("fcur4")
        )
        if raw_fcur:
            return _ComposeResult(f"{base} (1 {raw_fcur.strip()} = {raw_rate} ETB).")
        return _ComposeResult(f"{base} (exchange rate {raw_rate}).")

    per_m = _FX_PER_RE.fullmatch(cleaned.rstrip(".!? "))
    if per_m is not None:
        raw_rate = per_m.group("rate").strip()
        raw_fcur = per_m.group("fcur").strip()
        return _ComposeResult(f"{base} ({raw_rate} ETB/{raw_fcur}).")

    kw_m = _FX_RATE_KEYWORD_RE.fullmatch(cleaned.rstrip(".!? "))
    if kw_m is not None:
        raw_rate = kw_m.group("rate").strip()
        raw_fcur = kw_m.group("fcur")
        if raw_fcur:
            return _ComposeResult(f"{base} ({raw_rate} ETB/{raw_fcur.strip()}).")
        return _ComposeResult(f"{base} (exchange rate {raw_rate}).")

    etb_m = _FX_REPLY_ETB_TOTAL_RE.match(cleaned)
    if etb_m is not None:
        raw_num = etb_m.group("num").strip()
        val = _parse_number(raw_num)
        if val is None or val <= 0:
            return _ComposeResult(f"{base} (exchange rate {raw_num}).")
        return _ComposeResult(f"{base} ({raw_num} ETB).")

    bare_m = _FX_REPLY_BARE_RATE_RE.match(cleaned)
    if bare_m is not None:
        raw_num = bare_m.group("num").strip()
        return _ComposeResult(f"{base} (exchange rate {raw_num}).")

    return None


_CONTAINER_ALT = "|".join(sorted(CONTAINER_UNITS, key=len, reverse=True))
_CONTAINER_RECORD_AS_RE = re.compile(
    rf"^(?:record|keep|save|log|use)(?:\s+it)?(?:\s+as)?\s+(?P<num>{NUMBER_EXPR})"
    rf"(?:\s+(?:{_CONTAINER_ALT}))?\s*[.!?]*$",
    re.IGNORECASE,
)
_CONTAINER_KEEP_UNIT_RE = re.compile(
    rf"^(?:just\s+)?(?P<num>{NUMBER_EXPR})\s+(?P<unit>{_CONTAINER_ALT})\s*[.!?]*$",
    re.IGNORECASE,
)
_CONTAINER_PER_AFTER_RE = re.compile(
    r"^(?:(?:there\s+(?:are|is)|it\s+has|they\s+have|contains?|about|around)\s+)?"
    rf"(?P<num>{NUMBER_EXPR})"
    r"(?:\s+(?:units?|pcs?|pieces?|items?|[A-Za-z\u1200-\u137F]+))?"
    r"\s+(?:"
    rf"(?:in\s+|per\s+)?each(?:\s+(?:{_CONTAINER_ALT}|one))?|"
    rf"per\s+(?:{_CONTAINER_ALT}|one|unit)|"
    rf"in\s+(?:a|an|one|1|the|every)\s+(?:{_CONTAINER_ALT})|"
    rf"a\s+(?:{_CONTAINER_ALT})|"
    r"apiece"
    r")\s*[.!?]*$",
    re.IGNORECASE,
)
_CONTAINER_PER_BEFORE_RE = re.compile(
    rf"^(?:each|every)(?:\s+(?:{_CONTAINER_ALT}|one))?"
    rf"\s+(?:has|contains?|holds?|is)\s+(?P<num>{NUMBER_EXPR})(?:\s+\S+){{0,2}}\s*[.!?]*$",
    re.IGNORECASE,
)
_CONTAINER_EXPLICIT_PER_RE = re.compile(
    r"^(?:(?:there\s+(?:are|is)|it\s+has|they\s+have|contains?|about|around)\s+)?"
    rf"(?P<num>{NUMBER_EXPR})"
    r"(?:\s+(?:units?|pcs?|pieces?|items?|[A-Za-z\u1200-\u137F]+))?"
    r"\s+(?:"
    rf"(?:in\s+|per\s+)?each\s+(?:{_CONTAINER_ALT})|"
    rf"per\s+(?:{_CONTAINER_ALT})|"
    rf"in\s+(?:a|an|one|1|the|every)\s+(?:{_CONTAINER_ALT})|"
    rf"a\s+(?:{_CONTAINER_ALT})"
    r")\s*[.!?]*$",
    re.IGNORECASE,
)
_CONTAINER_EXPLICIT_PER_BEFORE_RE = re.compile(
    rf"^(?:each|every)\s+(?:{_CONTAINER_ALT})"
    rf"\s+(?:has|contains?|holds?|is)\s+(?P<num>{NUMBER_EXPR})(?:\s+\S+){{0,2}}\s*[.!?]*$",
    re.IGNORECASE,
)
_CONTAINER_CANONICAL_KEYS = frozenset(canonical_item_key(unit) for unit in CONTAINER_UNITS)
_CONTAINER_DIRECT_TOTAL_RE = re.compile(
    r"^(?:(?:that(?:'s|\s+is)|it(?:'s|\s+is)|there\s+are)\s+)?"
    rf"(?P<num>{NUMBER_EXPR})"
    r"(?:\s+(?:units?|pcs?|pieces?|items?|in\s+total|total(?:\s+units?)?|"
    r"altogether|all\s+together))*"
    r"\s*[.!?]*$",
    re.IGNORECASE,
)
_CONTAINER_TOTAL_LEAD_RE = re.compile(
    rf"^(?:the\s+)?total(?:\s+(?:is|units?))?\s+(?P<num>{NUMBER_EXPR})(?:\s+units?)?\s*[.!?]*$",
    re.IGNORECASE,
)


def _replace_container_quantity(
    original: str,
    container_unit: str,
    item: str,
    new_qty: Decimal,
) -> str:
    qty_str = str(to_json_number(new_qty))
    pattern = re.compile(
        rf"(?<![A-Za-z0-9_\u1200-\u137F])(?:{NUMBER_EXPR}|an|a)\s+"
        rf"{re.escape(container_unit)}(?:\s+of)?(?=\s+{re.escape(item)})",
        re.IGNORECASE,
    )
    if pattern.search(original) is not None:
        rewritten = pattern.sub(qty_str, original, count=1)
        return rewritten if rewritten.endswith(".") else f"{rewritten.rstrip('.!?')}."
    fallback = re.compile(
        rf"(?<![A-Za-z0-9_\u1200-\u137F])(?:{NUMBER_EXPR}|an|a)\s+"
        rf"{re.escape(container_unit)}(?:\s+of\b)?",
        re.IGNORECASE,
    )
    if fallback.search(original) is not None:
        rewritten = fallback.sub(qty_str, original, count=1)
        return rewritten if rewritten.endswith(".") else f"{rewritten.rstrip('.!?')}."
    return original


def _handle_container_quantity_answer(
    original: str,
    answer: str,
    *,
    explicit_only: bool = False,
) -> _ComposeResult | None:
    orig_ev = analyze(original)
    if (
        orig_ev.container_unit is None
        or orig_ev.container_quantity is None
        or not orig_ev.item
    ):
        return None
    cleaned = _strip_polite_prefix(answer)
    if not cleaned or CURRENCY_RE.search(cleaned) is not None:
        return None

    final_qty: Decimal | None = None
    record_match = _CONTAINER_RECORD_AS_RE.match(cleaned) or _CONTAINER_KEEP_UNIT_RE.match(
        cleaned
    )
    if record_match is not None:
        val = _parse_number(record_match.group("num"))
        if val is not None and val > 0 and val <= MAX_QUANTITY:
            final_qty = val
    else:
        if explicit_only:
            per_match = _CONTAINER_EXPLICIT_PER_RE.match(
                cleaned
            ) or _CONTAINER_EXPLICIT_PER_BEFORE_RE.match(cleaned)
        else:
            per_match = _CONTAINER_PER_AFTER_RE.match(cleaned) or _CONTAINER_PER_BEFORE_RE.match(
                cleaned
            )
        if per_match is not None:
            per_val = _parse_number(per_match.group("num"))
            if per_val is not None and per_val > 0:
                multiplied = orig_ev.container_quantity * per_val
                if multiplied.is_finite() and 0 < multiplied <= MAX_QUANTITY:
                    final_qty = multiplied
        elif not explicit_only:
            direct_match = _CONTAINER_DIRECT_TOTAL_RE.match(
                cleaned
            ) or _CONTAINER_TOTAL_LEAD_RE.match(cleaned)
            if direct_match is not None:
                val = _parse_number(direct_match.group("num"))
                if val is not None and val > 0 and val <= MAX_QUANTITY:
                    final_qty = val
            else:
                item_num_re = re.compile(
                    rf"^(?P<num>{NUMBER_EXPR})\s+{re.escape(orig_ev.item)}s?"
                    r"(?:\s+(?:total|in\s+total))?\s*[.!?]*$",
                    re.IGNORECASE,
                )
                item_match = item_num_re.match(cleaned)
                if item_match is not None:
                    val = _parse_number(item_match.group("num"))
                    if val is not None and val > 0 and val <= MAX_QUANTITY:
                        final_qty = val

    if final_qty is None:
        return None

    rewritten = _replace_container_quantity(
        original,
        orig_ev.container_unit,
        orig_ev.item,
        final_qty,
    )
    if (
        orig_ev.container_quantity == 1
        and orig_ev.money is not None
        and orig_ev.amount_scope != "unit"
    ):
        rewritten = _ensure_cue(rewritten, "total")
    return _ComposeResult(rewritten)


def _is_explicit_container_clause(text: str) -> bool:
    cleaned = _strip_polite_prefix(text)
    if not cleaned or CURRENCY_RE.search(cleaned) is not None:
        return False
    return (
        _CONTAINER_RECORD_AS_RE.match(cleaned) is not None
        or _CONTAINER_KEEP_UNIT_RE.match(cleaned) is not None
        or _CONTAINER_EXPLICIT_PER_RE.match(cleaned) is not None
        or _CONTAINER_EXPLICIT_PER_BEFORE_RE.match(cleaned) is not None
    )


def _is_same_price_as_original(clause: str, orig_ev: Evidence) -> bool:
    if orig_ev.money is None or _is_explicit_container_clause(clause):
        return False
    num_match = NUMBER_RE.search(clause)
    if num_match is None:
        return False
    parsed = _parse_number(num_match.group(1))
    return parsed is not None and parsed == orig_ev.money


def _try_resolve_container_prefix(
    original: str,
    answer: str,
    missing_set: set[str],
) -> tuple[str, str] | None:
    """Resolve a container-quantity answer or leading clause before scope handling."""
    orig_ev = analyze(original)
    if (
        orig_ev.container_unit is None
        or orig_ev.container_quantity is None
        or not orig_ev.item
    ):
        return None

    allow_ambiguous_bare = "quantity" in missing_set or not missing_set

    whole = _handle_container_quantity_answer(
        original,
        answer,
        explicit_only=not allow_ambiguous_bare,
    )
    if whole is not None:
        return whole.text, ""

    for sep_pattern in (_ANSWER_PART_SPLIT_RE, re.compile(r",\s+")):
        split_match = sep_pattern.search(answer)
        if split_match is None:
            continue
        first = answer[: split_match.start()].strip()
        rest = answer[split_match.end() :].strip()
        if not first or not rest:
            continue
        if (
            "amount_scope" in missing_set
            and "quantity" not in missing_set
            and _is_same_price_as_original(first, orig_ev)
        ):
            continue
        resolved = _handle_container_quantity_answer(original, first)
        if resolved is not None:
            return resolved.text, rest

    return None


def _is_non_price_container_count(original: str, cleaned_answer: str) -> bool:
    """Return True when a leftover per-container count phrase must not be parsed as money."""
    if CURRENCY_RE.search(cleaned_answer) is not None:
        return False
    if (
        _CONTAINER_EXPLICIT_PER_RE.match(cleaned_answer) is None
        and _CONTAINER_EXPLICIT_PER_BEFORE_RE.match(cleaned_answer) is None
    ):
        return False
    orig_ev = analyze(original)
    if orig_ev.money is None:
        return False
    if orig_ev.item and canonical_item_key(orig_ev.item) in _CONTAINER_CANONICAL_KEYS:
        return False
    return True


def _normalize_bulk_reply(text: str) -> str:
    cleaned = text.strip().lower().replace("\u2019", "'")
    cleaned = re.sub(r"[.,!?;:\"`()\[\]{}።፣፤፥፦፧፨\-_/]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" '")
    return cleaned


def _infer_bulk_delete_scope(
    original: str,
    question: str | None,
) -> BulkDeleteScope:
    detected = detect_bulk_delete_scope(original)
    if detected is not None:
        return detected
    if question:
        lowered = question.lower()
        for scope, needle in _BULK_DELETE_QUESTION_SCOPES:
            if needle in lowered:
                return scope
    return "all"


def _classify_bulk_reply(text: str) -> Literal["confirm", "cancel"] | None:
    normalized = _normalize_bulk_reply(text)
    if not normalized:
        return None
    if normalized in _BULK_DELETE_CANCEL_REPLIES:
        return "cancel"
    if normalized.startswith("no ") and normalized[3:] in _BULK_DELETE_CANCEL_REPLIES:
        return "cancel"
    if normalized in _BULK_DELETE_CONFIRM_REPLIES:
        return "confirm"
    return None


def _handle_bulk_delete_confirmation_answer(
    original: str,
    answer: str,
    *,
    question: str | None = None,
) -> _ComposeResult:
    scope = _infer_bulk_delete_scope(original, question)
    decision = _classify_bulk_reply(answer)
    if decision is None:
        raw_parts = [
            part.strip()
            for part in _ANSWER_PART_SPLIT_RE.split(answer.strip())
            if part.strip()
        ]
        if len(raw_parts) > 1:
            decision = _classify_bulk_reply(raw_parts[-1])
    if decision == "cancel":
        return _ComposeResult(answer, bulk_delete_action="cancel", bulk_delete_scope=scope)
    if decision == "confirm":
        return _ComposeResult(answer, bulk_delete_action="confirm", bulk_delete_scope=scope)
    return _ComposeResult(answer, bulk_delete_action="reask", bulk_delete_scope=scope)


def _handle_period_clarification_answer(original: str, answer: str) -> _ComposeResult:
    cleaned = _strip_polite_prefix(answer)
    cleaned = cleaned.strip(" \t\r\n.,!?")
    cleaned = _PERIOD_ANSWER_PREFIX_RE.sub("", cleaned).strip(" \t\r\n.,!?")
    cleaned = _PERIOD_ANSWER_SUFFIX_RE.sub("", cleaned).strip(" \t\r\n.,!?")
    if not cleaned:
        return _ComposeResult(original)
    matched = _PERIOD_ANSWER_RE.fullmatch(cleaned) is not None
    if not matched:
        scan = scan_concrete_dates(cleaned)
        if scan.spans and not mask_spans(cleaned, scan.spans).strip(" \t\r\n.,!?"):
            matched = True
    if not matched:
        return _ComposeResult(original)
    normalized_period = re.sub(r"\s+", " ", cleaned).strip()
    if normalized_period.isascii():
        normalized_period = normalized_period.lower()
        if normalized_period == "all-time":
            normalized_period = "all time"
    base = original.strip().rstrip(".!?")
    return _ComposeResult(f"{base} {normalized_period}")


def _handle_date_clarification_answer(original: str, answer: str) -> _ComposeResult | None:
    cleaned = _strip_polite_prefix(answer)
    cleaned = _DATE_ANSWER_PREFIX_RE.sub("", cleaned).strip(" \t\r\n.,!?")
    if not cleaned:
        return None
    if _OMITTED_DATE_RE.fullmatch(cleaned) is not None:
        base = _strip_all_dates(original)
        return _ComposeResult(f"{base}." if base else original)
    if _YESTERDAY_DATE_RE.fullmatch(cleaned) is not None:
        base = _strip_all_dates(original)
        return _ComposeResult(f"{base} yesterday." if base else original)
    scan = scan_concrete_dates(cleaned)
    if scan.spans:
        remainder = mask_spans(cleaned, scan.spans).strip(" \t\r\n.,!?")
        if not remainder:
            base = _strip_all_dates(original)
            return _ComposeResult(f"{base} on {cleaned}." if base else original)
    if (
        FUTURE_RELATIVE_DATE_RE.fullmatch(cleaned) is not None
        or RELATIVE_DATE_RE.fullmatch(cleaned) is not None
    ):
        base = _strip_all_dates(original)
        return _ComposeResult(f"{base} {cleaned}." if base else original)
    return None


def _handle_item_clarification_answer(
    original: str,
    answer: str,
    *,
    question: str | None = None,
) -> _ComposeResult | None:
    raw = answer.strip()
    if not raw:
        return None

    ref = find_reference_phrase(original)
    if (
        ref is not None
        and _NEW_ITEM_PREFIX_RE.match(raw) is None
        and not (
            _extract_unknown_item_from_question(question) is not None
            and _CONFIRM_NEW_ITEM_RE.match(raw) is not None
        )
    ):
        cleaned_ref = _strip_polite_prefix(raw)
        if (
            _SCOPE_ANSWER_RE.match(cleaned_ref) is None
            and _BARE_NUMBER_RE.match(cleaned_ref) is None
            and analyze(cleaned_ref).money is None
        ):
            candidate_ref = _clean_item_answer(cleaned_ref, allow_numbers=True)
            if candidate_ref is not None:
                rewritten = rewrite_reference_in_text(
                    original,
                    ref,
                    candidate_ref,
                    is_query=is_query(original),
                )
                return _ComposeResult(rewritten)

    orig_ev = analyze(original)
    question_item = _extract_unknown_item_from_question(question)
    stock_query_item = extract_stock_query_item(original) if is_query(original) else None
    original_item = orig_ev.item or question_item or stock_query_item
    is_truncated = bool(original_item and _is_truncated_in_text(original_item, original))

    new_item_match = _NEW_ITEM_PREFIX_RE.match(raw)
    if new_item_match is not None:
        new_item = _clean_item_answer(new_item_match.group("item"), allow_numbers=True)
        if not new_item:
            return None
        if original_item:
            rewritten = _replace_item_in_text(original, original_item, new_item)
            return _ComposeResult(rewritten, confirmed_new_item=new_item)
        attached = _attach_item(original, new_item)
        if attached is not None:
            return _ComposeResult(attached, confirmed_new_item=new_item)
        return None

    if not original_item or (
        orig_ev.speech not in {"sale", "purchase", "sale_return", "inventory_adjustment"}
        and question_item is None
        and stock_query_item is None
    ):
        return None

    if (
        stock_query_item is None
        and not is_truncated
        and _CONFIRM_NEW_ITEM_RE.match(raw) is not None
    ):
        return _ComposeResult(original, confirmed_new_item=original_item)

    cleaned = _strip_polite_prefix(raw)
    if (
        _SCOPE_ANSWER_RE.match(cleaned) is not None
        or _BARE_NUMBER_RE.match(cleaned) is not None
        or analyze(cleaned).money is not None
    ):
        return None

    candidate = _clean_item_answer(cleaned, allow_numbers=False)
    if candidate is None:
        if not is_truncated and stock_query_item is None:
            exact_with_num = _clean_item_answer(cleaned, allow_numbers=True)
            if (
                exact_with_num is not None
                and canonical_item_key(exact_with_num) == canonical_item_key(original_item)
            ):
                rewritten = _replace_item_in_text(original, original_item, exact_with_num)
                return _ComposeResult(rewritten, confirmed_new_item=exact_with_num)
        return None

    rewritten = _replace_item_in_text(original, original_item, candidate)
    if (
        stock_query_item is None
        and not is_truncated
        and canonical_item_key(candidate) == canonical_item_key(original_item)
    ):
        return _ComposeResult(rewritten, confirmed_new_item=candidate)
    return _ComposeResult(rewritten)
