"""English patterns for the cases the service must get right without guessing."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

from app.interpreter.normalization import (
    MAX_AMOUNT,
    MAX_QUANTITY,
    currency_display,
    find_concrete_dates,
    mask_spans,
    normalize_currency,
)
from app.interpreter.raw import Draft
from app.interpreter.units import strip_unit_from_item

WORD_NUMBERS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_NUMBER_WORDS = "|".join(WORD_NUMBERS)
NUMBER_RE = re.compile(
    rf"\b(\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?|\d+(?:\.\d+)?|{_NUMBER_WORDS})\b",
    re.IGNORECASE,
)
CURRENCY_RE = re.compile(
    r"\b(ethiopian\s+birr|birr|etb|br|us\s+dollars?|dollars?|usd|euros?|eur|pounds?|gbp)\b",
    re.IGNORECASE,
)
# "per" is a unit price only in "<price> per <item>". "as per the receipt" is not.
UNIT_CUE_RE = re.compile(
    r"\b(?:each(?:\s+one)?|apiece|a\s+piece\b(?!\s+of\b)|"
    r"unit\s+price|per\s+unit|"
    r"(?<!as\s)per\s+(?!the\b|our\b|a\b|an\b|this\b|that\b|my\b|your\b)\w+)\b",
    re.IGNORECASE,
)
TOTAL_RE = re.compile(
    r"\b(in\s+total|all\s+together|altogether|for\s+all(?:\s+of\s+them)?|"
    r"for\s+both(?:\s+of\s+them)?|total)\b",
    re.IGNORECASE,
)
_RELATIVE_COUNT = (
    r"(?:a\s+few|couple\s+of|several|an|a|one|two|three|four|five|six|seven|eight|"
    r"nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|"
    r"nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|\d+)"
)
_WEEKDAY = r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
# The backend fills a blank date with Africa/Addis_Ababa today. These phrases
# refer to today and must not force a clarification or leak into item names.
_OMITTED_DATE_RE = re.compile(
    r"\b(?:earlier\s+today|this\s+afternoon|this\s+evening|today|tonight)\b",
    re.IGNORECASE,
)
# Dates this service cannot resolve without an explicit calendar date. They stay
# a clarification, including when they appear beside today or tonight.
RELATIVE_DATE_RE = re.compile(
    rf"\b(?:yesterday|tomorrow|this morning|last night|the other day|"
    rf"earlier(?!\s+today\b)|"
    rf"(?:this|last|next)\s+(?:{_WEEKDAY}|week|month|year)|"
    rf"{_RELATIVE_COUNT}\s+(?:day|week|month|year)s?\s+ago)\b",
    re.IGNORECASE,
)
_SURFACE_DATE_RE = re.compile(
    rf"(?:{_OMITTED_DATE_RE.pattern})|(?:{RELATIVE_DATE_RE.pattern})",
    re.IGNORECASE,
)
_LOSS_VERB_RE = re.compile(
    r"\b(?:lost|damaged|stolen|stole|spoiled|spoil|spoilage|removed|remove|"
    r"broke|broken|break)\b",
    re.IGNORECASE,
)
_GAIN_VERB_RE = re.compile(r"\bfound\b", re.IGNORECASE)
_INVENTORY_VERBS = (
    "lost|found|damaged|stolen|stole|spoiled|spoil|spoilage|removed|remove|"
    "broke|broken|break"
)
_HAD_ITEM_LOSS_RE = re.compile(
    r"\b(?:had|have)\s+(?P<body>.+?)\s+"
    r"(?:stolen|damaged|spoiled|lost|broken|removed)\b",
    re.IGNORECASE,
)
_PASSIVE_INVENTORY_RE = re.compile(
    r"^(?P<body>.+?)\s+(?:were|was|got|are|is|have\s+been|has\s+been)\s+"
    rf"(?:{_INVENTORY_VERBS})\b",
    re.IGNORECASE,
)
_INTRANSITIVE_INVENTORY_RE = re.compile(
    r"^(?P<body>.+?)\s+(?:broke|spoiled)\b",
    re.IGNORECASE,
)
_SCOPE_QUESTION_RE = re.compile(
    r"the total for all\b.+\bor\b.+\bper\b",
    re.IGNORECASE | re.DOTALL,
)
_TRAILING_SCOPE_ANSWER_RE = re.compile(
    r"(?:^|[.!?]\s+)(?:(?:okay|ok|yes|yeah|sure|alright)[,!:\s]+)*"
    r"(?:(?:it(?:'s|\s+is)|that(?:'s|\s+is))\s+)?"
    r"(?P<answer>each(?:\s+one)?|apiece|a\s+piece|(?:the\s+|a\s+)?unit\s+price|"
    r"per\s+[a-z]+|(?:the\s+)?total(?:\s+amount|\s+price)?|in\s+total|all\s+together|"
    r"altogether|for\s+all(?:\s+of\s+them)?|for\s+both(?:\s+of\s+them)?)\s*[.!?]*$",
    re.IGNORECASE,
)
VAGUE_ITEMS = {"something", "anything", "stuff", "things", "thing", "whatever"}
STOP_NAMES = {
    "the",
    "a",
    "an",
    "my",
    "our",
    "him",
    "her",
    "them",
    "me",
    "you",
    "us",
    "some",
    "someone",
    "somebody",
    "who",
    "what",
    "that",
    "he",
    "she",
    "they",
    "store",
    "shop",
}
_SUBJECT_STOP_NAMES = STOP_NAMES | {
    "i",
    "we",
    "customer",
    "client",
    "lady",
    "man",
    "woman",
    "buyer",
    "person",
    "guy",
}
_CASH_TRANSFER_FOR_RE = re.compile(
    r"\b(?:(?:paid|gave)\s+(?:me|us)|"
    r"(?:customer|client|lady|man|woman|someone|somebody|buyer)\s+paid|"
    r"got|received)\s+"
    r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?:\s+(?:ethiopian\s+birr|birr|etb|br|us\s+dollars?|dollars?|usd|euros?|eur|pounds?|gbp))?"
    r"\s+for\s+(?P<body>.+)$",
    re.IGNORECASE,
)
_LEAD_RE = re.compile(
    rf"^(?P<lead>a few|a lot of|lots of|some|many|several|an|a|{_NUMBER_WORDS}|"
    r"\d[\d,]*(?:\.\d+)?)\s+(?P<rest>.+)$",
    re.IGNORECASE,
)
_ITEM_SPLIT_RE = re.compile(
    r"\s+\b(?:"
    r"for|at|to|from|on|"
    r"and\s+(?:paid|gave|got|spent|cost|he|she|they)\b|"
    r"with\s+(?:a\s+)?(?:unit\s+)?price\b|with\s+(?:a\s+)?cost\b|"
    r"priced\s+at|costing|"
    r"was|were|is|are|cost|costs|"
    r"each|apiece|a\s+piece|unit\s+price|per|total|in\s+total|all\s+together|altogether|"
    r"yesterday|today|tomorrow|tonight|earlier|"
    rf"(?:this|last|next)\s+(?:{_WEEKDAY}|week|month|year|morning|afternoon|evening|night)|"
    r"the\s+other\s+day|"
    r"(?:that\s+)?(?:i|we)\s+(?:sold|bought|purchased)"
    r")\b",
    re.IGNORECASE,
)
_ITEM_FILLER_LEAD_RE = re.compile(
    r"^(?:of|the|my|our|those|these|that|this)\s+",
    re.IGNORECASE,
)
_PURCHASE_COST_OF_RE = re.compile(
    r"\bpurchase\s+cost\s+(?:of|for)\s+(?P<body>.*)$",
    re.IGNORECASE,
)
_BUSINESS_TOPIC_RE = re.compile(
    r"\b(?:sold|sell|selling|sale|sales|bought|buy|buying|purchased|purchase|purchases|"
    r"spent|spend|spending|expense|expenses|paid|pay|cost|costs|price|birr|br|etb|usd|dollars?|"
    r"owe|owes|owed|debt|debts|credit|inventory|stock|profit|profits|revenue|margin|"
    r"lost|damaged|stolen|stole|spoiled|spoil|spoilage|removed|remove|broke|broken|found)\b",
    re.IGNORECASE,
)
_TRANSACTION_STATEMENT_RE = re.compile(
    r"\b(?:sold|sell|selling|bought|buy|buying|purchased|purchase|stock(?:ed|ing)?\s+in|"
    r"spent|spend|spending|expense|paid|cost|costs|"
    r"owe|owes|owed|lost|damaged|stolen|stole|spoiled|removed|broke|broken|found)\b",
    re.IGNORECASE,
)
_CHITCHAT_RE = re.compile(
    r"^(?:"
    r"(?:hi|hello|hey|yo|sup|greetings|good\s+(?:morning|afternoon|evening|night))"
    r"(?:\s+(?:there|meri|assistant|friend|everyone|all))?"
    r"(?:[\s,!.-]+(?:how\s+are\s+(?:you|u)(?:\s+doing)?|how(?:'s|s|\s+is)\s+it\s+going|"
    r"what(?:'s|s|\s+is)\s+up|who\s+are\s+(?:you|u)|what\s+can\s+you\s+do|"
    r"are\s+you\s+there|nice\s+to\s+meet\s+you))?|"
    r"how\s+are\s+(?:you|u)(?:\s+doing)?|"
    r"how(?:'s|s|\s+is)\s+it\s+going|"
    r"what(?:'s|s|\s+is)\s+up(?:\s+with\s+(?:you|u))?|"
    r"who\s+are\s+(?:you|u)|"
    r"what\s+(?:can\s+you\s+do|do\s+you\s+do|are\s+you)|"
    r"are\s+you\s+there|"
    r"thanks(?:\s+a\s+lot)?|thank\s+you(?:\s+so\s+much)?|"
    r"bye|goodbye|see\s+you|take\s+care|"
    r"ok|okay|alright|cool|great|nice|awesome|help"
    r")\s*[.!?]*$",
    re.IGNORECASE,
)
_PROFIT_RE = re.compile(
    r"\b(?:profits?|net\s+income|gross\s+margin|profit\s+margin)\b",
    re.IGNORECASE,
)
_COMPOUND_CLAUSE_SPLIT_RE = re.compile(
    r"(?<=[.!?])\s+|\r?\n+|,\s+(?=(?:how\s+(?:much|many)|what(?:'s|s|\s+is)?|who\s+owes|did\s+i|do\s+i)\b)",
    re.IGNORECASE,
)
_INTERROGATIVE_RE = re.compile(
    r"^(how many|how much|how|what|who|when|which|where|why|did i|do i|have i|"
    r"am i|is there|are there|what's|whats)\b",
    re.IGNORECASE,
)
_INVENTORY_VALUE_QUERY_RE = re.compile(
    r"^(?:(?:show|check|get|give|tell(?:\s+me)?|list|view|see)\s+)?"
    r"(?:(?:the|my|our|current|total)\s+)*"
    r"(?:inventory|stock)\s+(?:value|cost|worth|valuation)"
    r"(?:\s+(?:now|today|currently|right\s+now))?\s*[.!?]*$",
    re.IGNORECASE,
)
_ASSERTION_RE = re.compile(
    r"^(?:(?:i|we)\s+(?:sold|bought|spent|lost|found|owe|paid|purchased|stocked\s+in)|"
    r"stock(?:ed|ing)?\s+in)\b",
    re.IGNORECASE,
)


@dataclass
class Evidence:
    original: str
    speech: str = "unknown"
    item: str | None = None
    description: str | None = None
    customer: str | None = None
    supplier: str | None = None
    reason: str | None = None
    direction: str | None = None
    quantity: Decimal | None = None
    quantity_surface: str | None = None
    money: Decimal | None = None
    money_surface: str | None = None
    currency: str | None = None
    currency_surface: str | None = None
    currency_unrecognized: bool = False
    amount_scope: str = "absent"
    date: str | None = None
    date_invalid: bool = False
    relative_date: bool = False
    vague_quantity: bool = False
    vague_amount: bool = False
    vague_item: bool = False
    numbers: list[Decimal] = field(default_factory=list)
    money_values: list[Decimal] = field(default_factory=list)
    money_surfaces: list[str] = field(default_factory=list)
    quantity_values: list[Decimal] = field(default_factory=list)
    conflicting_amounts: bool = False
    partial_item: str | None = None


def is_chitchat(text: str) -> bool:
    stripped = text.strip()
    if not stripped or _BUSINESS_TOPIC_RE.search(stripped) is not None:
        return False
    return _CHITCHAT_RE.match(stripped) is not None


def is_compound_request(text: str) -> bool:
    stripped = text.strip()
    if not stripped or _SCOPE_QUESTION_RE.search(stripped) is not None:
        return False
    clauses = [part.strip() for part in _COMPOUND_CLAUSE_SPLIT_RE.split(stripped) if part.strip()]
    if len(clauses) < 2:
        return False
    has_question = False
    has_statement = False
    for clause in clauses:
        if (
            clause.endswith("?")
            or _INTERROGATIVE_RE.match(clause) is not None
            or _INVENTORY_VALUE_QUERY_RE.match(clause) is not None
        ):
            has_question = True
        elif not is_chitchat(clause) and _TRANSACTION_STATEMENT_RE.search(clause) is not None:
            has_statement = True
    return has_question and has_statement


def is_profit_query(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    return _PROFIT_RE.search(stripped) is not None


def is_query(text: str) -> bool:
    stripped = text.strip()
    if _ASSERTION_RE.match(stripped):
        return False
    if is_chitchat(stripped) or is_compound_request(stripped) or is_profit_query(stripped):
        return False
    if stripped.endswith("?"):
        return True
    if _INTERROGATIVE_RE.match(stripped) is not None:
        return True
    return _INVENTORY_VALUE_QUERY_RE.match(stripped) is not None


def analyze(text: str) -> Evidence:
    original = text.strip()
    evidence = Evidence(original=original)
    if not original:
        return evidence
    if is_chitchat(original):
        evidence.speech = "chitchat"
        return evidence
    if is_compound_request(original):
        evidence.speech = "compound_request"
        return evidence
    if is_profit_query(original):
        evidence.speech = "unsupported_profit"
        return evidence
    if is_query(original):
        evidence.speech = "query"
        return evidence

    working = original.rstrip(".!?")
    concrete, invalid, spans = find_concrete_dates(working)
    unresolved_spans = [match.span() for match in RELATIVE_DATE_RE.finditer(working)]
    omitted_spans = [match.span() for match in _OMITTED_DATE_RE.finditer(working)]
    evidence.date_invalid = invalid
    # A concrete calendar date wins over today, tonight, and any other
    # relative phrase. today and tonight alone are omitted. Any other
    # relative date, with no concrete date, must not be dropped or treated
    # as today.
    if concrete is not None:
        evidence.date = concrete
        evidence.relative_date = False
    elif unresolved_spans:
        evidence.relative_date = True
        evidence.date = None
    else:
        evidence.date = None
    masked = mask_spans(working, spans + unresolved_spans + omitted_spans)

    _extract_currency(masked, evidence)
    _extract_numbers(masked, evidence)
    _extract_vague(masked, evidence)
    _extract_speech(working, evidence)
    _extract_scope(working, evidence)

    if evidence.speech == "customer_debt":
        _extract_debt(working, evidence)
    elif evidence.speech == "inventory_adjustment":
        _extract_inventory(working, evidence)
    elif evidence.speech == "expense":
        _extract_expense(working, evidence)
    elif evidence.speech in {"sale", "purchase"}:
        _extract_trade(working, evidence)
    elif evidence.speech == "unknown":
        _extract_partial_item(masked, evidence)
    return evidence


def draft_from_evidence(evidence: Evidence) -> Draft:
    if evidence.speech == "query":
        return Draft(kind="query", confident=True, query=evidence.original)
    if evidence.speech == "unknown":
        return Draft(kind="clarification", confident=False)

    amount: Decimal | None = None
    unit_price: Decimal | None = None
    if evidence.money is not None and not evidence.vague_amount:
        if evidence.amount_scope == "unit":
            unit_price = evidence.money
        elif evidence.amount_scope != "ambiguous":
            amount = evidence.money

    quantity = None if evidence.vague_quantity else evidence.quantity
    item = None if evidence.vague_item else evidence.item
    date = evidence.date if evidence.date and not evidence.relative_date else None
    return Draft(
        kind="create_event",
        confident=True,
        event_type=evidence.speech,
        item=item,
        quantity=quantity,
        amount=amount,
        unit_price=unit_price,
        amount_scope=evidence.amount_scope,
        currency=evidence.currency if evidence.money is not None else None,
        customer=evidence.customer,
        supplier=evidence.supplier,
        description=evidence.description,
        reason=evidence.reason,
        direction=evidence.direction,
        date=date,
        vague_quantity=evidence.vague_quantity,
        vague_amount=evidence.vague_amount,
        vague_item=evidence.vague_item,
    )


def _extract_currency(text: str, evidence: Evidence) -> None:
    match = CURRENCY_RE.search(text)
    if match is None:
        return
    surface = re.sub(r"\s+", " ", match.group(1)).strip()
    code = normalize_currency(surface)
    if code is None:
        evidence.currency_unrecognized = True
        evidence.currency_surface = surface
        return
    evidence.currency = code
    evidence.currency_surface = currency_display(surface, code)


def _extract_numbers(text: str, evidence: Evidence) -> None:
    quantity: tuple[Decimal, str] | None = None
    money: tuple[Decimal, str, str] | None = None
    last_money_end: int | None = None
    seen_money = False
    for match in NUMBER_RE.finditer(text):
        value = _parse_number(match.group(1))
        if value is None or not value.is_finite() or abs(value) > MAX_AMOUNT:
            continue
        before = text[max(0, match.start() - 24) : match.start()]
        if match.group(1).lower() == "one" and re.search(r"\beach\s*$", before, re.IGNORECASE):
            continue
        evidence.numbers.append(value)
        after = text[match.end() : match.end() + 32]
        full_before = text[: match.start()]
        chained_money = False
        if last_money_end is not None:
            gap = text[last_money_end : match.start()]
            chained_money = (
                re.fullmatch(
                    rf"\s*(?:{CURRENCY_RE.pattern}\s+)?(?:and|or)\s+",
                    gap,
                    re.IGNORECASE,
                )
                is not None
            )
        if chained_money or _is_money(before, after, full_before, has_prior_money=seen_money):
            evidence.money_values.append(value)
            evidence.money_surfaces.append(match.group(1))
            seen_money = True
            last_money_end = match.end()
            if money is None:
                money = (value, match.group(1), after)
            continue
        if re.match(r"\s+[A-Za-z]", after) and abs(value) <= MAX_QUANTITY:
            evidence.quantity_values.append(value)
            if quantity is None:
                quantity = (value, match.group(1))
    if quantity is not None:
        evidence.quantity = quantity[0]
        evidence.quantity_surface = quantity[1]
    if money is not None:
        evidence.money = money[0]
        evidence.money_surface = money[1]
        _note_unknown_currency(money[2], evidence)
    if len(set(evidence.money_values)) > 1:
        evidence.conflicting_amounts = True


def _is_money(
    before: str,
    after: str,
    full_before: str = "",
    *,
    has_prior_money: bool = False,
) -> bool:
    if re.match(rf"\s+{CURRENCY_RE.pattern}", after, re.IGNORECASE):
        return True
    if CURRENCY_RE.match(after.strip()):
        return True
    if (
        re.match(
            r"\s+(?:each(?:\s+one)?|apiece|a\s+piece\b(?!\s+of\b)|unit\s+price|"
            r"total(?:\s+(?:amount|price|cost))?|in\s+total|all\s+together|altogether|"
            r"for\s+all(?:\s+of\s+them)?|for\s+both(?:\s+of\s+them)?|"
            r"per\s+(?!the\b|our\b|a\b|an\b|this\b|that\b|my\b|your\b)[A-Za-z]+)\b",
            after,
            re.IGNORECASE,
        )
        is not None
    ):
        return True
    if re.search(
        r"\b(?:with\s+(?:a\s+)?(?:unit\s+)?price(?:\s+of)?|"
        r"at\s+(?:a\s+)?(?:unit\s+)?price(?:\s+of)?|"
        r"price\s+(?:of|is|was)|unit\s+price(?:\s+of|\s+is|\s+was)?)\s*$",
        before,
        re.IGNORECASE,
    ):
        return True
    if re.search(r"\b(for|at)\s*$", before, re.IGNORECASE):
        if (
            (has_prior_money or re.search(r"\bcost\s+for\s*$", before, re.IGNORECASE))
            and re.match(r"\s+[A-Za-z]", after)
            and not re.match(
                r"\s+(?:each(?:\s+one)?|apiece|a\s+piece\b|unit\s+price|per\b|"
                r"total|in\s+total|all\s+together|altogether|for\s+all|for\s+both|"
                r"yesterday|today|tomorrow|tonight|earlier|this|last|next|"
                r"on|in|from|to|and|or|as|with)\b",
                after,
                re.IGNORECASE,
            )
        ):
            return False
        return True
    if re.search(
        r"\b(?:paid|pay|spent|spend|spending|got|received|costing|priced\s+at|"
        r"gave\s+(?:me|us)|paid\s+(?:me|us)|owe|owes|owed)\s*$",
        before,
        re.IGNORECASE,
    ):
        if (
            not re.match(r"\s+[A-Za-z]", after)
            or re.match(
                r"\s+(?:for|on|and|or|to|in|total|in\s+total|all\s+together|altogether|"
                r"for\s+all|for\s+both|each|apiece|per|unit\s+price|"
                r"today|tonight|yesterday|tomorrow|earlier|this|last|next)\b",
                after,
                re.IGNORECASE,
            )
            is not None
        ):
            return True
    if (
        not has_prior_money
        and re.search(
            r"\b(?:(?<!as\s)per\s+(?!the\b|our\b|a\b|an\b|this\b|that\b|my\b|your\b)[A-Za-z]+|"
            r"each(?:\s+one)?|apiece|in\s+total|all\s+together|altogether|total|"
            r"for\s+all\s+of\s+them|for\s+both\s+of\s+them)"
            r"(?:\s+(?:is|was|of))?\s*$",
            before,
            re.IGNORECASE,
        )
        and (
            not re.match(r"\s+[A-Za-z]", after)
            or re.match(rf"\s+{CURRENCY_RE.pattern}", after, re.IGNORECASE) is not None
        )
    ):
        return True
    if (
        re.search(r"\b(?:was|were|is)\s*$", before, re.IGNORECASE)
        and re.search(r"\b(?:cost|price|total|amount)\b", full_before or before, re.IGNORECASE)
        and not re.search(r"\b(?:quantity|qty)\s+(?:was|were|is)\s*$", before, re.IGNORECASE)
        and (
            not re.match(r"\s+[A-Za-z]", after)
            or re.match(
                r"\s+(?:each|apiece|total|in\s+total|all\s+together|altogether|"
                r"for\s+all|for\s+both|per|unit\s+price)\b",
                after,
                re.IGNORECASE,
            )
            is not None
        )
    ):
        return True
    return False


def _note_unknown_currency(after: str, evidence: Evidence) -> None:
    if evidence.currency is not None or evidence.currency_unrecognized:
        return
    match = re.match(r"\s+([A-Za-z]+)", after)
    if match is None:
        return
    word = match.group(1)
    if word.lower() in {
        "total",
        "each",
        "apiece",
        "piece",
        "one",
        "per",
        "in",
        "on",
        "for",
        "to",
        "from",
        "and",
        "or",
        "the",
        "all",
        "both",
        "together",
        "altogether",
        "credit",
        "today",
        "tonight",
        "yesterday",
        "tomorrow",
    }:
        return
    if normalize_currency(word) is None:
        evidence.currency_unrecognized = True
        evidence.currency_surface = word


def _parse_number(surface: str) -> Decimal | None:
    token = surface.strip().lower().replace(",", "")
    if token in WORD_NUMBERS:
        return Decimal(WORD_NUMBERS[token])
    try:
        value = Decimal(token)
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    return value


def _extract_vague(text: str, evidence: Evidence) -> None:
    # "some money" is a vague price, not a vague count.
    if re.search(r"\b(a few|a lot of|lots of|many|several|a lot|lots)\b", text, re.IGNORECASE):
        evidence.vague_quantity = True
    elif re.search(r"\bsome\b", text, re.IGNORECASE) and not re.search(
        r"\bsome\s+(money|cash)\b", text, re.IGNORECASE
    ):
        evidence.vague_quantity = True
    has_money = evidence.money is not None
    if not has_money and re.search(
        r"\b(some money|some cash|money|cash|something|anything)\b",
        text,
        re.IGNORECASE,
    ):
        evidence.vague_amount = True


def inventory_polarity(text: str) -> str | None:
    """Return loss, gain, ambiguous, or None from the source text alone."""
    loss = _LOSS_VERB_RE.search(text) is not None
    gain = _GAIN_VERB_RE.search(text) is not None
    if loss and gain:
        return "ambiguous"
    if loss:
        return "loss"
    if gain:
        return "gain"
    return None


def inventory_reason(text: str) -> str | None:
    """Reason word for a clear inventory verb. None when the direction is mixed."""
    if inventory_polarity(text) == "ambiguous":
        return None
    if re.search(r"\bdamaged\b", text, re.IGNORECASE):
        return "damaged"
    if re.search(r"\b(?:stolen|stole)\b", text, re.IGNORECASE):
        return "stolen"
    if re.search(r"\b(?:spoiled|spoil|spoilage)\b", text, re.IGNORECASE):
        return "spoiled"
    if re.search(r"\b(?:removed|remove)\b", text, re.IGNORECASE):
        return "removed"
    if re.search(r"\b(?:broke|broken|break)\b", text, re.IGNORECASE):
        return "broken"
    if re.search(r"\blost\b", text, re.IGNORECASE):
        return "lost"
    if re.search(r"\bfound\b", text, re.IGNORECASE):
        return "found"
    return None


def _extract_speech(text: str, evidence: Evidence) -> None:
    if re.search(r"\b(owe|owes|owed)\b", text, re.IGNORECASE):
        evidence.speech = "customer_debt"
    elif inventory_polarity(text) is not None:
        evidence.speech = "inventory_adjustment"
    elif re.search(r"\bon\s+credit\b", text, re.IGNORECASE):
        evidence.speech = "customer_debt"
    elif re.search(
        r"\b(?:bought|buy|buying|purchased|purchase)\b.+\bfrom\s+(?:me|us)\b|"
        r"\b(?:customer|client|buyer|lady|man|woman)\s+(?:bought|purchased)\b",
        text,
        re.IGNORECASE,
    ):
        evidence.speech = "sale"
    elif re.search(
        r"\b(?:paid|gave)\s+(?:me|us)\b|"
        r"\b(?:customer|client|lady|man|woman|someone|somebody|buyer)\s+paid\b",
        text,
        re.IGNORECASE,
    ):
        evidence.speech = "sale"
    elif re.search(r"\b(?:customer|buyer)\s+took\b", text, re.IGNORECASE) or (
        re.search(r"\btook\b", text, re.IGNORECASE)
        and (
            evidence.money is not None
            or evidence.quantity is not None
            or re.search(r"\bpaid\b", text, re.IGNORECASE) is not None
        )
    ):
        evidence.speech = "sale"
    elif (
        re.search(r"\b(?:got|received)\b", text, re.IGNORECASE)
        and evidence.money is not None
        and re.search(r"\bfor\b", text, re.IGNORECASE)
    ):
        evidence.speech = "sale"
    elif re.search(r"\b(spent|spend|spending|expense)\b", text, re.IGNORECASE):
        evidence.speech = "expense"
    elif re.search(
        r"\b(bought|buy|buying|purchased|purchase|stock(?:ed|ing)?\s+in)\b",
        text,
        re.IGNORECASE,
    ):
        evidence.speech = "purchase"
    elif re.search(r"\b(sold|sell|selling|sale)\b", text, re.IGNORECASE):
        evidence.speech = "sale"
    elif re.search(r"\b(paid|pay)\b", text, re.IGNORECASE):
        evidence.speech = "expense"
    else:
        evidence.speech = "unknown"


def _scope_text(text: str) -> str:
    """Use a trailing Each/Total answer when the text replays the scope question.

    The question itself contains both "total" and "per", so those words must not
    compete with the user's answer. Ordinary sentences are left unchanged.
    """
    if _SCOPE_QUESTION_RE.search(text) is None:
        return text
    match = _TRAILING_SCOPE_ANSWER_RE.search(text.strip())
    if match is None:
        return text
    return match.group("answer")


def _extract_scope(text: str, evidence: Evidence) -> None:
    scoped = _scope_text(text)
    has_each = UNIT_CUE_RE.search(scoped) is not None
    has_total = TOTAL_RE.search(scoped) is not None
    debt_with_qty = (
        evidence.speech == "customer_debt"
        and evidence.quantity is not None
        and evidence.money is not None
    )
    trade = evidence.speech in {"sale", "purchase", "unknown"} or debt_with_qty
    if evidence.speech in {"expense", "inventory_adjustment", "query"} or not trade:
        evidence.amount_scope = "absent"
        return
    if has_each and has_total:
        evidence.amount_scope = "ambiguous"
    elif has_each:
        evidence.amount_scope = "unit"
    elif has_total:
        evidence.amount_scope = "total"
    elif (
        evidence.speech == "sale"
        and evidence.quantity is not None
        and evidence.money is not None
        and not evidence.vague_quantity
        and _CASH_TRANSFER_FOR_RE.search(text) is not None
    ):
        evidence.amount_scope = "total"
    elif (
        evidence.quantity is not None
        and evidence.quantity == 1
        and evidence.money is not None
        and not evidence.vague_quantity
    ):
        evidence.amount_scope = "total"
    elif (
        evidence.quantity is not None
        and evidence.money is not None
        and not evidence.vague_quantity
    ):
        evidence.amount_scope = "ambiguous"
    else:
        evidence.amount_scope = "absent"


def _extract_trade(text: str, evidence: Evidence) -> None:
    verbs = (
        r"sold|sell|selling|sale|took|bought|buy|buying|purchased|purchase|"
        r"stock(?:ed|ing)?\s+in"
    )
    if evidence.speech == "purchase":
        cost_match = _PURCHASE_COST_OF_RE.search(text)
        if cost_match is not None:
            item, vague_item = _item_from_body(cost_match.group("body"))
        else:
            item, vague_item = _item_after(text, verbs)
    else:
        cash_match = _CASH_TRANSFER_FOR_RE.search(text)
        if cash_match is not None:
            item, vague_item = _item_from_body(cash_match.group("body"))
        else:
            item, vague_item = _item_after(text, verbs)
    evidence.item = item
    evidence.vague_item = vague_item or evidence.vague_item
    if evidence.speech == "sale":
        evidence.customer = _named_party(text, "to") or _subject_customer(text)
    else:
        evidence.supplier = _named_party(text, "from")


def _extract_inventory(text: str, evidence: Evidence) -> None:
    had = _HAD_ITEM_LOSS_RE.search(text)
    passive = _PASSIVE_INVENTORY_RE.search(text)
    if had is not None:
        item, vague_item = _item_from_body(had.group("body"))
    elif passive is not None:
        item, vague_item = _item_from_body(passive.group("body"))
    else:
        item, vague_item = _item_after(text, _INVENTORY_VERBS)
        if item is None and not vague_item:
            intransitive = _INTRANSITIVE_INVENTORY_RE.search(text)
            if intransitive is not None:
                subject_body = _clean_phrase(intransitive.group("body"))
                if subject_body.lower() not in _SUBJECT_STOP_NAMES:
                    candidate, candidate_vague = _item_from_body(subject_body)
                    if candidate is None or candidate.lower() not in _SUBJECT_STOP_NAMES:
                        item, vague_item = candidate, candidate_vague
    evidence.item = item
    evidence.vague_item = vague_item or evidence.vague_item
    polarity = inventory_polarity(text)
    evidence.reason = inventory_reason(text)
    if polarity != "loss" and polarity != "gain":
        evidence.quantity = None
        return
    if evidence.vague_quantity:
        evidence.quantity = None
        return
    if evidence.quantity is not None:
        sign = -1 if polarity == "loss" else 1
        evidence.quantity = evidence.quantity.copy_abs() * sign


def _extract_expense(text: str, evidence: Evidence) -> None:
    if evidence.money is None and len(evidence.numbers) == 1:
        evidence.money = evidence.numbers[0]
    match = re.search(r"\b(?:on|for)\s+(.+)$", text, re.IGNORECASE)
    raw: str | None = match.group(1) if match is not None else None
    if raw is None:
        paid_match = re.search(
            r"\b(?:paid|pay)\s+(?:the\s+|my\s+|our\s+)?(?P<body>.+)$",
            text,
            re.IGNORECASE,
        )
        if paid_match is not None:
            candidate = paid_match.group("body")
            before_num = re.split(r"\s+\d[\d,]*(?:\.\d+)?\b", candidate, maxsplit=1)[0]
            if before_num and not re.match(r"^\d[\d,]*(?:\.\d+)?\b", before_num.strip()):
                raw = before_num
            else:
                after_num = re.sub(
                    rf"^\s*{NUMBER_RE.pattern}(?:\s+{CURRENCY_RE.pattern})?\s*",
                    "",
                    candidate,
                    count=1,
                    flags=re.IGNORECASE,
                )
                raw = after_num
    if raw is None:
        return
    # Strip trailing price attached via bare-number continuation (e.g. "rent for 70,000").
    raw = re.split(
        r"\s+\b(?:for|at)\s+\d[\d,]*(?:\.\d+)?\b",
        raw,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    description = _SURFACE_DATE_RE.split(raw)[0]
    description = _clean_phrase(description)
    if not description or description.lower() in VAGUE_ITEMS | {"money", "cash", "it"}:
        evidence.description = None
        return
    evidence.description = description


def _extract_debt(text: str, evidence: Evidence) -> None:
    owes_me = re.search(r"\b([A-Za-z][\w'-]*)\s+owes\s+me\b", text, re.IGNORECASE)
    i_owe = re.search(r"\bI\s+owe\s+([A-Za-z][\w'-]*)\b", text, re.IGNORECASE)
    owes = re.search(r"\b([A-Za-z][\w'-]*)\s+owes\b", text, re.IGNORECASE)
    if owes_me is not None and owes_me.group(1).lower() not in STOP_NAMES:
        evidence.customer = owes_me.group(1)
        evidence.direction = "owed_to_business"
    elif i_owe is not None and i_owe.group(1).lower() not in STOP_NAMES:
        evidence.customer = i_owe.group(1)
        evidence.direction = "owed_by_business"
    elif owes is not None and owes.group(1).lower() not in STOP_NAMES | {"i"}:
        evidence.customer = owes.group(1)
        evidence.direction = None
    elif re.search(r"\bon\s+credit\b", text, re.IGNORECASE):
        if re.match(r"^\s*(?:i|we)\b", text, re.IGNORECASE):
            evidence.direction = "owed_by_business"
            evidence.customer = _named_party(text, "from")
        else:
            evidence.direction = "owed_to_business"
            evidence.customer = _subject_customer(text)
        item, vague_item = _item_after(text, "took|bought|purchased|got")
        evidence.item = item
        evidence.vague_item = vague_item or evidence.vague_item


def _extract_partial_item(text: str, evidence: Evidence) -> None:
    """Extract a tentative item name after a quantity for targeted clarification."""
    if evidence.quantity_surface is None:
        return
    match = re.search(
        rf"(?P<body>\b{re.escape(evidence.quantity_surface)}\s+.+)$",
        text,
        re.IGNORECASE,
    )
    if match is None:
        return
    item, vague = _item_from_body(match.group("body"))
    if item and not vague:
        evidence.partial_item = item


def _subject_customer(text: str) -> str | None:
    match = re.match(
        r"^\s*([A-Za-z][\w'-]*)\s+(?:took|bought|purchased|paid|gave)\b",
        text,
        re.IGNORECASE,
    )
    if match is None:
        return None
    name = match.group(1)
    if name.lower() in _SUBJECT_STOP_NAMES:
        return None
    return name


def _item_after(text: str, verbs: str) -> tuple[str | None, bool]:
    match = re.search(rf"\b(?:{verbs})\s+(?P<body>.*)$", text, re.IGNORECASE)
    if match is None:
        return None, False
    return _item_from_body(match.group("body"))


def _item_from_body(body: str) -> tuple[str | None, bool]:
    body = re.split(r"[.!?;,]", body, maxsplit=1)[0]
    body = _ITEM_SPLIT_RE.split(body, maxsplit=1)[0]
    for _ in range(3):
        stripped = _ITEM_FILLER_LEAD_RE.sub("", body.strip())
        if stripped == body.strip():
            break
        body = stripped
    _, _, date_spans = find_concrete_dates(body)
    if date_spans:
        body = mask_spans(body, date_spans)
    body = _clean_phrase(_SURFACE_DATE_RE.sub(" ", body))
    if not body:
        return None, False
    if body.lower() in VAGUE_ITEMS:
        return None, True
    lead = _LEAD_RE.match(body)
    if lead is None:
        if NUMBER_RE.fullmatch(body) is not None:
            return None, False
        stripped_item, _unit = strip_unit_from_item(body, after_quantity=False)
        if not stripped_item:
            return None, False
        if stripped_item.lower() in VAGUE_ITEMS:
            return None, True
        return stripped_item, False
    rest = _clean_phrase(lead.group("rest"))
    rest = _strip_quantity_modifier(rest)
    if not rest:
        return None, False
    rest_item, _unit = strip_unit_from_item(rest, after_quantity=True)
    if not rest_item:
        return None, False
    for _ in range(2):
        stripped = _ITEM_FILLER_LEAD_RE.sub("", rest_item)
        if stripped == rest_item:
            break
        rest_item = _clean_phrase(stripped)
    rest_item, _unit2 = strip_unit_from_item(rest_item, after_quantity=False)
    if not rest_item:
        return None, False
    if rest_item.lower() in VAGUE_ITEMS:
        return None, True
    return rest_item, False


def _named_party(text: str, preposition: str) -> str | None:
    match = re.search(rf"\b{preposition}\s+([A-Za-z][\w'-]*)", text, re.IGNORECASE)
    if match is None:
        return None
    name = match.group(1)
    if name.lower() in STOP_NAMES:
        return None
    return name


def _strip_quantity_modifier(rest: str) -> str:
    """Strip quantifier modifiers like 'more' (or 'extra'/'additional' before a unit)."""
    after_more = re.sub(r"^more\b\s*", "", rest, flags=re.IGNORECASE)
    if after_more != rest:
        return _clean_phrase(after_more)
    after_extra = re.sub(r"^(?:extra|additional)\b\s*", "", rest, flags=re.IGNORECASE)
    if after_extra != rest:
        cleaned_extra = _clean_phrase(after_extra)
        if not cleaned_extra:
            return ""
        stripped, _unit = strip_unit_from_item(cleaned_extra, after_quantity=True)
        if not stripped:
            return cleaned_extra
    return rest


def _clean_phrase(value: str) -> str:
    cleaned = value.strip(" \t\r\n.,!?:;\"'")
    return re.sub(r"\s+", " ", cleaned)
