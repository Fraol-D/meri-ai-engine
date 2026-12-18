"""English patterns for the cases the service must get right without guessing."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

from app.interpreter.normalization import (
    MAX_AMOUNT,
    MAX_QUANTITY,
    addis_yesterday_iso,
    currency_display,
    find_concrete_dates,
    mask_spans,
    normalize_currency,
    scan_concrete_dates,
    to_json_number,
)
from app.interpreter.numbers import (
    NUMBER_EXPR,
    NUMBER_RE,
    parse_number,
)
from app.interpreter.numbers import (
    WORD_NUMBERS as WORD_NUMBERS,
)
from app.interpreter.raw import Draft
from app.interpreter.units import (
    CONTAINER_UNITS,
    ETHIOPIC_CONTAINER_UNITS,
    EXACT_COUNT_UNITS,
    HALF_DOZEN_COUNT,
    UNIT_OF_PREFIX_RE,
    strip_unit_from_item,
)

_LETTER = r"[A-Za-z\u1200-\u137F]"
_AMHARIC_SALE_VERBS = r"ሸጥኩኝ|ሸጥኩ|ሸጨ|ሸጬ|ሸጥን"
_AMHARIC_PURCHASE_VERBS = r"ገዛሁኝ|ገዛሁ|ገዛን"
_AMHARIC_REPAYMENT_VERBS = (
    r"ከፈለኝ|ከፈለችኝ|ከፈሉኝ|መለሰልኝ|መለሰችልኝ|መለሱልኝ|መለሰ|መለሰች|መለሱ"
)
_AMHARIC_EXPLICIT_RETURN_WORDS = (
    r"ተመለሰ|ተመለሰች|ተመለሱ|ተመላሽ|"
    r"ገንዘብ\s+መለስኩ(?:ለት|ላት|ላቸው|ኝ)?|"
    r"መለስኩ(?:ለት|ላት|ላቸው|ኝ)?|መለስን(?:ለት|ላት|ላቸው)?"
)
_AMHARIC_RETURN_ALL_WORDS = rf"(?:{_AMHARIC_EXPLICIT_RETURN_WORDS}|መለሰ|መለሰች|መለሱ)"
_AMHARIC_CREDIT_WORDS = r"በዱቤ|ዱቤ"
_AMHARIC_EXPLICIT_RETURN_RE = re.compile(
    rf"(?<![\u1200-\u137F])(?:{_AMHARIC_EXPLICIT_RETURN_WORDS})(?![\u1200-\u137F])"
)
_AMHARIC_RETURN_ANY_RE = re.compile(
    rf"(?<![\u1200-\u137F])(?:{_AMHARIC_RETURN_ALL_WORDS})(?![\u1200-\u137F])"
)
_AMHARIC_RETURN_MELESE_RE = re.compile(
    r"(?<![\u1200-\u137F])(?:መለሰ|መለሰች|መለሱ)(?![\u1200-\u137F])"
)
_AMHARIC_CUSTOMER_WORD_RE = re.compile(
    r"(?<![\u1200-\u137F])(?:ደንበኛ|ደንበኛው|ደንበኞች)(?![\u1200-\u137F])"
)
_AMHARIC_CANCEL_SALE_RE = re.compile(
    r"(?<![\u1200-\u137F])ሽያጭ(?:ን|ውን)?(?![\u1200-\u137F]).*"
    r"(?<![\u1200-\u137F])(?:ሰርዝ|መልስ|ተመለሰ|መለስኩ)(?![\u1200-\u137F])"
)
_EN_RETURN_VERB_RE = re.compile(
    r"\b(?:returned|returning|returns?|brought\s+back|bring(?:s|ing)?\s+back|"
    r"refund(?:ed|ing|s)?|gave\s+back|give\s+back)\b",
    re.IGNORECASE,
)
_EN_RETURN_ITEM_VERBS = (
    r"returned|returning|returns?|brought\s+back|bring(?:s|ing)?\s+back|refund(?:ed|ing|s)?"
)
_EN_CANCEL_UNDO_SALE_RE = re.compile(
    r"\b(?:undo|cancel(?:led|ed|ing)?|reverse(?:d|ing)?|void(?:ed|ing)?|refund(?:ed|ing)?)\s+"
    r"(?:(?:the|my|our|that|this)\s+)?"
    r"(?:(?P<cust>[A-Za-z\u1200-\u137F][\w\u1200-\u137F'-]*)'s\s+)?"
    r"(?:(?:last|latest|previous|recent)\s+)?"
    r"(?:(?P<item>[A-Za-z\u1200-\u137F][\w\u1200-\u137F\s'-]{0,40}?)\s+)?sale\b",
    re.IGNORECASE,
)
_ADJUST_STOCK_RE = re.compile(
    r"\b(?:adjust(?:ed|ing)?\s+(?:the\s+)?(?:stock|inventory)|"
    r"(?:stock|inventory)\s+adjust(?:ment)?|"
    r"adjust(?:ed|ing)?\s+\S+(?:\s+\S+){0,3}\s+(?:stock|inventory))\b",
    re.IGNORECASE,
)
_AMHARIC_TRADE_VERB_RE = re.compile(
    rf"(?<![\u1200-\u137F])(?:{_AMHARIC_SALE_VERBS}|{_AMHARIC_PURCHASE_VERBS})(?![\u1200-\u137F])"
)
_AMHARIC_SALE_VERB_RE = re.compile(
    rf"(?<![\u1200-\u137F])(?:{_AMHARIC_SALE_VERBS})(?![\u1200-\u137F])"
)
_AMHARIC_PURCHASE_VERB_RE = re.compile(
    rf"(?<![\u1200-\u137F])(?:{_AMHARIC_PURCHASE_VERBS})(?![\u1200-\u137F])"
)
_AMHARIC_REPAYMENT_RE = re.compile(
    rf"(?<![\u1200-\u137F])(?:{_AMHARIC_REPAYMENT_VERBS})(?![\u1200-\u137F])"
)
_AMHARIC_CREDIT_RE = re.compile(
    rf"(?<![\u1200-\u137F])(?:{_AMHARIC_CREDIT_WORDS})(?![\u1200-\u137F])"
)
_CREDIT_CUE_RE = re.compile(
    r"\b(?:on\s+credit|on\s+tab|credit\s+sale|for\s+credit|by\s+credit|in\s+credit|"
    r"(?:will|to)\s+pay\s+later|pay\s+later)\b"
    rf"|(?<![\u1200-\u137F])(?:{_AMHARIC_CREDIT_WORDS})(?![\u1200-\u137F])",
    re.IGNORECASE,
)
_REPAYMENT_RE = re.compile(
    r"\b(?:paid\s+(?:me|us)\s+back|paid\s+back|paid\s+off|paid\s+(?:me|us)|"
    r"repaid|repay|settled|settle)\b"
    rf"|(?<![\u1200-\u137F])(?:{_AMHARIC_REPAYMENT_VERBS})(?![\u1200-\u137F])",
    re.IGNORECASE,
)
_PREFIX_CUR_SYM = r"(?:\bUS\$|[$€£])"
_ETB_CUR_EXPR = (
    r"(?:\b(?:ethiopian\s+birr|birr|etb|br)\b|(?<![\u1200-\u137F])ብር(?![\u1200-\u137F]))"
)
_FOREIGN_CUR_WORD_EXPR = (
    r"(?:\b(?:us\s+dollars?|dollars?|usd|euros?|eur|pounds?|gbp|"
    r"kenyan\s+shillings?|kes)\b"
    r"|(?<![\u1200-\u137F])(?:ዶላር|ዩሮ|ፓውንድ)(?![\u1200-\u137F]))"
)
_FOREIGN_CUR_ANY_EXPR = rf"(?:{_PREFIX_CUR_SYM}|{_FOREIGN_CUR_WORD_EXPR})"
_FOREIGN_CUR_DETECT_RE = re.compile(_FOREIGN_CUR_ANY_EXPR, re.IGNORECASE)

_DEBT_SETTLE_PAYMENT_RE = re.compile(
    rf"\bpaid\s+(?:{_PREFIX_CUR_SYM}\s*)?{NUMBER_EXPR}"
    rf"(?:\s*(?:[$€£]|{_ETB_CUR_EXPR}|{_FOREIGN_CUR_WORD_EXPR}))?"
    r"\s+(?:of|towards?|for|on)\s+(?:(?:his|her|their|the)\s+)?(?:debt|credit|tab|balance)\b",
    re.IGNORECASE,
)
_TRADE_ACTIVITY_RE = re.compile(
    r"\b(?:sold|sell|selling|sale|bought|buy|buying|purchased|purchase|took)\b"
    rf"|(?<![\u1200-\u137F])(?:{_AMHARIC_SALE_VERBS}|{_AMHARIC_PURCHASE_VERBS})(?![\u1200-\u137F])",
    re.IGNORECASE,
)
_SUPPLIER_CREDIT_START_RE = re.compile(
    r"^\s*(?:i|we)\s+(?:just\s+|have\s+|had\s+)?(?:bought|buy|buying|purchased|purchase)\b",
    re.IGNORECASE,
)

CURRENCY_RE = re.compile(
    rf"({_PREFIX_CUR_SYM}|{_ETB_CUR_EXPR}|{_FOREIGN_CUR_WORD_EXPR})",
    re.IGNORECASE,
)
# "per" is a unit price only in "<price> per <item>". "as per the receipt"
# and FX rates ("120 per dollar") are not unit prices.
UNIT_CUE_RE = re.compile(
    r"\b(?:each(?:\s+one)?|apiece|a\s+piece\b(?!\s+of\b)|"
    r"unit\s+price|per\s+unit|"
    r"(?<!as\s)per\s+(?!the\b|our\b|a\b|an\b|this\b|that\b|my\b|your\b|"
    r"dollar\b|dollars\b|usd\b|euro\b|euros\b|eur\b|pound\b|pounds\b|gbp\b|"
    r"kes\b|shilling\b|shillings\b|kenyan\b)\w+)\b"
    r"|(?<![\u1200-\u137F])(?:እያንዳንዱ|በአንዱ|ለአንዱ)(?![\u1200-\u137F])",
    re.IGNORECASE,
)
TOTAL_RE = re.compile(
    r"\b(in\s+total|all\s+together|altogether|for\s+all(?:\s+of\s+them)?|"
    r"for\s+both(?:\s+of\s+them)?|total)\b"
    r"|(?<![\u1200-\u137F])(በጠቅላላ|ጠቅላላ|በአጠቃላይ|አጠቃላይ)(?![\u1200-\u137F])",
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
    r"\b(?:earlier\s+today|this\s+afternoon|this\s+evening|today|tonight)\b"
    r"|(?<![\u1200-\u137F])ዛሬ(?![\u1200-\u137F])",
    re.IGNORECASE,
)
# Yesterday resolves deterministically to the previous calendar day in Africa/Addis_Ababa.
_YESTERDAY_DATE_RE = re.compile(
    r"\byesterday\b|(?<![\u1200-\u137F])(?:ትናንትና|ትላንትና|ትናንት|ትላንት)(?![\u1200-\u137F])",
    re.IGNORECASE,
)
# Future relative dates that refer to a day after addis_today().
FUTURE_RELATIVE_DATE_RE = re.compile(
    rf"\b(?:tomorrow|"
    rf"next\s+(?:{_WEEKDAY}|week|month|year)|"
    rf"in\s+{_RELATIVE_COUNT}\s+(?:day|week|month|year)s?)\b"
    r"|(?<![\u1200-\u137F])(?:ነገ|የሚቀጥለው\s+(?:ሳምንት|ወር|ዓመት))(?![\u1200-\u137F])",
    re.IGNORECASE,
)
# Dates this service cannot resolve without an explicit calendar date. They stay
# a clarification, including when they appear beside today or tonight.
RELATIVE_DATE_RE = re.compile(
    rf"\b(?:tomorrow|this morning|last night|the other day|"
    rf"earlier(?!\s+today\b)|"
    rf"(?:this|last|next)\s+(?:{_WEEKDAY}|week|month|year)|"
    rf"in\s+{_RELATIVE_COUNT}\s+(?:day|week|month|year)s?|"
    rf"{_RELATIVE_COUNT}\s+(?:day|week|month|year)s?\s+ago)\b"
    r"|(?<![\u1200-\u137F])(?:ነገ|የሚቀጥለው\s+(?:ሳምንት|ወር|ዓመት))(?![\u1200-\u137F])",
    re.IGNORECASE,
)
_SURFACE_DATE_RE = re.compile(
    rf"(?:{_OMITTED_DATE_RE.pattern})|(?:{_YESTERDAY_DATE_RE.pattern})|(?:{RELATIVE_DATE_RE.pattern})",
    re.IGNORECASE,
)
_DISC_CUR = rf"(?:{_ETB_CUR_EXPR}|{_FOREIGN_CUR_WORD_EXPR})"
_FX_EQUATION_RE = re.compile(
    r"(?:,\s*)?(?:\(\s*)?(?:(?:at|with|where)\s+)?"
    r"(?:"
    rf"(?:(?<![\dA-Za-z\u1200-\u137F])(?:1|one|አንድ)\s*(?P<fcur1>{_FOREIGN_CUR_ANY_EXPR})|"
    rf"(?P<fcur2>{_PREFIX_CUR_SYM})\s*1\b)"
    rf"\s*(?:=|equals?\b|is\b)\s*(?P<rate1>{NUMBER_EXPR})(?:\s*{_ETB_CUR_EXPR})?"
    rf"|(?P<rate2>{NUMBER_EXPR})\s*{_ETB_CUR_EXPR}\s*(?:=|equals?\b)\s*"
    rf"(?:(?<![\dA-Za-z\u1200-\u137F])(?:1|one|አንድ)\s*(?P<fcur3>{_FOREIGN_CUR_ANY_EXPR})|"
    rf"(?P<fcur4>{_PREFIX_CUR_SYM})\s*1\b)"
    r")"
    r"(?:\s*\))?",
    re.IGNORECASE,
)
_FX_PER_RE = re.compile(
    r"(?:,\s*)?(?:\(\s*)?(?:(?:at|with|@)\s+|(?<![\u1200-\u137F])በ\s+)?"
    r"(?:(?:a|an|the)\s+)?(?:(?:exchange|fx)\s+rate\s+(?:of\s+)?)?"
    rf"(?P<rate>{NUMBER_EXPR})\s*(?:{_ETB_CUR_EXPR}\s*)?"
    rf"(?:/|\bper\s+(?:1\s+)?|(?<![\u1200-\u137F])በ\s*(?:(?:1|አንድ)\s*)?)"
    rf"\s*(?:1\s*)?(?P<fcur>{_FOREIGN_CUR_ANY_EXPR}|(?<=በ)(?:ዶላር|ዩሮ|ፓውንድ)(?![\u1200-\u137F]))"
    r"(?:\s*\))?",
    re.IGNORECASE,
)
_FX_RATE_KEYWORD_RE = re.compile(
    r"(?:,\s*)?(?:\(\s*)?(?:(?:at|with|@)\s+|(?<![\u1200-\u137F])በ\s+)?"
    r"(?:(?:a|an|the)\s+)?"
    r"(?P<kw>(?:exchange|fx)\s+rate|rate|(?<![\u1200-\u137F])ምንዛሬ(?![\u1200-\u137F]))"
    r"(?:\s+(?:of|is|was)|(?:\s*[:=]))?\s+"
    rf"(?P<rate>{NUMBER_EXPR})(?:\s*{_ETB_CUR_EXPR})?"
    rf"(?:\s*(?:/|\bper\s+)\s*(?:1\s*)?(?P<fcur>{_FOREIGN_CUR_ANY_EXPR}))?"
    r"(?:\s*\))?",
    re.IGNORECASE,
)
_FX_PAREN_ETB_RE = re.compile(
    r"\(\s*(?:(?:about|around|approx\.?|approximately|=)\s*)?"
    rf"(?P<etb>{NUMBER_EXPR})\s*{_ETB_CUR_EXPR}"
    r"(?:\s+(?:total|in\s+total|ጠቅላላ|በጠቅላላ))?\s*\)",
    re.IGNORECASE,
)
_FX_INLINE_ETB_RE = re.compile(
    rf"(?:{_PREFIX_CUR_SYM}\s*{NUMBER_EXPR}|{NUMBER_EXPR}\s*(?:[$€£]|{_FOREIGN_CUR_WORD_EXPR}))"
    r"(?:\s+(?:total|in\s+total|each(?:\s+one)?|apiece))?"
    r"\s*(?P<equiv>(?:\bor\b|=|which\s+is|that(?:'s|\s+is))\s*"
    rf"(?P<etb>{NUMBER_EXPR})\s*{_ETB_CUR_EXPR})",
    re.IGNORECASE,
)
_PERCENT_DISCOUNT_RE = re.compile(
    rf"(?:(?:\b(?:with|at|after)\s+)?(?:\ba\s+)?)?"
    rf"(?:"
    rf"\b(?:discount\s+of|less|minus)\s+(?P<pct1>{NUMBER_EXPR})\s*(?:%|percent\b|per\s+cent\b)"
    rf"|(?P<pct2>{NUMBER_EXPR})\s*(?:%|percent\b|per\s+cent\b)\s*(?:discount\b|off\b)"
    rf")",
    re.IGNORECASE,
)
_FIXED_DISCOUNT_RE = re.compile(
    rf"(?:(?:\b(?:with|after)\s+)?(?:\ba\s+)?)?"
    rf"(?:"
    rf"\bdiscount\s+of\s+(?:{_PREFIX_CUR_SYM}\s*)?(?P<amt1>{NUMBER_EXPR})(?:\s*[$€£]|\s+{_DISC_CUR})?"
    rf"|(?:{_PREFIX_CUR_SYM}\s*)?(?P<amt2>{NUMBER_EXPR})(?:\s*[$€£]|\s+{_DISC_CUR})?\s+(?:\b(?:discount|off)\b|(?<![\u1200-\u137F])ቅናሽ(?![\u1200-\u137F]))"
    rf"|\b(?:less|minus)\s+(?:{_PREFIX_CUR_SYM}\s*)?(?P<amt3>{NUMBER_EXPR})(?:\s*[$€£]|\s+{_DISC_CUR})?"
    rf")",
    re.IGNORECASE,
)
_UNCLEAR_DISCOUNT_RE = re.compile(
    r"(?:(?:\b(?:with|after)\s+)?(?:\ba\s+)?)?"
    r"(?:\b(?:some|small|little|big|tiny|bit\s+of(?:\s+a)?)\s+)?"
    r"(?:\b(?:discounts?|discounted)\b|(?<![\u1200-\u137F])ቅናሽ(?![\u1200-\u137F]))",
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
    r"the total(?:\s+refund)? for all\b.+\bor\b.+\bper\b",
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
    "today",
    "yesterday",
    "tonight",
    "tomorrow",
    "earlier",
    "just",
    "also",
    "then",
    "still",
    "already",
    "and",
    "but",
    "so",
    "ዛሬ",
    "ትናንት",
    "ትላንት",
    "ትናንትና",
    "ትላንትና",
    "እኔ",
    "እኛ",
    "ደንበኛ",
    "ደንበኛው",
    "ደንበኞች",
}
_AMHARIC_TO_STOP = frozenset({"አንዱ", "አንድ", "ሁለት", "ሶስት", "ሦስት", "አራት", "አምስት"})
_PARTY_TOKEN = r"[A-Za-z\u1200-\u137F][\w\u1200-\u137F'-]*"
_PAID_AND_OWED_CLAUSE_RE = re.compile(
    r"(?:[,;.]\s*|\s+(?:and|but)\s+|\s+)"
    rf"(?:(?:the|a)\s+)?(?:(?P<subj>{_PARTY_TOKEN})\s+)?"
    r"paid(?:\s+(?:me|us))?\s+"
    rf"(?:{_PREFIX_CUR_SYM}\s*)?(?P<paid>{NUMBER_EXPR})(?:\s*[$€£]|\s+{_DISC_CUR})?"
    r"(?:\s*(?:,|and|but)\s*|\s+)"
    r"(?:(?:he|she|they|customer|client|buyer)\s+)?(?:still\s+)?"
    r"(?:owes?|owed)(?:\s+(?:me|us))?\s+"
    rf"(?:{_PREFIX_CUR_SYM}\s*)?(?P<owed>{NUMBER_EXPR})(?:\s*[$€£]|\s+{_DISC_CUR})?",
    re.IGNORECASE,
)
_PAID_AND_REST_CLAUSE_RE = re.compile(
    r"(?:[,;.]\s*|\s+(?:and|but)\s+|\s+)"
    rf"(?:(?:the|a)\s+)?(?:(?P<subj>{_PARTY_TOKEN})\s+)?"
    r"paid(?:\s+(?:me|us))?\s+"
    rf"(?:{_PREFIX_CUR_SYM}\s*)?(?P<paid>{NUMBER_EXPR})(?:\s*[$€£]|\s+{_DISC_CUR})?"
    r"(?:\s*(?:,|and|but)\s*|\s+)"
    r"(?:(?:he|she|they|customer|client|buyer)\s+)?(?:still\s+)?"
    r"(?:(?:owes?|owed)(?:\s+(?:me|us))?\s+(?:the\s+)?(?:rest|remaining|balance)|"
    r"(?:will\s+pay|to\s+pay|pay)\s+(?:the\s+)?(?:rest|remaining|balance)\s+later)\b",
    re.IGNORECASE,
)
_NUM_PAID_NUM_OWED_RE = re.compile(
    r"(?:[,;.]\s*|\s+(?:and|but)\s+)"
    rf"(?:{_PREFIX_CUR_SYM}\s*)?(?P<paid>{NUMBER_EXPR})(?:\s*[$€£]|\s+{_DISC_CUR})?\s+paid"
    r"(?:\s*(?:,|and|but)\s*|\s+)"
    rf"(?:{_PREFIX_CUR_SYM}\s*)?(?P<owed>{NUMBER_EXPR})(?:\s*[$€£]|\s+{_DISC_CUR})?\s+(?:owed|owes|remaining|left)\b",
    re.IGNORECASE,
)
_WILL_PAY_LATER_CLAUSE_RE = re.compile(
    r"(?:[,;.]\s*|\s+(?:and|but)\s+)?"
    rf"(?:(?:the|a)\s+)?(?:(?P<subj>{_PARTY_TOKEN})\s+)?"
    r"(?:(?:will|to)\s+pay\s+later|pay\s+later)\b",
    re.IGNORECASE,
)
_TRAILING_PAID_AFTER_PRICE_RE = re.compile(
    r"(?:[,;.]\s*)"
    rf"(?:(?:the|a)\s+)?(?:(?P<subj>{_PARTY_TOKEN})\s+)?"
    r"paid(?:\s+(?:me|us))?\s+"
    rf"(?:{_PREFIX_CUR_SYM}\s*)?(?P<paid>{NUMBER_EXPR})(?:\s*[$€£]|\s+{_DISC_CUR})?"
    r"(?:\s+now|\s+upfront|\s+today)?\s*$",
    re.IGNORECASE,
)
_TRAILING_OWED_AFTER_PRICE_RE = re.compile(
    r"(?:[,;.]\s*|\s+(?:and|but)\s+)"
    rf"(?:(?:the|a)\s+)?(?:(?P<subj>{_PARTY_TOKEN})\s+)?"
    r"(?:still\s+)?(?:owes?|owed)(?:\s+(?:me|us))?\s+"
    rf"(?:{_PREFIX_CUR_SYM}\s*)?(?P<owed>{NUMBER_EXPR})(?:\s*[$€£]|\s+{_DISC_CUR})?\s*$",
    re.IGNORECASE,
)
_TRAILING_OWES_REST_RE = re.compile(
    r"(?:[,;.]\s*|\s+(?:and|but)\s+)"
    rf"(?:(?:the|a)\s+)?(?:(?P<subj>{_PARTY_TOKEN})\s+)?"
    r"(?:still\s+)?(?:owes?|owed)(?:\s+(?:me|us))?\s+(?:the\s+)?(?:rest|remaining|balance)\b",
    re.IGNORECASE,
)
_AMHARIC_TO_CUSTOMER_RE = re.compile(
    r"(?<![\u1200-\u137F])ለ(?P<name>[\u1200-\u137F]{2,})(?![\u1200-\u137F])"
)
_CASH_TRANSFER_FOR_RE = re.compile(
    r"\b(?:(?:paid|gave)\s+(?:me|us)|"
    r"(?:customer|client|lady|man|woman|someone|somebody|buyer)\s+paid|"
    r"got|received)\s+"
    rf"(?:{_PREFIX_CUR_SYM}\s*)?(?:{NUMBER_EXPR})"
    rf"(?:\s*[$€£]|\s+{_DISC_CUR})?"
    r"\s+for\s+(?P<body>.+)$",
    re.IGNORECASE,
)
_REFUND_FOR_RE = re.compile(
    r"\b(?:refund(?:ed|ing|s)?|gave\s+back|give\s+back|returned|return(?:ing|s)?)\s+"
    rf"(?:{_PREFIX_CUR_SYM}\s*)?(?:{NUMBER_EXPR})"
    rf"(?:\s*[$€£]|\s+{_DISC_CUR})?"
    r"(?:\s+(?:in\s+total|all\s+together|altogether|total|each(?:\s+one)?|apiece))?"
    r"\s+for\s+(?P<body>.+)$",
    re.IGNORECASE,
)
_AMHARIC_REFUND_FOR_RE = re.compile(
    r"(?<![\u1200-\u137F])ለ(?P<body>" + NUMBER_EXPR + r"\s+.+)$",
    re.IGNORECASE,
)
_LEAD_RE = re.compile(
    rf"^(?P<lead>a few|a lot of|lots of|some|many|several|"
    rf"half\s+(?:a\s+)?(?:dozens?|gross)|ግማሽ\s+ደርዘን|"
    rf"{NUMBER_EXPR}|an|a)\s+(?P<rest>.+)$",
    re.IGNORECASE,
)
_EXACT_COUNT_AFTER_RE = re.compile(
    r"^\s+(?P<unit>dozens?|gross|ደርዘን)(?![A-Za-z0-9_\u1200-\u137F])",
    re.IGNORECASE,
)
_HALF_DOZEN_RE = re.compile(
    r"(?<![A-Za-z0-9_\u1200-\u137F])(?:half\s+(?:a\s+)?dozens?|ግማሽ\s+ደርዘን)"
    r"(?![A-Za-z0-9_\u1200-\u137F])",
    re.IGNORECASE,
)
_ARTICLE_EXACT_COUNT_RE = re.compile(
    r"(?<![A-Za-z0-9_\u1200-\u137F])(?P<art>an|a)\s+(?P<unit>dozens?|gross)"
    r"(?![A-Za-z0-9_\u1200-\u137F])",
    re.IGNORECASE,
)
_CONTAINER_ALT = "|".join(sorted(CONTAINER_UNITS, key=len, reverse=True))
_ARTICLE_CONTAINER_OF_RE = re.compile(
    rf"(?<![A-Za-z0-9_\u1200-\u137F])(?P<art>an|a)\s+(?P<unit>{_CONTAINER_ALT})\s+of\s+\S",
    re.IGNORECASE,
)
_ITEM_SPLIT_RE = re.compile(
    r"(?:\s+\b(?:"
    r"for|at|to|from|on|"
    r"and\s+(?:paid|gave|got|spent|cost|he|she|they|i|we|refund(?:ed|ing)?)\b|"
    r"with\s+(?:a\s+)?(?:unit\s+)?price\b|with\s+(?:a\s+)?cost\b|"
    r"priced\s+at|costing|"
    r"was|were|is|are|cost|costs|"
    r"each|apiece|a\s+piece|unit\s+price|per|total|in\s+total|all\s+together|altogether|"
    r"yesterday|today|tomorrow|tonight|earlier|"
    rf"(?:this|last|next)\s+(?:{_WEEKDAY}|week|month|year|morning|afternoon|evening|night)|"
    r"the\s+other\s+day|"
    r"(?:that\s+)?(?:i|we)\s+(?:sold|bought|purchased|refunded|gave\s+back)"
    r")\b"
    r"|\s+(?:በ(?:\s+|\d|$)|ብር|ዶላር|ዩሮ|ፓውንድ|እና|እያንዳንዱ|በአንዱ|ለአንዱ|በጠቅላላ|ጠቅላላ|በአጠቃላይ|አጠቃላይ|"
    r"ዛሬ|ትናንትና|ትላንትና|ትናንት|ትላንት)"
    rf"|\s+{_PREFIX_CUR_SYM}\s*{NUMBER_EXPR}"
    rf"|\s+{NUMBER_EXPR}\s*[$€£]"
    rf"|\s+{NUMBER_EXPR}\s+(?:{_DISC_CUR}|each\b|apiece\b|a\s+piece\b|unit\s+price\b|per\b|"
    r"total\b|in\s+total\b|all\s+together\b|altogether\b|for\s+all\b|for\s+both\b|"
    r"እያንዳንዱ|በአንዱ|ለአንዱ|በጠቅላላ|ጠቅላላ|በአጠቃላይ|አጠቃላይ))",
    re.IGNORECASE,
)
_ITEM_FILLER_LEAD_RE = re.compile(
    r"^(?:(?:of|the|my|our|those|these|that|this)\s+|(?:እኔ|እኛ)\s+)",
    re.IGNORECASE,
)
_PURCHASE_COST_OF_RE = re.compile(
    r"\bpurchase\s+cost\s+(?:of|for)\s+(?P<body>.*)$",
    re.IGNORECASE,
)
_BUSINESS_TOPIC_RE = re.compile(
    r"\b(?:sold|sell|selling|sale|sales|bought|buy|buying|purchased|purchase|purchases|"
    r"spent|spend|spending|expense|expenses|paid|pay|repaid|repay|settled|settle|"
    r"returned|return|returning|refund|refunded|refunding|brought\s+back|gave\s+back|"
    r"undo|adjust|cost|costs|price|birr|br|etb|usd|dollars?|euros?|eur|pounds?|gbp|"
    r"kes|kenyan\s+shillings?|"
    r"owe|owes|owed|debt|debts|credit|tab|inventory|stock|profit|profits|revenue|margin|summary|"
    r"lost|damaged|stolen|stole|spoiled|spoil|spoilage|removed|remove|broke|broken|found)\b"
    r"|[$€£]"
    rf"|(?<![\u1200-\u137F])(?:{_AMHARIC_SALE_VERBS}|{_AMHARIC_PURCHASE_VERBS}|"
    rf"{_AMHARIC_REPAYMENT_VERBS}|{_AMHARIC_EXPLICIT_RETURN_WORDS}|"
    rf"{_AMHARIC_CREDIT_WORDS}|ብር|ዶላር|ዩሮ|ፓውንድ)(?![\u1200-\u137F])",
    re.IGNORECASE,
)
_TRANSACTION_STATEMENT_RE = re.compile(
    r"\b(?:sold|sell|selling|bought|buy|buying|purchased|purchase|stock(?:ed|ing)?\s+in|"
    r"returned|return|returning|refund|refunded|refunding|brought\s+back|gave\s+back|"
    r"spent|spend|spending|expense|paid|repaid|repay|settled|settle|cost|costs|"
    r"owe|owes|owed|lost|damaged|stolen|stole|spoiled|removed|broke|broken|found)\b"
    rf"|(?<![\u1200-\u137F])(?:{_AMHARIC_SALE_VERBS}|{_AMHARIC_PURCHASE_VERBS}|"
    rf"{_AMHARIC_REPAYMENT_VERBS}|{_AMHARIC_EXPLICIT_RETURN_WORDS})(?![\u1200-\u137F])",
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
    r"^(?:(?:how many|how much|how|what|who|when|which|where|why|did i|do i|have i|"
    r"am i|is there|are there|what's|whats)\b|ስንት(?=\s))",
    re.IGNORECASE,
)
_INVENTORY_VALUE_QUERY_RE = re.compile(
    r"^(?:(?:show|check|get|give|tell(?:\s+me)?|list|view|see)\s+)?"
    r"(?:(?:the|my|our|current|total)\s+)*"
    r"(?:inventory|stock)\s+(?:value|cost|worth|valuation)"
    r"(?:\s+(?:now|today|currently|right\s+now))?\s*[.!?]*$",
    re.IGNORECASE,
)
_QUERY_PERIOD_TAIL = (
    r"(?:\s+(?:for|of|in|from|during|on|over))?"
    r"\s+(?:"
    r"today|tonight|yesterday|tomorrow|"
    rf"(?:this|the|last|next|past)\s+(?:week|month|year|day|{_WEEKDAY})|"
    r"(?:last|past|next|in)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:days?|weeks?|months?|years?)|"
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:days?|weeks?|months?|years?)\s+ago|"
    r"all[\s-]+time|overall|so\s+far|ever|lifetime|"
    r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4}|"
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
    r"(?:\s+\d{1,2}(?:st|nd|rd|th)?)?(?:,?\s+\d{4})?|"
    r"ዛሬ|ትናንትና|ትላንትና|ትናንት|ትላንት|ነገ|"
    r"ይህ\s+(?:ሳምንት|ወር|ዓመት)|ባለፈው\s+(?:ሳምንት|ወር|ዓመት)|"
    r"የሚቀጥለው\s+(?:ሳምንት|ወር|ዓመት)|ሁልጊዜ"
    r")"
)
_SUMMARY_TOPIC_NOUN = r"(?:sales|revenue|spending|expenses|purchases|summary|overview|report)"
_BUSINESS_SUMMARY_QUERY_RE = re.compile(
    r"^(?:please\s+)?"
    r"(?:"
    r"(?:show|tell|say|give|check|get|list|view|see|display|report|print)"
    r"(?:\s+(?:me|us))?(?:\s+about)?"
    r"\s+(?:(?:the|my|our|a|current|total|overall|business|daily|weekly|monthly)\s+)*"
    rf"(?:{_SUMMARY_TOPIC_NOUN}|spend)"
    r"|"
    r"(?:(?:the|my|our|total|overall|business|daily|weekly|monthly)\s+)+"
    rf"{_SUMMARY_TOPIC_NOUN}"
    r"|"
    r"summary"
    r")"
    rf"(?:{_QUERY_PERIOD_TAIL})?"
    r"(?:\s+please)?\s*[.!?]*$",
    re.IGNORECASE,
)
_ASSERTION_RE = re.compile(
    r"^(?:(?:i|we)\s+(?:sold|bought|spent|lost|found|owe|paid|purchased|stocked\s+in)|"
    r"stock(?:ed|ing)?\s+in)\b",
    re.IGNORECASE,
)

BulkDeleteScope = Literal[
    "all",
    "sale",
    "expense",
    "purchase",
    "customer_debt",
    "inventory_adjustment",
]

_BULK_DELETE_EVENT_TYPES: dict[BulkDeleteScope, tuple[str, ...] | None] = {
    "all": None,
    "sale": ("sale",),
    "expense": ("expense",),
    "purchase": ("purchase",),
    "customer_debt": ("customer_debt",),
    "inventory_adjustment": ("inventory_adjustment",),
}

_BULK_EN_LEAD = (
    r"^(?:please\s+)?"
    r"(?:(?:i\s+)?(?:want\s+to|would\s+like\s+to|need\s+to)\s+|"
    r"(?:can|could)\s+you\s+(?:please\s+)?)?"
)
_BULK_EN_VERB = r"(?:delete|clear|wipe(?:\s+out)?|erase|remove|reset|purge)"
_BULK_EN_ALL_DET = r"all(?:\s+of)?(?:\s+(?:my|our|the|active))*"
_BULK_EN_TAIL = r"(?:\s+please)?\s*[.!?]*$"

_BULK_AM_LEAD = r"^(?:(?:እባክህ|እባክሽ|እባክዎ|እባክዎን)\s+)?"
_BULK_AM_VERB = r"(?:ሰርዝ|ሰርዝልኝ|አጥፋ|አጥፋልኝ|አጽዳ|አፅዳ)"
_BULK_AM_TAIL = r"\s*[.!?።]*$"

_BULK_DELETE_PATTERNS: tuple[tuple[BulkDeleteScope, re.Pattern[str]], ...] = (
    (
        "inventory_adjustment",
        re.compile(
            rf"{_BULK_EN_LEAD}{_BULK_EN_VERB}\s+{_BULK_EN_ALL_DET}\s+"
            rf"(?:inventory|stock)\s+adjustments?(?:\s+records?)?{_BULK_EN_TAIL}",
            re.IGNORECASE,
        ),
    ),
    (
        "inventory_adjustment",
        re.compile(
            rf"{_BULK_AM_LEAD}"
            r"(?:ሁሉንም\s+የክምችት\s+(?:ለውጦቼን|ለውጦችን|ለውጦች|ለውጥ)|"
            r"የክምችት\s+(?:ለውጦቼን|ለውጦችን)\s+ሁሉ)"
            rf"\s+{_BULK_AM_VERB}{_BULK_AM_TAIL}",
        ),
    ),
    (
        "customer_debt",
        re.compile(
            rf"{_BULK_EN_LEAD}{_BULK_EN_VERB}\s+{_BULK_EN_ALL_DET}\s+"
            rf"(?:customer\s+)?debts?(?:\s+records?)?{_BULK_EN_TAIL}",
            re.IGNORECASE,
        ),
    ),
    (
        "customer_debt",
        re.compile(
            rf"{_BULK_AM_LEAD}"
            r"(?:ሁሉንም\s+(?:የደንበኛ\s+)?(?:ዕዳዎቼን|ዕዳዎችን|ዕዳዎች|ዕዳ|እዳዎቼን|እዳዎችን|እዳዎች|እዳ)|"
            r"(?:የደንበኛ\s+)?(?:ዕዳዎቼን|ዕዳዎችን|እዳዎቼን|እዳዎችን)\s+ሁሉ)"
            rf"\s+{_BULK_AM_VERB}{_BULK_AM_TAIL}",
        ),
    ),
    (
        "sale",
        re.compile(
            rf"{_BULK_EN_LEAD}{_BULK_EN_VERB}\s+{_BULK_EN_ALL_DET}\s+"
            rf"sales?(?:\s+records?)?{_BULK_EN_TAIL}",
            re.IGNORECASE,
        ),
    ),
    (
        "sale",
        re.compile(
            rf"{_BULK_AM_LEAD}"
            r"(?:ሁሉንም\s+(?:ሽያጮቼን|ሽያጮችን|ሽያጮች|ሽያጭ)|"
            r"(?:ሽያጮቼን|ሽያጮችን)\s+ሁሉ)"
            rf"\s+{_BULK_AM_VERB}{_BULK_AM_TAIL}",
        ),
    ),
    (
        "expense",
        re.compile(
            rf"{_BULK_EN_LEAD}{_BULK_EN_VERB}\s+{_BULK_EN_ALL_DET}\s+"
            rf"expenses?(?:\s+records?)?{_BULK_EN_TAIL}",
            re.IGNORECASE,
        ),
    ),
    (
        "expense",
        re.compile(
            rf"{_BULK_AM_LEAD}"
            r"(?:ሁሉንም\s+(?:ወጪዎቼን|ወጪዎችን|ወጪዎች|ወጪ)|"
            r"(?:ወጪዎቼን|ወጪዎችን)\s+ሁሉ)"
            rf"\s+{_BULK_AM_VERB}{_BULK_AM_TAIL}",
        ),
    ),
    (
        "purchase",
        re.compile(
            rf"{_BULK_EN_LEAD}{_BULK_EN_VERB}\s+{_BULK_EN_ALL_DET}\s+"
            rf"purchases?(?:\s+records?)?{_BULK_EN_TAIL}",
            re.IGNORECASE,
        ),
    ),
    (
        "purchase",
        re.compile(
            rf"{_BULK_AM_LEAD}"
            r"(?:ሁሉንም\s+(?:ግዢዎቼን|ግዢዎችን|ግዢዎች|ግዢ|ግዥዎቼን|ግዥዎችን|ግዥ)|"
            r"(?:ግዢዎቼን|ግዢዎችን|ግዥዎቼን|ግዥዎችን)\s+ሁሉ)"
            rf"\s+{_BULK_AM_VERB}{_BULK_AM_TAIL}",
        ),
    ),
    (
        "all",
        re.compile(
            rf"{_BULK_EN_LEAD}{_BULK_EN_VERB}\s+(?:everything|all\s+of\s+it){_BULK_EN_TAIL}",
            re.IGNORECASE,
        ),
    ),
    (
        "all",
        re.compile(
            rf"{_BULK_EN_LEAD}reset\s+(?:all(?:\s+of)?\s+)?"
            r"(?:(?:my|our|the|active)\s+)*"
            rf"(?:data|records?|transactions?|entries|history|events?|business\s+data)"
            rf"{_BULK_EN_TAIL}",
            re.IGNORECASE,
        ),
    ),
    (
        "all",
        re.compile(
            rf"{_BULK_EN_LEAD}{_BULK_EN_VERB}\s+{_BULK_EN_ALL_DET}\s+"
            rf"(?:data|records?|transactions?|entries|history|events?|business\s+data)"
            rf"{_BULK_EN_TAIL}",
            re.IGNORECASE,
        ),
    ),
    (
        "all",
        re.compile(
            rf"{_BULK_AM_LEAD}"
            r"(?:ሁሉንም(?:\s+(?:መዝገቦቼን|መዝገቦችን|መዝገቦች|ዳታዬን|ዳታውን|ዳታ|"
            r"መረጃዎቼን|መረጃዎችን|መረጃ|ግብይቶቼን|ግብይቶችን))?|"
            r"(?:መዝገቦቼን|መዝገቦችን|ዳታዬን|ዳታውን|መረጃዎቼን|ግብይቶቼን)\s+ሁሉ)"
            rf"\s+{_BULK_AM_VERB}{_BULK_AM_TAIL}",
        ),
    ),
)


def bulk_delete_event_types(scope: BulkDeleteScope) -> list[str] | None:
    """Return the event_types list for a bulk delete scope, or None for 'all'."""
    types = _BULK_DELETE_EVENT_TYPES.get(scope)
    return list(types) if types is not None else None


def detect_bulk_delete_scope(text: str) -> BulkDeleteScope | None:
    """Detect an explicit bulk wipe/clear/reset request, returning its scope."""
    stripped = re.sub(r"\s+", " ", text.strip())
    if not stripped:
        return None
    for scope, pattern in _BULK_DELETE_PATTERNS:
        if pattern.match(stripped) is not None:
            return scope
    return None


@dataclass
class Evidence:
    original: str
    speech: str = "unknown"
    item: str | None = None
    unit: str | None = None
    description: str | None = None
    customer: str | None = None
    supplier: str | None = None
    reason: str | None = None
    direction: str | None = None
    quantity: Decimal | None = None
    quantity_surface: str | None = None
    single_pack_quantity: bool = False
    container_unit: str | None = None
    container_quantity: Decimal | None = None
    money: Decimal | None = None
    money_surface: str | None = None
    currency: str | None = None
    currency_surface: str | None = None
    currency_unrecognized: bool = False
    amount_scope: str = "absent"
    date: str | None = None
    date_invalid: bool = False
    invalid_date_surface: str | None = None
    invalid_date_label: str | None = None
    future_date_phrase: str | None = None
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
    negative_quantity: bool = False
    zero_quantity: bool = False
    negative_amount: bool = False
    return_ref_sale: bool = False
    bare_money_span: tuple[int, int] | None = None
    discount_type: str | None = None
    discount_value: Decimal | None = None
    discount_unclear: bool = False
    is_credit: bool = False
    paid_amount: Decimal | None = None
    owed_amount: Decimal | None = None
    owes_rest: bool = False
    credit_payment_invalid: bool = False
    credit_customer: str | None = None
    note: str | None = None
    exchange_rate: Decimal | None = None
    exchange_rate_invalid: bool = False
    etb_equivalent: Decimal | None = None
    etb_equivalent_is_unit: bool = False
    fx_foreign_currency: str | None = None
    bulk_delete_scope: BulkDeleteScope | None = None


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
            or _BUSINESS_SUMMARY_QUERY_RE.match(clause) is not None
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
    if (
        is_chitchat(stripped)
        or is_compound_request(stripped)
        or is_profit_query(stripped)
        or detect_bulk_delete_scope(stripped) is not None
    ):
        return False
    if stripped.endswith("?"):
        return True
    if _INTERROGATIVE_RE.match(stripped) is not None:
        return True
    if _INVENTORY_VALUE_QUERY_RE.match(stripped) is not None:
        return True
    return _BUSINESS_SUMMARY_QUERY_RE.match(stripped) is not None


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
    bulk_scope = detect_bulk_delete_scope(original)
    if bulk_scope is not None:
        evidence.speech = "bulk_delete"
        evidence.bulk_delete_scope = bulk_scope
        return evidence
    if is_query(original):
        evidence.speech = "query"
        return evidence

    working = original.rstrip(".!?")
    date_scan = scan_concrete_dates(working)
    concrete = date_scan.iso_date
    invalid = date_scan.invalid
    spans = date_scan.spans
    future_matches = list(FUTURE_RELATIVE_DATE_RE.finditer(working))
    future_spans = [match.span() for match in future_matches]
    unresolved_spans = [match.span() for match in RELATIVE_DATE_RE.finditer(working)]
    yesterday_spans = [match.span() for match in _YESTERDAY_DATE_RE.finditer(working)]
    omitted_spans = [match.span() for match in _OMITTED_DATE_RE.finditer(working)]
    evidence.date_invalid = invalid
    evidence.invalid_date_surface = date_scan.invalid_surface
    evidence.invalid_date_label = date_scan.invalid_label
    # A concrete calendar date wins over yesterday, today, and any other
    # relative phrase. Unresolved relative dates stay clarifications.
    # Yesterday resolves to Africa/Addis_Ababa yesterday; today is omitted.
    if invalid:
        evidence.date = None
        evidence.relative_date = False
    elif concrete is not None:
        evidence.date = concrete
        evidence.relative_date = False
    elif future_matches:
        evidence.future_date_phrase = future_matches[0].group(0)
        evidence.relative_date = True
        evidence.date = None
    elif unresolved_spans:
        evidence.relative_date = True
        evidence.date = None
    elif yesterday_spans:
        evidence.date = addis_yesterday_iso()
        evidence.relative_date = False
    else:
        evidence.date = None
    date_masked = mask_spans(
        working,
        spans + future_spans + unresolved_spans + yesterday_spans + omitted_spans,
    )
    fx_spans = _extract_exchange_rate(date_masked, evidence)
    after_fx = mask_spans(date_masked, fx_spans)
    _extract_currency(after_fx, evidence)
    if evidence.currency is None and evidence.fx_foreign_currency is not None:
        evidence.currency = evidence.fx_foreign_currency
        evidence.currency_surface = evidence.fx_foreign_currency
    discount_spans = _extract_discount(after_fx, evidence)
    after_discount = mask_spans(after_fx, discount_spans)
    credit_spans = _extract_credit_payment(after_discount, evidence)
    masked = mask_spans(after_discount, credit_spans)
    fx_masked_working = mask_spans(working, fx_spans)
    trade_text = mask_spans(working, fx_spans + discount_spans + credit_spans)

    _extract_numbers(masked, evidence)
    _extract_vague(masked, evidence)
    _extract_speech(trade_text, evidence)
    _extract_scope(trade_text, evidence)

    if evidence.speech == "sale_return":
        _extract_return(trade_text, evidence)
    elif evidence.speech == "debt_payment":
        _extract_debt_payment(fx_masked_working, evidence)
    elif evidence.speech == "customer_debt":
        _extract_debt(fx_masked_working, evidence)
    elif evidence.speech == "inventory_adjustment":
        _extract_inventory(working, evidence)
    elif evidence.speech == "expense":
        _extract_expense(fx_masked_working, evidence)
    elif evidence.speech in {"sale", "purchase"}:
        _extract_trade(trade_text, evidence)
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
    if (
        evidence.money is not None
        and not evidence.vague_amount
        and not evidence.negative_amount
        and evidence.money > 0
    ):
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
        exchange_rate=evidence.exchange_rate,
        exchange_rate_invalid=evidence.exchange_rate_invalid,
        etb_equivalent=evidence.etb_equivalent,
        etb_equivalent_is_unit=evidence.etb_equivalent_is_unit,
        fx_foreign_currency=evidence.fx_foreign_currency,
        customer=evidence.customer,
        unit=evidence.unit,
        supplier=evidence.supplier,
        description=evidence.description,
        reason=evidence.reason,
        direction=evidence.direction,
        date=date,
        note=evidence.note,
        paid_amount=evidence.paid_amount,
        owed_amount=evidence.owed_amount,
        is_credit=evidence.is_credit,
        vague_quantity=evidence.vague_quantity,
        vague_amount=evidence.vague_amount,
        vague_item=evidence.vague_item,
        discount_type=evidence.discount_type,
        discount_value=evidence.discount_value,
        discount_unclear=evidence.discount_unclear,
    )


def _clean_credit_subject(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip(" \t\r\n.,!?:;\"'")
    if not cleaned:
        return None
    if cleaned.lower() in _SUBJECT_STOP_NAMES:
        return None
    if _parse_number(cleaned) is not None:
        return None
    return cleaned


def _extract_credit_payment(text: str, evidence: Evidence) -> list[tuple[int, int]]:
    """Extract credit / partial-payment clauses on sales and return spans to mask."""
    if _TRADE_ACTIVITY_RE.search(text) is None:
        return []
    if _SUPPLIER_CREDIT_START_RE.match(text) is not None:
        return []

    spans: list[tuple[int, int]] = []

    if _AMHARIC_SALE_VERB_RE.search(text) is not None:
        am_to = _AMHARIC_TO_CUSTOMER_RE.search(text)
        if am_to is not None:
            name = am_to.group("name").strip()
            if name and name not in _AMHARIC_TO_STOP and _parse_number(name) is None:
                evidence.credit_customer = name
                spans.append(am_to.span())

    working = mask_spans(text, spans) if spans else text

    def _record_paid_owed(
        paid_raw: str | None,
        owed_raw: str | None,
        subj_raw: str | None = None,
    ) -> None:
        subj = _clean_credit_subject(subj_raw)
        if subj and not evidence.credit_customer:
            evidence.credit_customer = subj
        if paid_raw is not None:
            paid_val = _parse_number(paid_raw)
            if (
                paid_val is None
                or not paid_val.is_finite()
                or paid_val < 0
                or paid_val > MAX_AMOUNT
            ):
                evidence.credit_payment_invalid = True
            else:
                evidence.paid_amount = paid_val
        if owed_raw is not None:
            owed_val = _parse_number(owed_raw)
            if (
                owed_val is None
                or not owed_val.is_finite()
                or owed_val < 0
                or owed_val > MAX_AMOUNT
            ):
                evidence.credit_payment_invalid = True
            else:
                evidence.owed_amount = owed_val

    matched_split = False
    for pattern in (_PAID_AND_OWED_CLAUSE_RE, _NUM_PAID_NUM_OWED_RE):
        match = pattern.search(working)
        if match is not None:
            spans.append(match.span())
            _record_paid_owed(
                match.group("paid"),
                match.group("owed"),
                match.groupdict().get("subj"),
            )
            matched_split = True
            break

    if not matched_split:
        rest_match = _PAID_AND_REST_CLAUSE_RE.search(working)
        if rest_match is not None:
            spans.append(rest_match.span())
            _record_paid_owed(
                rest_match.group("paid"),
                None,
                rest_match.groupdict().get("subj"),
            )
            evidence.owes_rest = True
            matched_split = True

    working = mask_spans(text, spans) if spans else text
    if not matched_split:
        owed_only = _TRAILING_OWED_AFTER_PRICE_RE.search(working)
        if owed_only is not None:
            spans.append(owed_only.span())
            _record_paid_owed(
                None,
                owed_only.group("owed"),
                owed_only.groupdict().get("subj"),
            )
            matched_split = True
        else:
            paid_after = _TRAILING_PAID_AFTER_PRICE_RE.search(working)
            if paid_after is not None:
                before_paid = working[: paid_after.start()]
                if (
                    UNIT_CUE_RE.search(before_paid) is not None
                    or TOTAL_RE.search(before_paid) is not None
                    or re.search(r"\b(?:for|at)\s+" + NUMBER_EXPR, before_paid, re.IGNORECASE)
                    is not None
                ):
                    spans.append(paid_after.span())
                    _record_paid_owed(
                        paid_after.group("paid"),
                        None,
                        paid_after.groupdict().get("subj"),
                    )
                    matched_split = True

    working = mask_spans(text, spans) if spans else text
    owes_rest_only = _TRAILING_OWES_REST_RE.search(working)
    if owes_rest_only is not None:
        spans.append(owes_rest_only.span())
        subj = _clean_credit_subject(owes_rest_only.groupdict().get("subj"))
        if subj and not evidence.credit_customer:
            evidence.credit_customer = subj
        evidence.owes_rest = True

    working = mask_spans(text, spans) if spans else text
    pay_later = _WILL_PAY_LATER_CLAUSE_RE.search(working)
    if pay_later is not None:
        spans.append(pay_later.span())
        subj = _clean_credit_subject(pay_later.groupdict().get("subj"))
        if subj and not evidence.credit_customer:
            evidence.credit_customer = subj
        evidence.is_credit = True

    working = mask_spans(text, spans) if spans else text
    for credit_match in _CREDIT_CUE_RE.finditer(working):
        spans.append(credit_match.span())
        evidence.is_credit = True

    if evidence.is_credit and evidence.paid_amount is None and evidence.owed_amount is None:
        evidence.paid_amount = Decimal(0)
    return spans


def _extract_discount(text: str, evidence: Evidence) -> list[tuple[int, int]]:
    """Extract explicit percentage or fixed discounts and return spans to mask."""
    spans: list[tuple[int, int]] = []
    parsed: list[tuple[str, Decimal]] = []
    invalid_found = False

    for match in _PERCENT_DISCOUNT_RE.finditer(text):
        spans.append(match.span())
        raw = match.group("pct1") or match.group("pct2") or ""
        value = _parse_number(raw)
        if value is None or not value.is_finite() or value <= 0 or value >= Decimal("100"):
            invalid_found = True
        else:
            parsed.append(("percent", value))

    after_pct = mask_spans(text, spans)
    for match in _FIXED_DISCOUNT_RE.finditer(after_pct):
        spans.append(match.span())
        raw = match.group("amt1") or match.group("amt2") or match.group("amt3") or ""
        value = _parse_number(raw)
        if value is None or not value.is_finite() or value <= 0 or value > MAX_AMOUNT:
            invalid_found = True
        else:
            parsed.append(("fixed", value))

    after_known = mask_spans(text, spans)
    unclear_spans = [match.span() for match in _UNCLEAR_DISCOUNT_RE.finditer(after_known)]
    if unclear_spans:
        spans.extend(unclear_spans)
        invalid_found = True

    if invalid_found or len(parsed) > 1:
        evidence.discount_unclear = True
        evidence.discount_type = None
        evidence.discount_value = None
    elif len(parsed) == 1:
        evidence.discount_type, evidence.discount_value = parsed[0]
    return spans


def _extract_exchange_rate(text: str, evidence: Evidence) -> list[tuple[int, int]]:
    """Extract inline user-supplied FX rates or ETB equivalents and return spans to mask."""
    spans: list[tuple[int, int]] = []

    def _record_rate(raw_rate: str, raw_fcur: str | None) -> None:
        val = _parse_number(raw_rate)
        if val is None or not val.is_finite() or val <= 0 or val > MAX_AMOUNT:
            evidence.exchange_rate_invalid = True
            evidence.exchange_rate = None
        else:
            evidence.exchange_rate = val
        if raw_fcur:
            fcode = normalize_currency(raw_fcur)
            if fcode and fcode != "ETB":
                evidence.fx_foreign_currency = fcode

    eq_match = _FX_EQUATION_RE.search(text)
    if eq_match is not None:
        spans.append(eq_match.span())
        raw_rate = eq_match.group("rate1") or eq_match.group("rate2") or ""
        raw_fcur = (
            eq_match.group("fcur1")
            or eq_match.group("fcur2")
            or eq_match.group("fcur3")
            or eq_match.group("fcur4")
        )
        _record_rate(raw_rate, raw_fcur)
        return spans

    per_match = _FX_PER_RE.search(text)
    if per_match is not None:
        spans.append(per_match.span())
        _record_rate(per_match.group("rate"), per_match.group("fcur"))
        return spans

    kw_match = _FX_RATE_KEYWORD_RE.search(text)
    if kw_match is not None:
        kw_lower = kw_match.group("kw").strip().lower()
        rest_text = mask_spans(text, [kw_match.span()])
        has_foreign = (
            kw_match.group("fcur") is not None
            or _FOREIGN_CUR_DETECT_RE.search(rest_text) is not None
            or kw_lower != "rate"
        )
        if has_foreign:
            spans.append(kw_match.span())
            _record_rate(kw_match.group("rate"), kw_match.group("fcur"))
            return spans

    if _FOREIGN_CUR_DETECT_RE.search(text) is not None:
        paren_match = _FX_PAREN_ETB_RE.search(text)
        if paren_match is not None:
            val = _parse_number(paren_match.group("etb"))
            spans.append(paren_match.span())
            if val is None or not val.is_finite() or val <= 0 or val > MAX_AMOUNT:
                evidence.exchange_rate_invalid = True
            else:
                evidence.etb_equivalent = val
                trailing = text[paren_match.end() :]
                evidence.etb_equivalent_is_unit = UNIT_CUE_RE.search(trailing) is not None
            return spans

        inline_match = _FX_INLINE_ETB_RE.search(text)
        if inline_match is not None:
            val = _parse_number(inline_match.group("etb"))
            equiv_span = inline_match.span("equiv")
            spans.append(equiv_span)
            if val is None or not val.is_finite() or val <= 0 or val > MAX_AMOUNT:
                evidence.exchange_rate_invalid = True
            else:
                evidence.etb_equivalent = val
                trailing = text[equiv_span[1] :]
                evidence.etb_equivalent_is_unit = UNIT_CUE_RE.search(trailing) is not None
            return spans

    return spans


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


_BARE_MONEY_AFTER_RE = re.compile(
    r"^(?:\s*$|[\s,;.!?]|\s+(?:(?:to|from|on|in|with|and|or|"
    r"today|tonight|yesterday|tomorrow|earlier|this|last|next)\b|"
    r"(?:ዛሬ|ትናንት|ትላንት|ትናንትና|ትላንትና|እና)(?![\u1200-\u137F])))",
    re.IGNORECASE,
)
_NON_PRICE_BEFORE_RE = re.compile(
    r"(?:\b(?:of|by|size|model|no\.?|number|type|grade|class|tier|level)\s*$|#\s*$)",
    re.IGNORECASE,
)


def _extract_numbers(text: str, evidence: Evidence) -> None:
    quantity: tuple[Decimal, str] | None = None
    money: tuple[Decimal, str, str] | None = None
    last_money_end: int | None = None
    seen_money = False
    bare_money_candidates: list[tuple[Decimal, str, int, int, str, str]] = []

    half_dozen = _HALF_DOZEN_RE.search(text)
    if half_dozen is not None:
        half_val = Decimal(HALF_DOZEN_COUNT)
        quantity = (half_val, str(HALF_DOZEN_COUNT))
        evidence.single_pack_quantity = True
        evidence.quantity_values.append(half_val)
    else:
        art_exact = _ARTICLE_EXACT_COUNT_RE.search(text)
        if art_exact is not None:
            art_before = text[max(0, art_exact.start() - 12) : art_exact.start()]
            if re.search(r"\bper\s*$", art_before, re.IGNORECASE) is None:
                mult = EXACT_COUNT_UNITS[art_exact.group("unit").lower()]
                mult_val = Decimal(mult)
                quantity = (mult_val, str(mult))
                evidence.single_pack_quantity = True
                evidence.quantity_values.append(mult_val)
        if quantity is None:
            art_cont = _ARTICLE_CONTAINER_OF_RE.search(text)
            if art_cont is not None:
                art_before = text[max(0, art_cont.start() - 12) : art_cont.start()]
                if re.search(r"\bper\s*$", art_before, re.IGNORECASE) is None:
                    quantity = (Decimal(1), "1")
                    evidence.single_pack_quantity = True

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
                    rf"\s*(?:{CURRENCY_RE.pattern}\s+)?(?:and|or)\s+(?:{_PREFIX_CUR_SYM}\s*)?",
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
            if value < 0:
                evidence.negative_amount = True
            if money is None:
                money = (value, match.group(1), after)
            continue
        if (
            quantity is not None
            and money is None
            and _BARE_MONEY_AFTER_RE.match(after) is not None
            and _NON_PRICE_BEFORE_RE.search(before) is None
        ):
            bare_money_candidates.append(
                (value, match.group(1), match.start(), match.end(), after, before)
            )
            continue
        if re.match(rf"\s+{_LETTER}", after) and abs(value) <= MAX_QUANTITY:
            exact_after = _EXACT_COUNT_AFTER_RE.match(after)
            if exact_after is not None:
                mult = EXACT_COUNT_UNITS[exact_after.group("unit").lower()]
                expanded = value * Decimal(mult)
                if abs(expanded) <= MAX_QUANTITY:
                    evidence.quantity_values.append(expanded)
                    if value < 0:
                        evidence.negative_quantity = True
                    elif value == 0:
                        evidence.zero_quantity = True
                    if quantity is None:
                        quantity = (expanded, str(to_json_number(expanded)))
                        evidence.single_pack_quantity = value == 1
                    continue
            evidence.quantity_values.append(value)
            if value < 0:
                evidence.negative_quantity = True
            elif value == 0:
                evidence.zero_quantity = True
            if quantity is None:
                quantity = (value, match.group(1))
    if money is None and quantity is not None and bare_money_candidates:
        val, surf, start, end, cand_after, _cand_before = bare_money_candidates[-1]
        money = (val, surf, cand_after)
        evidence.money_values.append(val)
        evidence.money_surfaces.append(surf)
        evidence.bare_money_span = (start, end)
        if val < 0:
            evidence.negative_amount = True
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
    if re.search(rf"{_PREFIX_CUR_SYM}\s*$", before, re.IGNORECASE):
        return True
    if re.match(r"\s*[$€£]", after):
        return True
    if re.match(rf"\s+{CURRENCY_RE.pattern}", after, re.IGNORECASE):
        return True
    if CURRENCY_RE.match(after.strip()):
        return True
    if (
        re.match(
            r"\s+(?:(?:each(?:\s+one)?|apiece|a\s+piece\b(?!\s+of\b)|unit\s+price|"
            r"total(?:\s+(?:amount|price|cost))?|in\s+total|all\s+together|altogether|"
            r"for\s+all(?:\s+of\s+them)?|for\s+both(?:\s+of\s+them)?|"
            r"per\s+(?!the\b|our\b|a\b|an\b|this\b|that\b|my\b|your\b)[A-Za-z]+)\b|"
            r"(?:እያንዳንዱ|በአንዱ|ለአንዱ|በጠቅላላ|ጠቅላላ|በአጠቃላይ|አጠቃላይ)(?![\u1200-\u137F]))",
            after,
            re.IGNORECASE,
        )
        is not None
    ):
        if (
            has_prior_money
            and re.match(rf"\s+per\s+(?:{_CONTAINER_ALT})\b", after, re.IGNORECASE) is not None
            and re.search(
                r"\b(?:for|at|price(?:\s+of|\s+is|\s+was)?)\s*$",
                before,
                re.IGNORECASE,
            )
            is None
        ):
            return False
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
            and re.match(rf"\s+{_LETTER}", after)
            and not re.match(
                r"\s+(?:(?:each(?:\s+one)?|apiece|a\s+piece\b|unit\s+price|per\b|"
                r"total|in\s+total|all\s+together|altogether|for\s+all|for\s+both|"
                r"yesterday|today|tomorrow|tonight|earlier|this|last|next|"
                r"on|in|from|to|and|or|as|with)\b|"
                r"(?:እያንዳንዱ|በአንዱ|ለአንዱ|በጠቅላላ|ጠቅላላ|ዛሬ|ትናንት|ትላንት)(?![\u1200-\u137F]))",
                after,
                re.IGNORECASE,
            )
        ):
            return False
        return True
    if re.search(
        r"(?:\b(?:paid\s+(?:me|us)\s+back|paid\s+back|paid\s+off|paid\s+(?:me|us)|"
        r"paid|pay|repaid|repay|settled|settle|"
        r"refund(?:ed|ing|s)?|gave\s+back|give\s+back|"
        r"spent|spend|spending|got|received|costing|priced\s+at|"
        r"gave\s+(?:me|us)|(?:owe|owes|owed)(?:\s+(?:me|us))?)\b|"
        rf"(?<![\u1200-\u137F])(?:{_AMHARIC_SALE_VERBS}|{_AMHARIC_PURCHASE_VERBS}|"
        rf"{_AMHARIC_RETURN_ALL_WORDS}|በ))\s*$",
        before,
        re.IGNORECASE,
    ):
        if (
            not re.match(rf"\s+{_LETTER}", after)
            or re.match(
                r"\s+(?:(?:for|of|towards?|back|off|from|on|and|or|to|in|"
                r"total|in\s+total|all\s+together|altogether|"
                r"for\s+all|for\s+both|each|apiece|per|unit\s+price|"
                r"today|tonight|yesterday|tomorrow|earlier|this|last|next)\b|"
                rf"(?:ብር|እና|እያንዳንዱ|በአንዱ|ለአንዱ|በጠቅላላ|ጠቅላላ|በአጠቃላይ|አጠቃላይ|"
                rf"ዛሬ|ትናንት|ትላንት|ገንዘብ|"
                rf"{_AMHARIC_SALE_VERBS}|{_AMHARIC_PURCHASE_VERBS}|"
                rf"{_AMHARIC_REPAYMENT_VERBS}|{_AMHARIC_EXPLICIT_RETURN_WORDS})(?![\u1200-\u137F]))",
                after,
                re.IGNORECASE,
            )
            is not None
        ):
            return True
    if re.match(
        rf"\s+(?:{_AMHARIC_REPAYMENT_VERBS}|{_AMHARIC_EXPLICIT_RETURN_WORDS})(?![\u1200-\u137F])",
        after,
    ):
        return True
    if (
        not has_prior_money
        and re.search(
            r"(?:\b(?:(?<!as\s)per\s+(?!the\b|our\b|a\b|an\b|this\b|that\b|my\b|your\b)[A-Za-z]+|"
            r"each(?:\s+one)?|apiece|in\s+total|all\s+together|altogether|total|"
            r"for\s+all\s+of\s+them|for\s+both\s+of\s+them)|"
            r"(?<![\u1200-\u137F])(?:እያንዳንዱ|በአንዱ|ለአንዱ|በጠቅላላ|ጠቅላላ))"
            r"(?:\s+(?:is|was|of))?\s*$",
            before,
            re.IGNORECASE,
        )
        and (
            not re.match(rf"\s+{_LETTER}", after)
            or re.match(rf"\s+{CURRENCY_RE.pattern}", after, re.IGNORECASE) is not None
        )
    ):
        return True
    if (
        re.search(r"\b(?:was|were|is)\s*$", before, re.IGNORECASE)
        and re.search(r"\b(?:cost|price|total|amount)\b", full_before or before, re.IGNORECASE)
        and not re.search(r"\b(?:quantity|qty)\s+(?:was|were|is)\s*$", before, re.IGNORECASE)
        and (
            not re.match(rf"\s+{_LETTER}", after)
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
    match = re.match(rf"\s+({_LETTER}+)", after)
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
        "of",
        "for",
        "to",
        "from",
        "towards",
        "toward",
        "back",
        "off",
        "and",
        "or",
        "the",
        "his",
        "her",
        "their",
        "my",
        "our",
        "all",
        "both",
        "together",
        "altogether",
        "credit",
        "tab",
        "debt",
        "balance",
        "remaining",
        "owed",
        "owes",
        "paid",
        "will",
        "customer",
        "client",
        "he",
        "she",
        "they",
        "today",
        "tonight",
        "yesterday",
        "tomorrow",
        "with",
        "less",
        "minus",
        "after",
        "discount",
        "refund",
        "refunded",
        "refunding",
        "return",
        "returned",
        "returning",
        "gave",
        "እና",
        "ለ",
        "ገንዘብ",
        "ተመለሰ",
        "ተመለሰች",
        "ተመለሱ",
        "ተመላሽ",
        "መለስኩ",
        "መለስኩለት",
        "መለስኩላት",
        "መለስኩላቸው",
        "መለስኩኝ",
        "መለስን",
        "እያንዳንዱ",
        "በአንዱ",
        "ለአንዱ",
        "በጠቅላላ",
        "ጠቅላላ",
        "በአጠቃላይ",
        "አጠቃላይ",
        "ዛሬ",
        "ትናንት",
        "ትላንት",
        "ትናንትና",
        "ትላንትና",
        "ሸጥኩ",
        "ሸጥኩኝ",
        "ሸጨ",
        "ሸጬ",
        "ሸጥን",
        "ገዛሁ",
        "ገዛሁኝ",
        "ገዛን",
        "ዱቤ",
        "በዱቤ",
        "ከፈለኝ",
        "ከፈለችኝ",
        "ከፈሉኝ",
        "መለሰ",
        "መለሰች",
        "መለሰልኝ",
        "መለሰችልኝ",
        "መለሱልኝ",
        "መለሱ",
        "በ",
    }:
        return
    if normalize_currency(word) is None:
        evidence.currency_unrecognized = True
        evidence.currency_surface = word


def _parse_number(surface: str) -> Decimal | None:
    return parse_number(surface)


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


def _is_sale_return(text: str, evidence: Evidence) -> bool:
    if _EN_CANCEL_UNDO_SALE_RE.search(text) is not None:
        return True
    if _EN_RETURN_VERB_RE.search(text) is not None:
        return True
    if _AMHARIC_CANCEL_SALE_RE.search(text) is not None:
        return True
    if _AMHARIC_EXPLICIT_RETURN_RE.search(text) is not None:
        return True
    if _AMHARIC_RETURN_MELESE_RE.search(text) is not None:
        return (
            evidence.quantity is not None
            or evidence.vague_quantity
            or _AMHARIC_CUSTOMER_WORD_RE.search(text) is not None
        )
    return False


def _extract_speech(text: str, evidence: Evidence) -> None:
    if _is_sale_return(text, evidence):
        evidence.speech = "sale_return"
    elif re.search(r"\b(owe|owes|owed)\b", text, re.IGNORECASE):
        evidence.speech = "customer_debt"
    elif inventory_polarity(text) is not None or _ADJUST_STOCK_RE.search(text) is not None:
        evidence.speech = "inventory_adjustment"
    elif (
        _REPAYMENT_RE.search(text) is not None
        or _DEBT_SETTLE_PAYMENT_RE.search(text) is not None
    ):
        evidence.speech = "debt_payment"
    elif re.search(r"\bon\s+credit\b", text, re.IGNORECASE):
        evidence.speech = "customer_debt"
    elif re.search(
        r"\b(?:bought|buy|buying|purchased|purchase)\b.+\bfrom\s+(?:me|us)\b|"
        r"\b(?:customer|client|buyer|lady|man|woman)\s+(?:bought|purchased)\b",
        text,
        re.IGNORECASE,
    ) or (
        _subject_customer(text) is not None
        and re.search(r"\b(?:bought|purchased)\b", text, re.IGNORECASE) is not None
    ):
        evidence.speech = "sale"
    elif re.search(
        r"\bgave\s+(?:me|us)\b|"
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
    elif (
        re.search(
            r"\b(bought|buy|buying|purchased|purchase|stock(?:ed|ing)?\s+in)\b",
            text,
            re.IGNORECASE,
        )
        or _AMHARIC_PURCHASE_VERB_RE.search(text) is not None
    ):
        evidence.speech = "purchase"
    elif (
        re.search(r"\b(sold|sell|selling|sale)\b", text, re.IGNORECASE)
        or _AMHARIC_SALE_VERB_RE.search(text) is not None
    ):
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
    trade = evidence.speech in {"sale", "purchase", "sale_return", "unknown"} or debt_with_qty
    if (
        evidence.speech in {"expense", "inventory_adjustment", "query", "debt_payment"}
        or not trade
        or evidence.negative_amount
        or (evidence.money is not None and evidence.money <= 0)
    ):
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
        and (evidence.quantity == 1 or evidence.single_pack_quantity)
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
    item_text = (
        mask_spans(text, [evidence.bare_money_span])
        if evidence.bare_money_span is not None
        else text
    )
    verbs = (
        r"sold|sell|selling|sale|took|bought|buy|buying|purchased|purchase|"
        r"stock(?:ed|ing)?\s+in"
    )
    amharic_verb = _AMHARIC_TRADE_VERB_RE.search(item_text)
    if amharic_verb is not None:
        item, unit, vague_item, is_container = _item_from_body_detail(
            item_text[: amharic_verb.start()]
        )
        if item is None and not vague_item:
            item, unit, vague_item, is_container = _item_from_body_detail(
                item_text[amharic_verb.end() :]
            )
    elif evidence.speech == "purchase":
        cost_match = _PURCHASE_COST_OF_RE.search(item_text)
        if cost_match is not None:
            item, unit, vague_item, is_container = _item_from_body_detail(
                cost_match.group("body")
            )
        else:
            item, unit, vague_item, is_container = _item_after_detail(item_text, verbs)
    else:
        cash_match = _CASH_TRANSFER_FOR_RE.search(item_text)
        if cash_match is not None:
            item, unit, vague_item, is_container = _item_from_body_detail(
                cash_match.group("body")
            )
        else:
            item, unit, vague_item, is_container = _item_after_detail(item_text, verbs)
    evidence.item = item
    evidence.unit = unit
    evidence.vague_item = vague_item or evidence.vague_item
    if (
        is_container
        and item
        and unit
        and evidence.quantity is not None
        and evidence.quantity > 0
    ):
        evidence.container_unit = unit
        evidence.container_quantity = evidence.quantity
    if evidence.speech == "sale":
        evidence.customer = (
            _named_party(text, "to")
            or _subject_customer(text)
            or _sold_indirect_customer(text)
            or evidence.credit_customer
        )
    else:
        evidence.supplier = _named_party(text, "from")


def _return_subject_customer(text: str) -> str | None:
    cleaned = _SURFACE_DATE_RE.sub(" ", text).strip(" ,.")
    match = re.match(
        rf"^\s*({_PARTY_TOKEN})\s+(?:just\s+|has\s+|had\s+)?"
        r"(?:returned|returns?|brought\s+back|brought)\b",
        cleaned,
        re.IGNORECASE,
    )
    if match is None:
        return None
    name = match.group(1)
    if name.lower() in _SUBJECT_STOP_NAMES or _parse_number(name) is not None:
        return None
    return name


def _extract_return(text: str, evidence: Evidence) -> None:
    item_text = (
        mask_spans(text, [evidence.bare_money_span])
        if evidence.bare_money_span is not None
        else text
    )
    cancel_match = _EN_CANCEL_UNDO_SALE_RE.search(item_text)
    if cancel_match is not None:
        evidence.return_ref_sale = True
        cust = _clean_credit_subject(cancel_match.groupdict().get("cust"))
        if cust:
            evidence.customer = cust
        raw_item = _clean_phrase(cancel_match.groupdict().get("item") or "")
        raw_item = re.sub(
            r"^(?:(?:the|my|our|that|this|last|latest|previous|recent)\s+)+",
            "",
            raw_item,
            flags=re.IGNORECASE,
        ).strip()
        if raw_item and raw_item.lower() not in {"last", "latest", "previous", "recent", "the"}:
            item, unit, vague_item = _item_from_body_with_unit(raw_item)
            evidence.item = item
            evidence.unit = unit
            evidence.vague_item = vague_item or evidence.vague_item
        return

    if _AMHARIC_CANCEL_SALE_RE.search(item_text) is not None:
        evidence.return_ref_sale = True
        return

    item: str | None = None
    unit: str | None = None
    vague_item = False
    customer: str | None = None

    refund_for = _REFUND_FOR_RE.search(item_text)
    am_return = _AMHARIC_RETURN_ANY_RE.search(item_text)
    if refund_for is not None:
        item, unit, vague_item = _item_from_body_with_unit(refund_for.group("body"))
        customer = _named_party(text, "to") or _named_party(text, "from")
    elif am_return is not None:
        am_for = _AMHARIC_REFUND_FOR_RE.search(item_text)
        if am_for is not None:
            item, unit, vague_item = _item_from_body_with_unit(am_for.group("body"))
        else:
            prefix = _clean_phrase(_SURFACE_DATE_RE.sub(" ", item_text[: am_return.start()]))
            lead_party = re.match(
                rf"^(?P<name>{_PARTY_TOKEN})\s+(?P<rest>{NUMBER_EXPR}\s+.+)$",
                prefix,
                re.IGNORECASE,
            )
            if lead_party is not None:
                cand_name = lead_party.group("name")
                if _parse_number(cand_name) is None:
                    customer = _clean_credit_subject(cand_name)
                    prefix = lead_party.group("rest")
            else:
                lead_stop = re.match(rf"^(?P<name>{_PARTY_TOKEN})\s+(?P<rest>.+)$", prefix)
                if (
                    lead_stop is not None
                    and lead_stop.group("name").lower() in _SUBJECT_STOP_NAMES
                ):
                    prefix = lead_stop.group("rest")
            item, unit, vague_item = _item_from_body_with_unit(prefix)
            if item is None and not vague_item:
                item, unit, vague_item = _item_from_body_with_unit(item_text[am_return.end() :])
    else:
        item, unit, vague_item = _item_after_with_unit(item_text, _EN_RETURN_ITEM_VERBS)
        customer = (
            _return_subject_customer(text)
            or _named_party(text, "to")
            or _named_party(text, "from")
        )

    evidence.item = item
    evidence.unit = unit
    evidence.vague_item = vague_item or evidence.vague_item
    if customer:
        evidence.customer = customer


def _extract_inventory(text: str, evidence: Evidence) -> None:
    if _ADJUST_STOCK_RE.search(text) is not None and inventory_polarity(text) is None:
        by_match = re.search(rf"\bby\s+(?P<qty>[+-]?{NUMBER_EXPR})\b", text, re.IGNORECASE)
        if by_match is not None:
            raw_qty = by_match.group("qty").strip()
            val = _parse_number(raw_qty.lstrip("+"))
            if val is not None and val.is_finite() and abs(val) <= MAX_QUANTITY:
                if raw_qty.startswith("-") and val > 0:
                    val = -val
                evidence.quantity = val
                evidence.quantity_surface = raw_qty
                evidence.zero_quantity = val == 0
                evidence.negative_quantity = val < 0
        item_match = (
            re.search(
                r"\badjust(?:ed|ing)?\s+(?:the\s+)?(?:stock|inventory)"
                r"(?:\s+(?:of|for))?\s+(?P<body>.+?)(?:\s+by\b|$)",
                text,
                re.IGNORECASE,
            )
            or re.search(
                r"\badjust(?:ed|ing)?\s+(?P<body>.+?)\s+(?:stock|inventory)(?:\s+by\b|$)",
                text,
                re.IGNORECASE,
            )
            or re.search(
                r"\b(?:stock|inventory)\s+adjust(?:ment)?"
                r"(?:\s+(?:of|for))?\s+(?P<body>.+?)(?:\s+by\b|$)",
                text,
                re.IGNORECASE,
            )
        )
        if item_match is not None:
            item, vague_item = _item_from_body(item_match.group("body"))
            evidence.item = item
            evidence.vague_item = vague_item or evidence.vague_item
        evidence.reason = "adjustment"
        return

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
        if evidence.quantity == 0:
            evidence.zero_quantity = True
            evidence.quantity = Decimal(0)
        else:
            sign = -1 if polarity == "loss" else 1
            evidence.quantity = evidence.quantity.copy_abs() * sign


def _extract_expense(text: str, evidence: Evidence) -> None:
    if evidence.money is None and len(evidence.numbers) == 1:
        evidence.money = evidence.numbers[0]
        if evidence.money_surface is None and evidence.quantity_surface is not None:
            evidence.money_surface = evidence.quantity_surface
        evidence.quantity = None
        evidence.quantity_surface = None
        evidence.zero_quantity = False
        if evidence.money < 0:
            evidence.negative_amount = True
    match = re.search(r"\b(?:on|for)\s+(.+)$", text, re.IGNORECASE)
    raw: str | None = match.group(1) if match is not None else None
    if raw is None:
        paid_match = re.search(
            r"\b(?:paid|pay|spent|spend|spending)\s+(?:the\s+|my\s+|our\s+)?(?P<body>.+)$",
            text,
            re.IGNORECASE,
        )
        if paid_match is not None:
            candidate = paid_match.group("body")
            before_num = re.split(
                rf"\s+(?:{_PREFIX_CUR_SYM}\s*)?{NUMBER_EXPR}",
                candidate,
                maxsplit=1,
            )[0]
            if before_num and not re.match(
                rf"^(?:{_PREFIX_CUR_SYM}\s*)?{NUMBER_EXPR}",
                before_num.strip(),
                re.IGNORECASE,
            ):
                raw = before_num
            else:
                after_num = re.sub(
                    rf"^\s*(?:{_PREFIX_CUR_SYM}\s*)?{NUMBER_RE.pattern}(?:\s*{CURRENCY_RE.pattern})?\s*",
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
        rf"\s+\b(?:for|at)\s+(?:{_PREFIX_CUR_SYM}\s*)?{NUMBER_EXPR}",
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


def _extract_debt_payment(text: str, evidence: Evidence) -> None:
    if evidence.money is None and len(evidence.numbers) == 1:
        evidence.money = evidence.numbers[0]
        if evidence.money < 0:
            evidence.negative_amount = True
    # Strip leading date tokens (e.g. "Yesterday Abebe paid me 400 birr").
    cleaned = _SURFACE_DATE_RE.sub(" ", text).strip(" ,.")
    customer = (
        _repayment_subject_customer(cleaned)
        or _named_party(cleaned, "from")
    )
    evidence.customer = customer


def _repayment_subject_customer(text: str) -> str | None:
    en_match = re.match(
        rf"^\s*(?:(?:the|a)\s+)?(?P<name>{_PARTY_TOKEN})\s+"
        r"(?:just\s+|has\s+|had\s+)?"
        r"(?:paid|repaid|repay|settled|settle)\b",
        text,
        re.IGNORECASE,
    )
    if en_match is not None:
        return _clean_credit_subject(en_match.group("name"))
    if _AMHARIC_REPAYMENT_RE.search(text) is not None:
        am_match = re.match(
            rf"^\s*(?P<name>{_PARTY_TOKEN})\s+(?={NUMBER_EXPR}|{_AMHARIC_REPAYMENT_VERBS})",
            text,
            re.IGNORECASE,
        )
        if am_match is not None:
            return _clean_credit_subject(am_match.group("name"))
    return None


def _sold_indirect_customer(text: str) -> str | None:
    match = re.search(
        rf"\bsold\s+(?P<name>{_PARTY_TOKEN})\s+(?={NUMBER_EXPR})",
        text,
        re.IGNORECASE,
    )
    if match is None:
        return None
    return _clean_credit_subject(match.group("name"))


def _extract_debt(text: str, evidence: Evidence) -> None:
    if evidence.money is None and len(evidence.numbers) == 1:
        evidence.money = evidence.numbers[0]
        if evidence.money < 0:
            evidence.negative_amount = True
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
    cleaned = _SURFACE_DATE_RE.sub(" ", text).strip(" ,.")
    match = re.match(
        rf"^\s*({_PARTY_TOKEN})\s+(?:took|bought|purchased|paid|gave)\b",
        cleaned,
        re.IGNORECASE,
    )
    if match is None:
        return None
    name = match.group(1)
    if name.lower() in _SUBJECT_STOP_NAMES or _parse_number(name) is not None:
        return None
    return name


def _item_after(text: str, verbs: str) -> tuple[str | None, bool]:
    item, _unit, vague, _is_container = _item_after_detail(text, verbs)
    return item, vague


def _item_after_with_unit(text: str, verbs: str) -> tuple[str | None, str | None, bool]:
    item, unit, vague, _is_container = _item_after_detail(text, verbs)
    return item, unit, vague


def _item_after_detail(text: str, verbs: str) -> tuple[str | None, str | None, bool, bool]:
    indirect = re.search(
        rf"\bsold\s+(?P<name>{_PARTY_TOKEN})\s+(?P<body>{NUMBER_EXPR}.*)$",
        text,
        re.IGNORECASE,
    )
    if indirect is not None and _clean_credit_subject(indirect.group("name")) is not None:
        return _item_from_body_detail(indirect.group("body"))
    match = re.search(rf"\b(?:{verbs})\s+(?P<body>.*)$", text, re.IGNORECASE)
    if match is None:
        return None, None, False, False
    return _item_from_body_detail(match.group("body"))


def _item_from_body(body: str) -> tuple[str | None, bool]:
    item, _unit, vague, _is_container = _item_from_body_detail(body)
    return item, vague


def _item_from_body_with_unit(body: str) -> tuple[str | None, str | None, bool]:
    item, unit, vague, _is_container = _item_from_body_detail(body)
    return item, unit, vague


def _item_from_body_detail(body: str) -> tuple[str | None, str | None, bool, bool]:
    body = re.split(r"(?:(?<!\d)[.,]|[.,](?!\d)|[!?;])", body, maxsplit=1)[0]
    for _ in range(3):
        stripped = _ITEM_FILLER_LEAD_RE.sub("", body.strip())
        if stripped == body.strip():
            break
        body = stripped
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
        return None, None, False, False
    if (
        UNIT_CUE_RE.match(body) is not None
        or TOTAL_RE.match(body) is not None
        or CURRENCY_RE.match(body) is not None
    ):
        return None, None, False, False
    if body.lower() in VAGUE_ITEMS:
        return None, None, True, False
    if _HALF_DOZEN_RE.fullmatch(body) is not None:
        return None, "dozen", False, False
    lead = _LEAD_RE.match(body)
    if lead is None:
        if NUMBER_RE.fullmatch(body) is not None:
            return None, None, False, False
        had_of = UNIT_OF_PREFIX_RE.match(body) is not None
        stripped_item, unit = strip_unit_from_item(body, after_quantity=False)
        if not stripped_item:
            return None, unit, False, False
        if stripped_item.lower() in VAGUE_ITEMS:
            return None, unit, True, False
        is_container = bool(
            unit in CONTAINER_UNITS and (had_of or unit in ETHIOPIC_CONTAINER_UNITS)
        )
        return stripped_item, unit, False, is_container
    rest = _clean_phrase(lead.group("rest"))
    rest = _strip_quantity_modifier(rest)
    if not rest:
        return None, None, False, False
    had_of = UNIT_OF_PREFIX_RE.match(rest) is not None
    rest_item, unit = strip_unit_from_item(rest, after_quantity=True)
    if not rest_item:
        return None, unit, False, False
    for _ in range(2):
        stripped = _ITEM_FILLER_LEAD_RE.sub("", rest_item)
        if stripped == rest_item:
            break
        rest_item = _clean_phrase(stripped)
    had_of2 = UNIT_OF_PREFIX_RE.match(rest_item) is not None
    rest_item, unit2 = strip_unit_from_item(rest_item, after_quantity=False)
    effective_unit = unit or unit2
    if not rest_item:
        return None, effective_unit, False, False
    if rest_item.lower() in VAGUE_ITEMS:
        return None, effective_unit, True, False
    is_container = bool(
        effective_unit in CONTAINER_UNITS
        and (had_of or had_of2 or effective_unit in ETHIOPIC_CONTAINER_UNITS)
    )
    return rest_item, effective_unit, False, is_container


def _named_party(text: str, preposition: str) -> str | None:
    match = re.search(rf"\b{preposition}\s+({_PARTY_TOKEN})", text, re.IGNORECASE)
    if match is None:
        return None
    name = match.group(1)
    if (
        name.lower() in _SUBJECT_STOP_NAMES | {"credit", "tab", "pay", "later"}
        or _parse_number(name) is not None
    ):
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
