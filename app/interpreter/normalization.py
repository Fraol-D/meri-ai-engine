"""Deterministic currency, date, and unit-price normalization."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone, tzinfo
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

MAX_AMOUNT = Decimal("1000000000000")
MAX_QUANTITY = Decimal("1000000000")

_CURRENCY = {
    "birr": "ETB",
    "br": "ETB",
    "etb": "ETB",
    "ethiopian birr": "ETB",
    "ብር": "ETB",
    "$": "USD",
    "us$": "USD",
    "usd": "USD",
    "dollar": "USD",
    "dollars": "USD",
    "us dollar": "USD",
    "us dollars": "USD",
    "ዶላር": "USD",
    "€": "EUR",
    "eur": "EUR",
    "euro": "EUR",
    "euros": "EUR",
    "ዩሮ": "EUR",
    "£": "GBP",
    "gbp": "GBP",
    "pound": "GBP",
    "pounds": "GBP",
    "ፓውንድ": "GBP",
    "kes": "KES",
    "kenyan shilling": "KES",
    "kenyan shillings": "KES",
    "ksh": "KES",
}

_MONTHS = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sept": 9,
    "sep": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}
_MONTH_NAMES = {
    1: "January",
    2: "February",
    3: "March",
    4: "April",
    5: "May",
    6: "June",
    7: "July",
    8: "August",
    9: "September",
    10: "October",
    11: "November",
    12: "December",
}
_MONTH_TOKEN = (
    r"january|jan\.?|february|feb\.?|march|mar\.?|april|apr\.?|may|"
    r"june|jun\.?|july|jul\.?|august|aug\.?|september|sept\.?|sep\.?|"
    r"october|oct\.?|november|nov\.?|december|dec\.?"
)

ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{1,2}-\d{1,2})\b")
SLASH_DATE_RE = re.compile(
    r"(?<!\d)(\d{1,2}/\d{1,2}/\d{4}|\d{4}/\d{1,2}/\d{1,2})(?!\d)"
)
MONTH_FIRST_RE = re.compile(
    rf"\b({_MONTH_TOKEN})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?\b",
    re.IGNORECASE,
)
DAY_FIRST_RE = re.compile(
    rf"(?<![\d.-])\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_TOKEN})(?:,?\s+(\d{{4}}))?\b",
    re.IGNORECASE,
)
_MODAL_MAY_FOLLOW_RE = re.compile(
    r"^\s+(?:be|have|not|also|want|need|come|go|get|take|give|make|sell|buy)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DateScanResult:
    """Result of scanning concrete calendar dates (valid or invalid) in text."""

    iso_date: str | None = None
    invalid: bool = False
    invalid_surface: str | None = None
    invalid_label: str | None = None
    spans: list[tuple[int, int]] = field(default_factory=list)


class ArithmeticSafetyError(ValueError):
    """Unit-price multiplication was not a safe total."""


def normalize_currency(surface: str | None) -> str | None:
    """Map a stated currency to an ISO code. Unknown text returns None."""
    if surface is None:
        return None
    key = re.sub(r"\s+", " ", surface).strip().lower()
    if not key:
        return None
    if key in _CURRENCY:
        return _CURRENCY[key]
    if re.fullmatch(r"[a-z]{3}", key):
        return key.upper()
    return None


def currency_display(surface: str, code: str) -> str:
    cleaned = re.sub(r"\s+", " ", surface).strip()
    if cleaned in {"$", "€", "£"} or cleaned.lower() == "us$":
        return code
    if code == "ETB" and cleaned.lower() != "etb":
        return cleaned.lower()
    if len(cleaned) == 3 and cleaned.isalpha() and cleaned.isascii():
        return cleaned.upper()
    return cleaned


def _addis_timezone() -> tzinfo:
    try:
        return ZoneInfo("Africa/Addis_Ababa")
    except ZoneInfoNotFoundError:
        return timezone(timedelta(hours=3), name="EAT")


def addis_now() -> datetime:
    """Return the current timezone-aware datetime in Africa/Addis_Ababa."""
    return datetime.now(_addis_timezone())


def addis_today() -> date:
    """Return today's calendar date in Africa/Addis_Ababa."""
    return addis_now().date()


def addis_yesterday_iso() -> str:
    """Return yesterday's calendar date (YYYY-MM-DD) in Africa/Addis_Ababa."""
    return (addis_today() - timedelta(days=1)).isoformat()


def apply_discount(
    gross: Decimal,
    *,
    percent: Decimal | None = None,
    fixed: Decimal | None = None,
) -> Decimal:
    """Apply an explicit percentage or fixed discount without ever producing <= 0."""
    if not gross.is_finite() or gross <= 0 or gross > MAX_AMOUNT:
        raise ArithmeticSafetyError("gross amount must be positive")
    if percent is not None:
        if not percent.is_finite() or percent <= 0 or percent >= Decimal("100"):
            raise ArithmeticSafetyError("discount percentage must be between 0 and 100")
        try:
            net = gross * (Decimal("100") - percent) / Decimal("100")
        except InvalidOperation as exc:
            raise ArithmeticSafetyError("discount calculation failed") from exc
    elif fixed is not None:
        if not fixed.is_finite() or fixed <= 0 or fixed >= gross:
            raise ArithmeticSafetyError("fixed discount must be positive and less than total")
        try:
            net = gross - fixed
        except InvalidOperation as exc:
            raise ArithmeticSafetyError("discount calculation failed") from exc
    else:
        return gross
    if not net.is_finite() or net <= 0 or net > MAX_AMOUNT:
        raise ArithmeticSafetyError("discounted total is not usable")
    exponent = net.as_tuple().exponent
    if isinstance(exponent, int) and exponent < -2:
        net = net.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return net


def convert_foreign_amount(foreign_amount: Decimal, rate: Decimal) -> Decimal:
    """Convert a foreign currency amount to ETB using Decimal ROUND_HALF_UP to 2 dp."""
    if not foreign_amount.is_finite() or not rate.is_finite():
        raise ArithmeticSafetyError("amount and exchange rate must be finite")
    if foreign_amount <= 0 or rate <= 0:
        raise ArithmeticSafetyError("amount and exchange rate must be positive")
    if foreign_amount > MAX_AMOUNT or rate > MAX_AMOUNT:
        raise ArithmeticSafetyError("value is too large")
    try:
        converted = (foreign_amount * rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    except InvalidOperation as exc:
        raise ArithmeticSafetyError("currency conversion failed") from exc
    if not converted.is_finite() or converted <= 0 or converted > MAX_AMOUNT:
        raise ArithmeticSafetyError("converted amount is not usable")
    return converted


def multiply_unit_price(quantity: Decimal, unit_price: Decimal) -> Decimal:
    """Convert an explicit unit price into one transaction total."""
    if not quantity.is_finite() or not unit_price.is_finite():
        raise ArithmeticSafetyError("quantity and unit price must be finite")
    if quantity <= 0 or unit_price <= 0:
        raise ArithmeticSafetyError("quantity and unit price must be positive")
    if abs(quantity) > MAX_QUANTITY or unit_price > MAX_AMOUNT:
        raise ArithmeticSafetyError("value is too large")
    try:
        product = quantity * unit_price
    except InvalidOperation as exc:
        raise ArithmeticSafetyError("multiplication failed") from exc
    if not product.is_finite() or product <= 0 or product > MAX_AMOUNT:
        raise ArithmeticSafetyError("total is not usable")
    exponent = product.as_tuple().exponent
    if isinstance(exponent, int) and exponent < -2:
        product = product.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return product


def to_json_number(value: Decimal) -> int | float:
    if not value.is_finite():
        raise ArithmeticSafetyError("number is not finite")
    integral = value.to_integral_value(rounding=ROUND_HALF_UP)
    if value == integral:
        return int(integral)
    return float(value)


def parse_iso_date(value: str) -> str | None:
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return None
    if parsed.isoformat() != value:
        return None
    return value


def _build_date(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def is_future_date(iso_date: str) -> bool:
    """Return True when iso_date is a valid ISO calendar date strictly after addis_today()."""
    parsed = parse_iso_date(iso_date)
    if parsed is None:
        return False
    return date.fromisoformat(parsed) > addis_today()


def _spans_overlap(span: tuple[int, int], existing: list[tuple[int, int]]) -> bool:
    start, end = span
    return any(start < ex_end and ex_start < end for ex_start, ex_end in existing)


def _parse_slash_date(raw: str) -> str | None:
    parts = raw.split("/")
    if len(parts) != 3:
        return None
    a, b, c = int(parts[0]), int(parts[1]), int(parts[2])
    if len(parts[0]) == 4:
        return _build_date(a, b, c)
    if a == 0 or b == 0:
        return None
    if 1 <= b <= 12:
        return _build_date(c, b, a)
    if 1 <= a <= 12:
        return _build_date(c, a, b)
    return None


def scan_concrete_dates(text: str) -> DateScanResult:
    """Scan concrete dates (ISO, slash, month-day, day-month) including invalid ones."""
    spans: list[tuple[int, int]] = []
    found: list[str] = []
    invalid = False
    invalid_surface: str | None = None
    invalid_label: str | None = None
    default_year = addis_today().year

    for match in ISO_DATE_RE.finditer(text):
        span = match.span()
        if _spans_overlap(span, spans):
            continue
        spans.append(span)
        raw = match.group(1)
        parts = raw.split("-")
        parsed = _build_date(int(parts[0]), int(parts[1]), int(parts[2]))
        if parsed is None:
            invalid = True
            if invalid_surface is None:
                invalid_surface = raw
                invalid_label = f'"{raw}"'
        else:
            found.append(parsed)

    for match in SLASH_DATE_RE.finditer(text):
        span = match.span()
        if _spans_overlap(span, spans):
            continue
        spans.append(span)
        raw = match.group(1)
        parsed = _parse_slash_date(raw)
        if parsed is None:
            invalid = True
            if invalid_surface is None:
                invalid_surface = raw
                invalid_label = f'"{raw}"'
        else:
            found.append(parsed)

    for match in MONTH_FIRST_RE.finditer(text):
        span = match.span()
        if _spans_overlap(span, spans):
            continue
        month_key = match.group(1).rstrip(".").lower()
        month = _MONTHS[month_key]
        day = int(match.group(2))
        year = int(match.group(3)) if match.group(3) else default_year
        spans.append(span)
        parsed = _build_date(year, month, day)
        if parsed is None:
            invalid = True
            if invalid_surface is None:
                invalid_surface = match.group(0)
                invalid_label = f"{_MONTH_NAMES[month]} {day}"
        else:
            found.append(parsed)

    for match in DAY_FIRST_RE.finditer(text):
        span = match.span()
        if _spans_overlap(span, spans):
            continue
        month_key = match.group(2).rstrip(".").lower()
        if (
            month_key == "may"
            and match.group(3) is None
            and _MODAL_MAY_FOLLOW_RE.match(text[match.end() :]) is not None
        ):
            continue
        month = _MONTHS[month_key]
        day = int(match.group(1))
        year = int(match.group(3)) if match.group(3) else default_year
        spans.append(span)
        parsed = _build_date(year, month, day)
        if parsed is None:
            invalid = True
            if invalid_surface is None:
                invalid_surface = match.group(0)
                invalid_label = f"{_MONTH_NAMES[month]} {day}"
        else:
            found.append(parsed)

    unique = list(dict.fromkeys(found))
    if invalid:
        return DateScanResult(
            iso_date=None,
            invalid=True,
            invalid_surface=invalid_surface,
            invalid_label=invalid_label,
            spans=spans,
        )
    if len(unique) > 1:
        return DateScanResult(iso_date=None, invalid=True, spans=spans)
    if len(unique) == 1:
        return DateScanResult(iso_date=unique[0], invalid=False, spans=spans)
    return DateScanResult(iso_date=None, invalid=False, spans=spans)


def find_concrete_dates(text: str) -> tuple[str | None, bool, list[tuple[int, int]]]:
    """Return one ISO date, whether the date text was invalid, and spans to mask.

    Relative phrases are not converted here.
    """
    result = scan_concrete_dates(text)
    return result.iso_date, result.invalid, result.spans


def strip_concrete_dates(text: str) -> str:
    """Remove concrete dates (and immediately preceding 'on'/'dated') from text."""
    spans = sorted(scan_concrete_dates(text).spans, key=lambda s: s[0], reverse=True)
    updated = text
    for start, end in spans:
        prefix = updated[:start]
        prep = re.search(r"\b(?:on|dated)\s+$", prefix, re.IGNORECASE)
        cut_start = prep.start() if prep is not None else start
        updated = updated[:cut_start] + " " + updated[end:]
    return re.sub(r"\s{2,}", " ", updated).strip()


def mask_spans(text: str, spans: list[tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in spans:
        for index in range(start, end):
            chars[index] = " "
    return "".join(chars)
