"""Numeric literal, k-shorthand, English compound word, and Amharic number parsing."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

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

AMHARIC_NUMBERS: dict[str, int] = {
    "ዜሮ": 0,
    "አንድ": 1,
    "ሁለት": 2,
    "ሶስት": 3,
    "ሦስት": 3,
    "አራት": 4,
    "አምስት": 5,
    "ስድስት": 6,
    "ሰባት": 7,
    "ስምንት": 8,
    "ዘጠኝ": 9,
    "አስር": 10,
    "አሥር": 10,
    "አስራ": 10,
    "አሥራ": 10,
    "ሃያ": 20,
    "ሀያ": 20,
    "ሰላሳ": 30,
    "ሠላሳ": 30,
    "አርባ": 40,
    "ሃምሳ": 50,
    "ሀምሳ": 50,
    "ስልሳ": 60,
    "ሥልሳ": 60,
    "ሰባ": 70,
    "ሰማንያ": 80,
    "ዘጠና": 90,
}

_SCALE_WORDS: dict[str, int] = {
    "hundred": 100,
    "thousand": 1000,
    "million": 1_000_000,
    "መቶ": 100,
    "ሺ": 1000,
    "ሺህ": 1000,
}

_ALL_SMALL_WORDS: dict[str, int] = {**WORD_NUMBERS, **AMHARIC_NUMBERS}

_WORD_CHAR = r"A-Za-z0-9_\u1200-\u137F"
_DIGIT_CORE = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_DIGIT_SUFFIX = (
    rf"(?:[kK](?![A-Za-z])|"
    rf"\s+(?:million|thousand|hundred|ሺህ|ሺ|መቶ)(?![{_WORD_CHAR}]))?"
)
_BEFORE_DIGIT_OK = rf"(?:(?<![{_WORD_CHAR}-])|(?<=\sበ)|(?<=^በ))"
_BEFORE_SIGNED_NEG_OK = rf"(?:(?<![{_WORD_CHAR}])|(?<=\sበ)|(?<=^በ))"
_SIGNED_DIGIT_EXPR = (
    rf"(?:{_BEFORE_SIGNED_NEG_OK}-{_DIGIT_CORE}{_DIGIT_SUFFIX}(?![A-Za-z0-9_])|"
    rf"{_BEFORE_DIGIT_OK}{_DIGIT_CORE}{_DIGIT_SUFFIX}(?![A-Za-z0-9_]))"
)
_UNSIGNED_DIGIT_EXPR = (
    rf"{_BEFORE_DIGIT_OK}{_DIGIT_CORE}{_DIGIT_SUFFIX}(?![A-Za-z0-9_])"
)

_EN_UNIT = r"(?:zero|one|two|three|four|five|six|seven|eight|nine)"
_EN_TEEN = (
    r"(?:ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)"
)
_EN_TEN = r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
_EN_UNDER_100 = rf"(?:{_EN_TEN}(?:[\s-]+{_EN_UNIT})?|{_EN_TEEN}|{_EN_UNIT})"
_EN_HUNDRED_PART = rf"(?:(?:a|{_EN_UNDER_100})\s+hundred(?:\s+(?:and\s+)?{_EN_UNDER_100})?)"
_EN_UNDER_1000 = rf"(?:{_EN_HUNDRED_PART}|{_EN_UNDER_100})"
_EN_MILLION_PART = rf"(?:a|{_EN_UNDER_1000})\s+million"
_EN_THOUSAND_PART = rf"(?:a|{_EN_UNDER_1000})\s+thousand"
_EN_COMPOUND = (
    rf"(?:{_EN_MILLION_PART}"
    rf"(?:\s+(?:and\s+)?{_EN_THOUSAND_PART})?"
    rf"(?:\s+(?:and\s+)?{_EN_UNDER_1000})?|"
    rf"{_EN_THOUSAND_PART}(?:\s+(?:and\s+)?{_EN_UNDER_1000})?|"
    rf"{_EN_UNDER_1000})"
)
_EN_WORD_EXPR = rf"(?<![{_WORD_CHAR}-]){_EN_COMPOUND}(?![{_WORD_CHAR}])"

_AM_UNIT = r"(?:አንድ|ሁለት|ሶስት|ሦስት|አራት|አምስት|ስድስት|ሰባት|ስምንት|ዘጠኝ)"
_AM_TEN_EXACT = r"(?:አስር|አሥር)"
_AM_TEEN = rf"(?:(?:አስራ|አሥራ)\s+{_AM_UNIT})"
_AM_TENS = r"(?:ሃያ|ሀያ|ሰላሳ|ሠላሳ|አርባ|ሃምሳ|ሀምሳ|ስልሳ|ሥልሳ|ሰባ|ሰማንያ|ዘጠና)"
_AM_UNDER_100 = rf"(?:{_AM_TENS}(?:\s+{_AM_UNIT})?|{_AM_TEEN}|{_AM_TEN_EXACT}|{_AM_UNIT})"
_AM_HUNDRED_PART = rf"(?:(?:{_AM_UNDER_100}\s+)?መቶ(?:\s+{_AM_UNDER_100})?)"
_AM_UNDER_1000 = rf"(?:{_AM_HUNDRED_PART}|{_AM_UNDER_100})"
_AM_THOUSAND_PART = rf"(?:(?:{_AM_UNDER_1000}\s+)?(?:ሺህ|ሺ))"
_AM_COMPOUND = rf"(?:{_AM_THOUSAND_PART}(?:\s+{_AM_UNDER_1000})?|{_AM_UNDER_1000}|ዜሮ)"
_AM_WORD_EXPR = rf"(?<![{_WORD_CHAR}]){_AM_COMPOUND}(?![{_WORD_CHAR}])"

NUMBER_EXPR = rf"(?:{_SIGNED_DIGIT_EXPR}|{_EN_WORD_EXPR}|{_AM_WORD_EXPR})"
UNSIGNED_NUMBER_EXPR = rf"(?:{_UNSIGNED_DIGIT_EXPR}|{_EN_WORD_EXPR}|{_AM_WORD_EXPR})"
NUMBER_RE = re.compile(rf"({NUMBER_EXPR})", re.IGNORECASE)

_DIGIT_K_RE = re.compile(r"^(-?\d+(?:\.\d+)?)k$", re.IGNORECASE)
_DIGIT_SCALE_RE = re.compile(
    r"^(-?\d+(?:\.\d+)?)\s+(million|thousand|hundred|ሺህ|ሺ|መቶ)$",
    re.IGNORECASE,
)


def parse_number(surface: str) -> Decimal | None:
    """Parse digits, k-shorthand, compound English number words, or Amharic number words."""
    token = re.sub(r"\s+", " ", surface.strip()).replace(",", "")
    if not token:
        return None
    lowered = token.lower()

    k_match = _DIGIT_K_RE.fullmatch(lowered)
    if k_match is not None:
        return _safe_decimal(k_match.group(1), multiplier=1000)

    scale_match = _DIGIT_SCALE_RE.fullmatch(lowered)
    if scale_match is not None:
        scale = _SCALE_WORDS.get(scale_match.group(2).lower())
        if scale is None:
            return None
        return _safe_decimal(scale_match.group(1), multiplier=scale)

    if lowered in _ALL_SMALL_WORDS:
        return Decimal(_ALL_SMALL_WORDS[lowered])

    direct = _safe_decimal(lowered)
    if direct is not None:
        return direct

    return _parse_word_number(lowered)


def _safe_decimal(raw: str, *, multiplier: int = 1) -> Decimal | None:
    try:
        value = Decimal(raw)
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    result = value * Decimal(multiplier)
    if not result.is_finite():
        return None
    return result


def _parse_word_number(lowered: str) -> Decimal | None:
    sign = 1
    body = lowered
    if body.startswith("-"):
        sign = -1
        body = body[1:].strip()
    parts = [part for part in re.split(r"[\s-]+", body) if part]
    if not parts:
        return None
    total = 0
    current = 0
    seen_value = False
    for index, part in enumerate(parts):
        if part == "and":
            if not seen_value or index == len(parts) - 1:
                return None
            continue
        if part == "a":
            if index + 1 >= len(parts) or parts[index + 1] not in _SCALE_WORDS:
                return None
            current = 1
            seen_value = True
            continue
        if part in _ALL_SMALL_WORDS:
            current += _ALL_SMALL_WORDS[part]
            seen_value = True
            continue
        if part in _SCALE_WORDS:
            scale = _SCALE_WORDS[part]
            if scale == 100:
                current = (current or 1) * 100
            else:
                total += (current or 1) * scale
                current = 0
            seen_value = True
            continue
        return None
    if not seen_value:
        return None
    return Decimal((total + current) * sign)
