"""Currency, dates, debt direction, and unit-price arithmetic."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from app.interpreter.normalization import (
    ArithmeticSafetyError,
    multiply_unit_price,
    normalize_currency,
    to_json_number,
)
from app.interpreter.service import interpret_text


def _dump(text: str) -> dict:
    return interpret_text(text, "en").model_dump(mode="json", exclude_none=True)


def test_currency_codes() -> None:
    assert normalize_currency("birr") == "ETB"
    assert normalize_currency("ETB") == "ETB"
    assert normalize_currency("Ethiopian birr") == "ETB"
    assert normalize_currency("USD") == "USD"
    assert normalize_currency("dollars") == "USD"
    assert normalize_currency(None) is None


def test_birr_is_never_returned_as_birr() -> None:
    payload = _dump("I sold five shirts for 900 Ethiopian birr total.")
    assert payload["data"]["currency"] == "ETB"
    assert "BIRR" not in str(payload).upper() or payload["data"]["currency"] == "ETB"
    assert payload["data"]["currency"] != "BIRR"


def test_missing_currency_defaults_to_etb() -> None:
    payload = _dump("I sold five shirts for 900 total.")
    assert payload["data"]["currency"] == "ETB"
    assert payload["data"]["amount"] == 900


def test_other_currency_is_preserved() -> None:
    # Foreign currency without an exchange rate asks for a rate instead of fabricating one.
    asked = _dump("I sold five shirts for 10 USD total.")
    assert asked["type"] == "clarification"
    assert asked["missing_fields"] == ["exchange_rate"]
    assert "10 USD" in asked["question"]

    # With an explicit rate, converts to ETB while preserving original currency metadata.
    converted = _dump("I sold five shirts for 10 USD total at 120 birr per dollar.")
    assert converted["data"]["currency"] == "ETB"
    assert converted["data"]["amount"] == 1200
    assert converted["data"]["original_currency"] == "USD"
    assert converted["data"]["original_amount"] == 10
    assert converted["data"]["exchange_rate"] == 120


def test_unit_price_multiplication_uses_exact_decimals() -> None:
    assert multiply_unit_price(Decimal(5), Decimal(900)) == Decimal(4500)
    assert multiply_unit_price(Decimal(20), Decimal(250)) == Decimal(5000)
    assert to_json_number(Decimal("4500")) == 4500
    assert isinstance(to_json_number(Decimal("4500")), int)


def test_unsafe_multiplication_is_rejected() -> None:
    with pytest.raises(ArithmeticSafetyError):
        multiply_unit_price(Decimal(0), Decimal(10))
    with pytest.raises(ArithmeticSafetyError):
        multiply_unit_price(Decimal(-2), Decimal(10))


def test_concrete_date_is_preserved() -> None:
    payload = _dump("I sold five shirts for 900 birr total on 2026-01-15.")
    assert payload["data"]["date"] == "2026-01-15"
    assert payload["data"]["amount"] == 900


def test_month_name_date_is_normalized() -> None:
    payload = _dump("I sold five shirts for 900 birr total on January 5, 2026.")
    assert payload["data"]["date"] == "2026-01-05"


def test_relative_date_is_not_turned_into_today() -> None:
    payload = _dump("I sold five shirts for 900 birr total two days ago.")
    assert payload["type"] == "clarification"
    assert "date" in payload["missing_fields"]
    assert date.today().isoformat() not in payload["question"]
    assert "data" not in payload


def test_today_asks_for_the_amount_only() -> None:
    payload = _dump("I sold 30 shoes today.")
    assert payload["type"] == "clarification"
    assert payload["missing_fields"] == ["amount"]
    assert "date" not in payload["question"]
    assert "YYYY-MM-DD" not in payload["question"]
    assert date.today().isoformat() not in str(payload)


def test_tonight_is_not_a_missing_date() -> None:
    payload = _dump("I bought 20 shirts tonight.")
    assert payload["type"] == "clarification"
    assert payload["missing_fields"] == ["amount"]
    assert "date" not in payload["missing_fields"]


def test_expense_today_omits_the_date() -> None:
    bare = _dump("I spent 500 birr today.")
    assert bare["type"] == "clarification"
    assert bare["missing_fields"] == ["description"]
    assert "date" not in bare["missing_fields"]

    payload = _dump("I spent 500 birr on transport today.")
    assert payload["type"] == "create_event"
    assert payload["event_type"] == "expense"
    assert payload["data"]["amount"] == 500
    assert payload["data"]["description"] == "transport"
    assert "date" not in payload["data"]
    assert "today" not in str(payload["data"]).lower()


def test_purchase_each_today_is_the_line_total() -> None:
    payload = _dump("I bought 30 shirts for 1000 birr each today.")
    assert payload == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {
            "item": "shirts",
            "quantity": 30,
            "amount": 30000,
            "currency": "ETB",
        },
    }


def test_explicit_iso_date_is_kept_with_the_line_total() -> None:
    payload = _dump("I sold 30 shoes for 3000 birr each on 2026-11-06.")
    assert payload["type"] == "create_event"
    assert payload["data"]["amount"] == 90000
    assert payload["data"]["quantity"] == 30
    assert payload["data"]["date"] == "2026-11-06"


def test_explicit_month_name_date_is_kept_with_the_line_total() -> None:
    payload = _dump("I bought 30 shirts for 1000 birr each on November 6, 2026.")
    assert payload["type"] == "create_event"
    assert payload["data"]["amount"] == 30000
    assert payload["data"]["date"] == "2026-11-06"


def test_concrete_date_wins_over_today() -> None:
    sale = _dump("I sold 30 shoes today, on 2026-11-06, for 3000 birr each.")
    assert sale["type"] == "create_event"
    assert sale["data"]["item"] == "shoes"
    assert sale["data"]["quantity"] == 30
    assert sale["data"]["amount"] == 90000
    assert sale["data"]["date"] == "2026-11-06"

    purchase = _dump("I bought 30 shirts today, November 6, 2026, for 1000 birr each.")
    assert purchase["type"] == "create_event"
    assert purchase["data"]["amount"] == 30000
    assert purchase["data"]["date"] == "2026-11-06"


def test_concrete_date_wins_over_an_unresolved_relative_date() -> None:
    payload = _dump("I sold five shirts for 900 birr total yesterday on 2026-11-06.")
    assert payload["type"] == "create_event"
    assert payload["data"]["amount"] == 900
    assert payload["data"]["date"] == "2026-11-06"
    assert "yesterday" not in str(payload["data"])


def test_unclear_debt_direction_is_not_guessed() -> None:
    payload = _dump("John owes 500 birr.")
    assert payload["type"] == "clarification"
    assert payload["missing_fields"] == ["direction"]
    assert "owed_" not in payload["question"]


def test_explicit_total_without_quantity_does_not_invent_one() -> None:
    payload = _dump("I sold shirts for 900 birr total.")
    assert payload["missing_fields"] == ["quantity"]
    assert "data" not in payload


def test_explicit_unit_price_without_quantity_does_not_invent_one() -> None:
    payload = _dump("I sold shirts for 900 birr each.")
    assert payload["missing_fields"] == ["quantity"]
    assert "4500" not in str(payload)
    assert "data" not in payload


def test_lost_some_shirts_has_no_quantity() -> None:
    payload = _dump("I lost some shirts.")
    assert payload["type"] == "clarification"
    assert payload["missing_fields"] == ["quantity"]
    assert not any(character.isdigit() for character in payload["question"])
