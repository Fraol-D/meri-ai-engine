"""Tests for Batch 4 (EO-8) edge cases:
1. Foreign currency parsing, explicit exchange-rate / ETB-equivalent conversion,
   no fabricated live FX rates, and multi-turn FX continuations.
2. Near-miss item typo detection (single-word & multi-word), false-positive guards,
   stock-query auto-rewrite / disambiguation, and event-level typo clarifications.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.interpreter.continuation import Continuation
from app.interpreter.normalization import (
    ArithmeticSafetyError,
    convert_foreign_amount,
    normalize_currency,
)
from app.interpreter.raw import Draft
from app.interpreter.service import interpret_text
from app.interpreter.units import (
    find_close_item_matches,
    find_stock_query_typo_matches,
    find_strong_typo_matches,
)
from app.main import app
from app.schemas.responses import CreateEventResult, EventData


def _run(
    text: str,
    *,
    language: str = "en",
    known_items: list[str] | None = None,
    recent_items: list[str] | None = None,
    known_items_total: int | None = None,
    continuation: Continuation | None = None,
    provider: Any = None,
) -> dict[str, Any]:
    result = interpret_text(
        text,
        language,
        provider=provider,
        continuation=continuation,
        known_items=known_items,
        recent_items=recent_items,
        known_items_total=known_items_total,
    )
    return result.model_dump(mode="json", exclude_none=True)


def _wrap_answer(
    original: str,
    clarification: dict[str, Any],
    answer: str,
) -> str:
    missing = ", ".join(clarification["missing_fields"])
    return (
        f"Original user statement: {original}\n"
        f"Clarification question: {clarification['question']}\n"
        f"Missing fields: {missing}\n"
        f"User clarification answer: {answer}\n"
        "Resolve the original request using the clarification answer."
    )


class _StubProvider:
    def __init__(self, draft: Draft) -> None:
        self.draft = draft
        self.calls: list[tuple[str, str]] = []

    def interpret(self, text: str, language: str) -> Draft:
        self.calls.append((text, language))
        return self.draft


# ---------------------------------------------------------------------------
# Section 1: Foreign currency normalization & safe conversion helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("surface", "expected"),
    [
        ("$", "USD"),
        ("US$", "USD"),
        ("USD", "USD"),
        ("dollar", "USD"),
        ("dollars", "USD"),
        ("US dollars", "USD"),
        ("ዶላር", "USD"),
        ("€", "EUR"),
        ("EUR", "EUR"),
        ("euro", "EUR"),
        ("euros", "EUR"),
        ("ዩሮ", "EUR"),
        ("£", "GBP"),
        ("GBP", "GBP"),
        ("pound", "GBP"),
        ("pounds", "GBP"),
        ("ፓውንድ", "GBP"),
        ("KES", "KES"),
        ("Kenyan shillings", "KES"),
        ("birr", "ETB"),
        ("ብር", "ETB"),
    ],
)
def test_normalize_currency_covers_symbols_words_and_amharic(
    surface: str, expected: str
) -> None:
    assert normalize_currency(surface) == expected


def test_convert_foreign_amount_rounding_and_safety() -> None:
    assert convert_foreign_amount(Decimal("50"), Decimal("120")) == Decimal("6000.00")
    assert convert_foreign_amount(Decimal("15.5"), Decimal("125.5")) == Decimal("1945.25")
    assert convert_foreign_amount(Decimal("10"), Decimal("1.005")) == Decimal("10.05")

    with pytest.raises(ArithmeticSafetyError):
        convert_foreign_amount(Decimal("50"), Decimal("0"))
    with pytest.raises(ArithmeticSafetyError):
        convert_foreign_amount(Decimal("50"), Decimal("-120"))
    with pytest.raises(ArithmeticSafetyError):
        convert_foreign_amount(Decimal("0"), Decimal("120"))


# ---------------------------------------------------------------------------
# Section 2: Foreign currency parsing & inline exchange-rate conversion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "sold 1 shirt for $50 at 120 birr per dollar",
        "sold 1 shirt for US$50 at 120 birr per dollar",
        "sold 1 shirt for 50$ at 120 birr per dollar",
        "sold 1 shirt for 50 USD at 120 ETB/USD",
        "sold 1 shirt for 50 dollars at 120 ETB/USD",
        "sold 1 shirt for $50, 1 USD = 120 ETB",
        "sold 1 shirt for $50 ($1 = 120 ETB)",
        "sold 1 shirt for $50 (120 ETB = 1 USD)",
        "sold 1 shirt for 50 USD rate 120",
        "sold 1 shirt for 50 dollars at exchange rate 120",
    ],
)
def test_usd_inline_formats_convert_to_etb(text: str) -> None:
    payload = _run(text)
    assert payload == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirt",
            "quantity": 1,
            "amount": 6000,
            "currency": "ETB",
            "original_amount": 50,
            "original_currency": "USD",
            "exchange_rate": 120,
        },
    }


@pytest.mark.parametrize(
    ("text", "expected_desc", "expected_amount", "orig_amt", "orig_cur", "rate"),
    [
        (
            "paid 15 euros for shipping at 130 birr per euro",
            "shipping",
            1950,
            15,
            "EUR",
            130,
        ),
        (
            "paid €15 for shipping at 130 birr per euro",
            "shipping",
            1950,
            15,
            "EUR",
            130,
        ),
        (
            "paid 15€ for shipping at 130 ETB/EUR",
            "shipping",
            1950,
            15,
            "EUR",
            130,
        ),
        (
            "paid 15 EUR for shipping at 130 birr per euro",
            "shipping",
            1950,
            15,
            "EUR",
            130,
        ),
        (
            "paid £20 for shipping at 150 ETB/GBP",
            "shipping",
            3000,
            20,
            "GBP",
            150,
        ),
        (
            "paid 20 GBP for shipping at 150 birr per pound",
            "shipping",
            3000,
            20,
            "GBP",
            150,
        ),
        (
            "paid 100 KES for delivery at 1.05 ETB/KES",
            "delivery",
            105,
            100,
            "KES",
            1.05,
        ),
    ],
)
def test_eur_gbp_kes_expenses_convert_with_inline_rate(
    text: str,
    expected_desc: str,
    expected_amount: int | float,
    orig_amt: int | float,
    orig_cur: str,
    rate: int | float,
) -> None:
    payload = _run(text)
    assert payload == {
        "type": "create_event",
        "event_type": "expense",
        "data": {
            "description": expected_desc,
            "amount": expected_amount,
            "currency": "ETB",
            "original_amount": orig_amt,
            "original_currency": orig_cur,
            "exchange_rate": rate,
        },
    }


def test_inline_fx_rate_never_misparsed_as_unit_price() -> None:
    # Explicit total with qty > 1 and "at 120 birr per dollar":
    # must produce 50 * 120 = 6000 ETB, NEVER 2 * 120 = 240 ETB!
    total_sale = _run("sold 2 shirts for $50 total at 120 birr per dollar")
    assert total_sale == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 6000,
            "currency": "ETB",
            "original_amount": 50,
            "original_currency": "USD",
            "exchange_rate": 120,
        },
    }

    # Explicit each with qty > 1: 2 * $50 = $100 -> 100 * 120 = 12000 ETB.
    each_sale = _run("sold 2 shirts for $50 each at 120 birr per dollar")
    assert each_sale == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 12000,
            "currency": "ETB",
            "original_amount": 100,
            "original_currency": "USD",
            "exchange_rate": 120,
        },
    }

    # Ambiguous scope with qty > 1 and inline FX rate:
    # asks amount_scope preserving USD (NEVER misparsing as 2 * 120 = 240 ETB),
    # and answering "Total" or "Each" keeps the inline rate and converts cleanly.
    orig = "sold 2 shirts for $50 at 120 birr per dollar"
    asked = _run(orig)
    assert asked["type"] == "clarification"
    assert asked["missing_fields"] == ["amount_scope"]
    assert asked["options"] == ["Total", "Each"]
    assert "50 USD" in asked["question"]

    resolved_total = _run(_wrap_answer(orig, asked, "Total"))
    assert resolved_total == total_sale

    resolved_each = _run(_wrap_answer(orig, asked, "Each"))
    assert resolved_each == each_sale


def test_inline_etb_equivalent_converts_cleanly() -> None:
    single = _run("sold 1 shirt for $50 (6000 ETB)")
    assert single == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirt",
            "quantity": 1,
            "amount": 6000,
            "currency": "ETB",
            "original_amount": 50,
            "original_currency": "USD",
        },
    }

    multi_total = _run("sold 2 shirts for $50 (6000 ETB) total")
    assert multi_total == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 6000,
            "currency": "ETB",
            "original_amount": 50,
            "original_currency": "USD",
        },
    }

    multi_each = _run("sold 2 shirts for $50 (6000 ETB) each")
    assert multi_each == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 12000,
            "currency": "ETB",
            "original_amount": 100,
            "original_currency": "USD",
        },
    }


def test_amharic_foreign_currency_inline_and_missing_rate() -> None:
    inline = _run("2 ሸሚዝ ሸጥኩ በ 50 ዶላር በጠቅላላ በ 120 ብር በዶላር", language="am")
    assert inline == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "ሸሚዝ",
            "quantity": 2,
            "amount": 6000,
            "currency": "ETB",
            "original_amount": 50,
            "original_currency": "USD",
            "exchange_rate": 120,
        },
    }

    inline_kw = _run("1 ሸሚዝ ሸጥኩ 50 ዶላር ምንዛሬ 120", language="am")
    assert inline_kw["type"] == "create_event"
    assert inline_kw["data"]["amount"] == 6000
    assert inline_kw["data"]["original_currency"] == "USD"
    assert inline_kw["data"]["exchange_rate"] == 120

    # EUR & GBP Amharic words ask for exchange rate without fabricating one.
    eur_ask = _run("1 ሸሚዝ ሸጥኩ 15 ዩሮ", language="am")
    assert eur_ask["type"] == "clarification"
    assert eur_ask["missing_fields"] == ["exchange_rate"]
    assert "15 EUR" in eur_ask["question"]

    gbp_ask = _run("1 ሸሚዝ ሸጥኩ 20 ፓውንድ", language="am")
    assert gbp_ask["type"] == "clarification"
    assert gbp_ask["missing_fields"] == ["exchange_rate"]
    assert "20 GBP" in gbp_ask["question"]

    # Amharic continuation replies: explicit rate and ETB total.
    eur_rate = _run(_wrap_answer("1 ሸሚዝ ሸጥኩ 15 ዩሮ", eur_ask, "130 ብር በዩሮ"), language="am")
    assert eur_rate["type"] == "create_event"
    assert eur_rate["data"]["amount"] == 1950
    assert eur_rate["data"]["currency"] == "ETB"
    assert eur_rate["data"]["original_amount"] == 15
    assert eur_rate["data"]["original_currency"] == "EUR"
    assert eur_rate["data"]["exchange_rate"] == 130

    gbp_total = _run(_wrap_answer("1 ሸሚዝ ሸጥኩ 20 ፓውንድ", gbp_ask, "3000 ብር"), language="am")
    assert gbp_total["type"] == "create_event"
    assert gbp_total["data"]["amount"] == 3000
    assert gbp_total["data"]["currency"] == "ETB"
    assert gbp_total["data"]["original_amount"] == 20
    assert gbp_total["data"]["original_currency"] == "GBP"


def test_fx_across_all_financial_events_plus_discount_and_credit() -> None:
    purchase = _run("bought 2 shirts for $50 total at 120 ETB/USD")
    assert purchase == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 6000,
            "currency": "ETB",
            "original_amount": 50,
            "original_currency": "USD",
            "exchange_rate": 120,
        },
    }

    sale_return = _run("customer returned 1 shirt for $50 at 120 ETB/USD")
    assert sale_return == {
        "type": "create_event",
        "event_type": "sale_return",
        "data": {
            "item": "shirt",
            "quantity": 1,
            "amount": 6000,
            "currency": "ETB",
            "original_amount": 50,
            "original_currency": "USD",
            "exchange_rate": 120,
        },
    }

    debt = _run("Abebe owes me $50 at 120 ETB/USD")
    assert debt == {
        "type": "create_event",
        "event_type": "customer_debt",
        "data": {
            "customer": "Abebe",
            "direction": "owed_to_business",
            "amount": 6000,
            "currency": "ETB",
            "original_amount": 50,
            "original_currency": "USD",
            "exchange_rate": 120,
        },
    }

    repay = _run("Abebe paid me $50 at 120 ETB/USD")
    assert repay == {
        "type": "create_event",
        "event_type": "debt_payment",
        "data": {
            "customer": "Abebe",
            "amount": 6000,
            "currency": "ETB",
            "original_amount": 50,
            "original_currency": "USD",
            "exchange_rate": 120,
        },
    }

    discounted = _run("sold 2 shirts for $50 each with 10% off at 120 ETB/USD")
    assert discounted == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 10800,
            "currency": "ETB",
            "original_amount": 90,
            "original_currency": "USD",
            "exchange_rate": 120,
        },
    }

    credit = _run(
        "sold 2 shirts to Abebe for $50 total, paid $20 and owes $30 at 120 ETB/USD"
    )
    assert credit == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 6000,
            "paid_amount": 2400,
            "customer": "Abebe",
            "currency": "ETB",
            "original_amount": 50,
            "original_currency": "USD",
            "exchange_rate": 120,
        },
    }


# ---------------------------------------------------------------------------
# Section 3: Foreign currency without rate, continuations & safety guards
# ---------------------------------------------------------------------------


def test_foreign_currency_without_rate_scope_first_then_fx_continuations() -> None:
    orig = "sold 2 shirts for $50"

    # Step 1: qty > 1 and scope ambiguous -> asks amount_scope first, preserving USD.
    step1 = _run(orig)
    assert step1["type"] == "clarification"
    assert step1["missing_fields"] == ["amount_scope"]
    assert step1["options"] == ["Total", "Each"]
    assert "50 USD" in step1["question"]

    # Step 2 (Total): asks exchange_rate for 50 USD (never leaks internal token).
    step2_total = _run(_wrap_answer(orig, step1, "Total"))
    assert step2_total["type"] == "clarification"
    assert step2_total["missing_fields"] == ["exchange_rate"]
    assert "50 USD" in step2_total["question"]
    assert "exchange_rate" not in step2_total["question"]

    # Step 2 (Each): asks exchange_rate for 100 USD.
    step2_each = _run(_wrap_answer(orig, step1, "Each"))
    assert step2_each["type"] == "clarification"
    assert step2_each["missing_fields"] == ["exchange_rate"]
    assert "100 USD" in step2_each["question"]

    # Step 3a: bare integer rate -> converts 50 USD at 120.
    bare_int = _run(_wrap_answer(orig, step2_total, "120"))
    assert bare_int == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 6000,
            "currency": "ETB",
            "original_amount": 50,
            "original_currency": "USD",
            "exchange_rate": 120,
        },
    }

    # Step 3b: bare decimal rate on the "Each" branch -> converts 100 USD at 125.5.
    bare_dec = _run(_wrap_answer(orig, step2_each, "125.5"))
    assert bare_dec == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 12550,
            "currency": "ETB",
            "original_amount": 100,
            "original_currency": "USD",
            "exchange_rate": 125.5,
        },
    }

    # Step 3c: explicit rate answers.
    for reply in ("120 birr per dollar", "1 USD = 120 ETB", "120 ETB/USD", "rate 120"):
        resolved = _run(_wrap_answer(orig, step2_total, reply))
        assert resolved == bare_int, f"Failed for reply={reply!r}"

    # Step 3d: explicit ETB total answers.
    for reply in ("6000 ETB", "6000 birr"):
        resolved = _run(_wrap_answer(orig, step2_total, reply))
        assert resolved == {
            "type": "create_event",
            "event_type": "sale",
            "data": {
                "item": "shirts",
                "quantity": 2,
                "amount": 6000,
                "currency": "ETB",
                "original_amount": 50,
                "original_currency": "USD",
            },
        }, f"Failed for reply={reply!r}"

    # Step 3e: non-positive rates are rejected and re-asked.
    for bad_reply in ("0", "-120", "0 birr per dollar", "-50 ETB"):
        rejected = _run(_wrap_answer(orig, step2_total, bad_reply))
        assert rejected["type"] == "clarification", f"Should reject {bad_reply!r}"
        assert rejected["missing_fields"] == ["exchange_rate"]
        assert "greater than zero" in rejected["question"].lower()


def test_invalid_inline_rates_and_mismatched_currency_rejected() -> None:
    for text in (
        "sold 1 shirt for $50 at 0 birr per dollar",
        "sold 1 shirt for $50 at -120 birr per dollar",
        "sold 1 shirt for $50 (0 ETB)",
    ):
        res = _run(text)
        assert res["type"] == "clarification"
        assert res["missing_fields"] == ["exchange_rate"]
        assert "greater than zero" in res["question"].lower()

    # Mismatched currency in rate (USD sale with EUR rate) -> asks for USD rate.
    mismatched = _run("sold 1 shirt for $50 at 130 birr per euro")
    assert mismatched["type"] == "clarification"
    assert mismatched["missing_fields"] == ["exchange_rate"]
    assert "50 USD" in mismatched["question"]


def test_llm_fabricated_exchange_rate_is_never_trusted() -> None:
    # Provider fabricates rate=135 even though 135 does NOT appear in the user text.
    fabricated = Draft(
        kind="event",
        event_type="sale",
        item="shirt",
        quantity=Decimal("1"),
        amount=Decimal("50"),
        currency="USD",
        exchange_rate=Decimal("135"),
    )
    res_fab = _run(
        "special order 1 shirt $50",
        provider=_StubProvider(fabricated),
    )
    assert res_fab["type"] == "clarification"
    assert res_fab["missing_fields"] == ["exchange_rate"]
    assert "50 USD" in res_fab["question"]

    # When the rate IS present in the user utterance, it is grounded and converted.
    grounded = Draft(
        kind="event",
        event_type="sale",
        item="shirt",
        quantity=Decimal("1"),
        amount=Decimal("50"),
        currency="USD",
        exchange_rate=Decimal("120"),
    )
    res_ok = _run(
        "special order 1 shirt $50 using 120",
        provider=_StubProvider(grounded),
    )
    assert res_ok == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirt",
            "quantity": 1,
            "amount": 6000,
            "currency": "ETB",
            "original_amount": 50,
            "original_currency": "USD",
            "exchange_rate": 120,
        },
    }


def test_event_data_fx_metadata_validation() -> None:
    valid = CreateEventResult(
        type="create_event",
        event_type="sale",
        data=EventData(
            item="shirts",
            quantity=2,
            amount=6000,
            currency="ETB",
            original_amount=50,
            original_currency="USD",
            exchange_rate=120,
        ),
    )
    assert valid.data.original_currency == "USD"

    with pytest.raises(ValidationError):
        CreateEventResult(
            type="create_event",
            event_type="sale",
            data=EventData(
                item="shirts",
                quantity=2,
                amount=6000,
                currency="ETB",
                original_amount=50,
                original_currency="BIRR",
                exchange_rate=120,
            ),
        )

    with pytest.raises(ValidationError):
        CreateEventResult(
            type="create_event",
            event_type="sale",
            data=EventData(
                item="shirts",
                quantity=2,
                amount=6000,
                currency="ETB",
                original_amount=50,
                original_currency="USD",
                exchange_rate=0,
            ),
        )

    with pytest.raises(ValidationError):
        CreateEventResult(
            type="create_event",
            event_type="sale",
            data=EventData(
                item="shirts",
                quantity=2,
                amount=6000,
                currency="ETB",
                original_amount=-10,
                original_currency="USD",
                exchange_rate=120,
            ),
        )


# ---------------------------------------------------------------------------
# Section 4: Near-miss item typos & false-positive guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_item", "candidates", "expected"),
    [
        ("shirst", ["shirts", "jeans"], ["shirts"]),
        ("shirst", ["shirts", "blue shirts", "red shirts"], ["shirts"]),
        ("coffe", ["coffee", "tea"], ["coffee"]),
        ("tshrit", ["t-shirt", "jeans"], ["t-shirt"]),
        ("blue shrt", ["blue shirts", "red shirts", "blue jeans"], ["blue shirts"]),
        ("blu shrt", ["blue shirts", "red shirts", "blue jeans"], ["blue shirts"]),
    ],
)
def test_close_item_matcher_catches_single_and_multiword_typos(
    raw_item: str,
    candidates: list[str],
    expected: list[str],
) -> None:
    assert find_close_item_matches(raw_item, candidates) == expected
    assert find_strong_typo_matches(raw_item, candidates) == expected
    assert find_stock_query_typo_matches(raw_item, candidates) == expected


@pytest.mark.parametrize(
    ("raw_item", "candidates"),
    [
        ("shorts", ["shirts", "jeans"]),
        ("hats", ["cats", "dogs"]),
        ("red shirts", ["blue shirts", "blue jeans"]),
        ("cups", ["caps", "bags"]),
        ("soup", ["soap", "salt"]),
        ("jackets", ["shirts", "jeans"]),
    ],
)
def test_close_item_matcher_guards_against_false_positives(
    raw_item: str,
    candidates: list[str],
) -> None:
    assert find_close_item_matches(raw_item, candidates) == []
    assert find_strong_typo_matches(raw_item, candidates) == []
    assert find_stock_query_typo_matches(raw_item, candidates) == []


@pytest.mark.parametrize(
    ("query", "known", "expected_query"),
    [
        ("how many shirst left?", ["shirts", "blue shirts"], "how many shirts left?"),
        ("how many coffe left?", ["coffee", "tea"], "how many coffee left?"),
        ("how many tshrit left?", ["t-shirt", "jeans"], "how many t-shirt left?"),
        (
            "how many blue shrt left?",
            ["blue shirts", "red shirts", "blue jeans"],
            "how many blue shirts left?",
        ),
        (
            "how many blu shrt left?",
            ["blue shirts", "red shirts", "blue jeans"],
            "how many blue shirts left?",
        ),
    ],
)
def test_stock_query_single_unambiguous_typo_rewrites_to_canonical_query(
    query: str,
    known: list[str],
    expected_query: str,
) -> None:
    res = _run(query, known_items=known, known_items_total=len(known))
    assert res == {"type": "query", "query": expected_query}


def test_stock_query_multiple_close_matches_clarifies_without_new_item_option() -> None:
    known = ["blue shirts", "red shirts"]
    orig = "how many shrt left?"

    clar = _run(orig, known_items=known, known_items_total=2)
    assert clar["type"] == "clarification"
    assert clar["missing_fields"] == ["item"]
    assert set(clar["options"]) == {"blue shirts", "red shirts"}
    assert all(not opt.startswith("New item:") for opt in clar["options"])

    resolved = _run(
        _wrap_answer(orig, clar, "blue shirts"),
        known_items=known,
        known_items_total=2,
    )
    assert resolved == {"type": "query", "query": "how many blue shirts left?"}

    # Amharic ambiguous stock typo clarification + continuation.
    clar_am = _run(orig, language="am", known_items=known, known_items_total=2)
    assert clar_am["type"] == "clarification"
    assert clar_am["missing_fields"] == ["item"]
    assert set(clar_am["options"]) == {"blue shirts", "red shirts"}
    assert "በክምችትዎ ውስጥ አልተገኘም" in clar_am["question"]

    resolved_am = _run(
        _wrap_answer(orig, clar_am, "red shirts"),
        language="am",
        known_items=known,
        known_items_total=2,
    )
    assert resolved_am == {"type": "query", "query": "how many red shirts left?"}


@pytest.mark.parametrize(
    ("query", "known"),
    [
        ("how many shorts left?", ["shirts", "jeans"]),
        ("how many hats left?", ["cats", "dogs"]),
        ("how many red shirts left?", ["blue shirts", "blue jeans"]),
        ("how many jackets left?", ["blue shirts", "blue jeans"]),
    ],
)
def test_stock_query_no_close_match_preserves_batch_2_unknown_stock_behavior(
    query: str,
    known: list[str],
) -> None:
    res = _run(query, known_items=known, known_items_total=len(known))
    assert res["type"] == "clarification"
    assert res["reply_kind"] == "info"
    assert res["missing_fields"] == ["item"]
    assert "options" not in res


@pytest.mark.parametrize(
    ("text", "expected_event", "raw_item", "canonical_item", "known"),
    [
        (
            "sold 2 shirst for 500 each",
            "sale",
            "shirst",
            "shirts",
            ["shirts", "blue shirts", "jeans"],
        ),
        (
            "sold 2 blue shrt for 500 each",
            "sale",
            "blue shrt",
            "blue shirts",
            ["blue shirts", "red shirts", "blue jeans"],
        ),
        (
            "bought 5 shirst for 300 each",
            "purchase",
            "shirst",
            "shirts",
            ["shirts", "jeans"],
        ),
        (
            "bought 5 blu shrt for 300 each",
            "purchase",
            "blu shrt",
            "blue shirts",
            ["blue shirts", "red shirts", "blue jeans"],
        ),
        (
            "customer returned 1 shirst for 500",
            "sale_return",
            "shirst",
            "shirts",
            ["shirts", "jeans"],
        ),
        (
            "customer returned 1 blue shrt for 500",
            "sale_return",
            "blue shrt",
            "blue shirts",
            ["blue shirts", "red shirts"],
        ),
        (
            "lost 2 shirst",
            "inventory_adjustment",
            "shirst",
            "shirts",
            ["shirts", "jeans"],
        ),
        (
            "lost 2 blu shrt",
            "inventory_adjustment",
            "blu shrt",
            "blue shirts",
            ["blue shirts", "red shirts"],
        ),
    ],
)
def test_events_clarify_near_miss_typos_and_resolve_both_options(
    text: str,
    expected_event: str,
    raw_item: str,
    canonical_item: str,
    known: list[str],
) -> None:
    clar = _run(text, known_items=known, known_items_total=len(known))
    assert clar["type"] == "clarification"
    assert clar["missing_fields"] == ["item"]
    assert clar["options"] == [canonical_item, f"New item: {raw_item}"]

    picked_existing = _run(
        _wrap_answer(text, clar, canonical_item),
        known_items=known,
        known_items_total=len(known),
    )
    assert picked_existing["type"] == "create_event"
    assert picked_existing["event_type"] == expected_event
    assert picked_existing["data"]["item"] == canonical_item

    picked_new = _run(
        _wrap_answer(text, clar, f"New item: {raw_item}"),
        known_items=known,
        known_items_total=len(known),
    )
    assert picked_new["type"] == "create_event"
    assert picked_new["event_type"] == expected_event
    assert picked_new["data"]["item"] == raw_item


def test_purchase_allows_genuinely_new_and_distinct_items_directly() -> None:
    for text, expected_item, known in (
        ("bought 5 jackets for 300 each", "jackets", ["shirts", "jeans"]),
        ("bought 5 shorts for 300 each", "shorts", ["shirts", "jeans"]),
        ("bought 5 hats for 200 each", "hats", ["cats", "dogs"]),
        ("bought 5 red shirts for 300 each", "red shirts", ["blue shirts", "blue jeans"]),
    ):
        res = _run(text, known_items=known, known_items_total=len(known))
        assert res["type"] == "create_event"
        assert res["event_type"] == "purchase"
        assert res["data"]["item"] == expected_item


def test_combined_foreign_currency_and_near_miss_typo_flow() -> None:
    orig = "sold 2 shirst for $50 total at 120 ETB/USD"
    clar = _run(orig, known_items=["shirts", "jeans"], known_items_total=2)
    assert clar["type"] == "clarification"
    assert clar["missing_fields"] == ["item"]
    assert clar["options"] == ["shirts", "New item: shirst"]

    resolved = _run(
        _wrap_answer(orig, clar, "shirts"),
        known_items=["shirts", "jeans"],
        known_items_total=2,
    )
    assert resolved == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 6000,
            "currency": "ETB",
            "original_amount": 50,
            "original_currency": "USD",
            "exchange_rate": 120,
        },
    }


# ---------------------------------------------------------------------------
# Section 5: HTTP /interpret endpoint contract for Batch 4
# ---------------------------------------------------------------------------


def test_http_endpoint_batch_4_contract() -> None:
    client = TestClient(app)

    # 1. Inline FX conversion via HTTP
    r1 = client.post(
        "/interpret",
        json={
            "text": "sold 2 shirts for $50 total at 120 birr per dollar",
            "language": "en",
            "context": {"known_items": ["shirts"], "known_items_total": 1},
        },
    )
    assert r1.status_code == 200
    assert r1.json() == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 6000,
            "currency": "ETB",
            "original_amount": 50,
            "original_currency": "USD",
            "exchange_rate": 120,
        },
    }

    # 2. Missing FX rate + continuation via HTTP
    r2 = client.post(
        "/interpret",
        json={"text": "paid €15 for shipping", "language": "en"},
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["type"] == "clarification"
    assert b2["missing_fields"] == ["exchange_rate"]

    r2_ans = client.post(
        "/interpret",
        json={
            "text": "130",
            "language": "en",
            "context": {
                "original_text": "paid €15 for shipping",
                "previous_result": b2,
            },
        },
    )
    assert r2_ans.status_code == 200
    assert r2_ans.json() == {
        "type": "create_event",
        "event_type": "expense",
        "data": {
            "description": "shipping",
            "amount": 1950,
            "currency": "ETB",
            "original_amount": 15,
            "original_currency": "EUR",
            "exchange_rate": 130,
        },
    }

    # 3. Stock-query near-miss typo auto-rewrite via HTTP
    r3 = client.post(
        "/interpret",
        json={
            "text": "how many blue shrt left?",
            "language": "en",
            "context": {
                "known_items": ["blue shirts", "red shirts", "blue jeans"],
                "known_items_total": 3,
            },
        },
    )
    assert r3.status_code == 200
    assert r3.json() == {"type": "query", "query": "how many blue shirts left?"}

    # 4. Purchase near-miss typo clarifies while genuinely new item succeeds directly
    r4 = client.post(
        "/interpret",
        json={
            "text": "bought 5 shirst for 300 each",
            "language": "en",
            "context": {"known_items": ["shirts", "jeans"], "known_items_total": 2},
        },
    )
    assert r4.status_code == 200
    b4 = r4.json()
    assert b4["type"] == "clarification"
    assert b4["missing_fields"] == ["item"]
    assert b4["options"] == ["shirts", "New item: shirst"]

    r5 = client.post(
        "/interpret",
        json={
            "text": "bought 5 jackets for 300 each",
            "language": "en",
            "context": {"known_items": ["shirts", "jeans"], "known_items_total": 2},
        },
    )
    assert r5.status_code == 200
    assert r5.json() == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {
            "item": "jackets",
            "quantity": 5,
            "amount": 1500,
            "currency": "ETB",
        },
    }
