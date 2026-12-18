"""Regression tests for varied Ethiopian small-business phrasings and targeted clarifications."""

from __future__ import annotations

from decimal import Decimal

import pytest

from app.interpreter.continuation import Continuation
from app.interpreter.raw import Draft
from app.interpreter.service import interpret_text
from app.llm.errors import ProviderUnavailable


def _interpret(
    text: str,
    *,
    continuation: Continuation | None = None,
    provider=None,
) -> dict:
    return interpret_text(text, "en", provider, continuation).model_dump(
        mode="json",
        exclude_none=True,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "a customer took 4 pairs of sandals and paid 2,000 birr altogether",
            {
                "type": "create_event",
                "event_type": "sale",
                "data": {
                    "item": "sandals",
                    "quantity": 4,
                    "amount": 2000,
                    "currency": "ETB",
                },
            },
        ),
        (
            "someone bought 3 jars of honey from me for 4,500 birr in total",
            {
                "type": "create_event",
                "event_type": "sale",
                "data": {
                    "item": "jars of honey",
                    "quantity": 3,
                    "amount": 4500,
                    "currency": "ETB",
                },
            },
        ),
        (
            "sold two dresses, 1,200 birr each",
            {
                "type": "create_event",
                "event_type": "sale",
                "data": {
                    "item": "dresses",
                    "quantity": 2,
                    "amount": 2400,
                    "currency": "ETB",
                },
            },
        ),
        (
            "a lady gave me 600 birr for 3 kilos of coffee",
            {
                "type": "create_event",
                "event_type": "sale",
                "data": {
                    "item": "coffee",
                    "quantity": 3,
                    "amount": 600,
                    "currency": "ETB",
                },
            },
        ),
        (
            "customer paid 900 br for 3 scarves",
            {
                "type": "create_event",
                "event_type": "sale",
                "data": {
                    "item": "scarves",
                    "quantity": 3,
                    "amount": 900,
                    "currency": "ETB",
                },
            },
        ),
        (
            "customer paid 900 Br for 3 scarves",
            {
                "type": "create_event",
                "event_type": "sale",
                "data": {
                    "item": "scarves",
                    "quantity": 3,
                    "amount": 900,
                    "currency": "ETB",
                },
            },
        ),
        (
            "I paid 15,000 birr for rent",
            {
                "type": "create_event",
                "event_type": "expense",
                "data": {
                    "description": "rent",
                    "amount": 15000,
                    "currency": "ETB",
                },
            },
        ),
        (
            "bought 50 kg of sugar for 6,000 birr in total",
            {
                "type": "create_event",
                "event_type": "purchase",
                "data": {
                    "item": "sugar",
                    "quantity": 50,
                    "amount": 6000,
                    "currency": "ETB",
                },
            },
        ),
        (
            "paid the electricity bill 850 birr",
            {
                "type": "create_event",
                "event_type": "expense",
                "data": {
                    "description": "electricity bill",
                    "amount": 850,
                    "currency": "ETB",
                },
            },
        ),
        (
            "Abebe took 5 sodas on credit for 150 birr total",
            {
                "type": "create_event",
                "event_type": "sale",
                "data": {
                    "item": "sodas",
                    "quantity": 5,
                    "amount": 150,
                    "currency": "ETB",
                    "customer": "Abebe",
                    "paid_amount": 0,
                },
            },
        ),
        (
            "sold 10 pens at 20 birr each",
            {
                "type": "create_event",
                "event_type": "sale",
                "data": {
                    "item": "pens",
                    "quantity": 10,
                    "amount": 200,
                    "currency": "ETB",
                },
            },
        ),
        (
            "I spent 300 birr on transport",
            {
                "type": "create_event",
                "event_type": "expense",
                "data": {
                    "description": "transport",
                    "amount": 300,
                    "currency": "ETB",
                },
            },
        ),
        (
            "got 2,500 birr for 5 shirts",
            {
                "type": "create_event",
                "event_type": "sale",
                "data": {
                    "item": "shirts",
                    "quantity": 5,
                    "amount": 2500,
                    "currency": "ETB",
                },
            },
        ),
        (
            "a customer took 2 pairs of shoes, 1,800 birr for both",
            {
                "type": "create_event",
                "event_type": "sale",
                "data": {
                    "item": "shoes",
                    "quantity": 2,
                    "amount": 1800,
                    "currency": "ETB",
                },
            },
        ),
        (
            "someone purchased 2 pairs of sandals from me for 1,000 br for all",
            {
                "type": "create_event",
                "event_type": "sale",
                "data": {
                    "item": "sandals",
                    "quantity": 2,
                    "amount": 1000,
                    "currency": "ETB",
                },
            },
        ),
    ],
)
def test_ethiopian_small_business_phrasings(text: str, expected: dict) -> None:
    assert _interpret(text) == expected


def test_bought_from_me_without_scope_asks_scope_and_resolves() -> None:
    original = "someone bought 3 jars of honey from me for 4,500 birr"
    turn1 = _interpret(original)
    assert turn1["type"] == "clarification"
    assert turn1["missing_fields"] == ["amount_scope"]
    assert turn1["options"] == ["Total", "Each"]
    assert "4,500 birr" in turn1["question"]
    assert "jars of honey" in turn1["question"]
    assert "per jar of honey" in turn1["question"]

    total_res = _interpret(
        "total",
        continuation=Continuation(original_text=original, missing_fields=("amount_scope",)),
    )
    assert total_res == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "jars of honey",
            "quantity": 3,
            "amount": 4500,
            "currency": "ETB",
        },
    }

    each_res = _interpret(
        "each",
        continuation=Continuation(original_text=original, missing_fields=("amount_scope",)),
    )
    assert each_res == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "jars of honey",
            "quantity": 3,
            "amount": 13500,
            "currency": "ETB",
        },
    }


def test_credit_sale_without_scope_asks_scope_never_guesses() -> None:
    original = "Abebe took 5 sodas on credit for 150 birr"
    turn1 = _interpret(original)
    assert turn1["type"] == "clarification"
    assert turn1["missing_fields"] == ["amount_scope"]
    assert turn1["options"] == ["Total", "Each"]
    assert "150 birr" in turn1["question"]
    assert "sodas" in turn1["question"]

    total_res = _interpret(
        "total",
        continuation=Continuation(original_text=original, missing_fields=("amount_scope",)),
    )
    assert total_res == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "sodas",
            "quantity": 5,
            "amount": 150,
            "currency": "ETB",
            "customer": "Abebe",
            "paid_amount": 0,
        },
    }

    each_res = _interpret(
        "each",
        continuation=Continuation(original_text=original, missing_fields=("amount_scope",)),
    )
    assert each_res == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "sodas",
            "quantity": 5,
            "amount": 750,
            "currency": "ETB",
            "customer": "Abebe",
            "paid_amount": 0,
        },
    }


@pytest.mark.parametrize(
    ("text", "expected_fragments"),
    [
        (
            "delivered 4 pairs of sandals for 2,000 birr total",
            ["4", "sandals", "2,000 birr", "total"],
        ),
        (
            "charged a client 500 birr for 2 haircuts",
            ["500 birr"],
        ),
        (
            "received 1,200 birr",
            ["1,200 birr"],
        ),
    ],
)
def test_partially_parsed_utterance_returns_targeted_clarification(
    text: str,
    expected_fragments: list[str],
) -> None:
    payload = _interpret(text)
    assert payload["type"] == "clarification"
    assert payload["missing_fields"] == ["intent"]
    assert "data" not in payload
    assert "please state a sale, purchase" not in payload["question"].lower()
    for fragment in expected_fragments:
        assert fragment in payload["question"]


def test_llm_fallback_path_remains_intact_for_unrecognized_phrasings() -> None:
    called: list[str] = []

    class MockProvider:
        def interpret(self, text: str, language: str) -> Draft:
            called.append(text)
            return Draft(
                kind="create_event",
                event_type="sale",
                item="sandals",
                quantity=Decimal(4),
                amount=Decimal(2000),
                amount_scope="total",
                currency="ETB",
            )

    payload = _interpret(
        "delivered 4 pairs of sandals for 2,000 birr total",
        provider=MockProvider(),
    )
    assert called == ["delivered 4 pairs of sandals for 2,000 birr total"]
    assert payload == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "sandals",
            "quantity": 4,
            "amount": 2000,
            "currency": "ETB",
        },
    }

    class DownProvider:
        def interpret(self, text: str, language: str) -> Draft:
            raise ProviderUnavailable("offline")

    fallback = _interpret(
        "delivered 4 pairs of sandals for 2,000 birr total",
        provider=DownProvider(),
    )
    assert fallback["type"] == "clarification"
    assert fallback["missing_fields"] == ["intent"]
    assert "4 sandals" in fallback["question"]
    assert "2,000 birr" in fallback["question"]
