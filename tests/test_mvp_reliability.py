"""MVP interpretation reliability regression tests (MERI1)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.interpreter.continuation import Continuation
from app.interpreter.raw import Draft
from app.interpreter.rules import analyze
from app.interpreter.service import interpret_text
from app.llm.errors import ProviderBadResponse, ProviderUnavailable
from app.main import create_app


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


def _frontend_continuation(
    original: str,
    question: str,
    missing: list[str],
    answer: str,
) -> str:
    fields = ", ".join(missing)
    return "\n".join(
        [
            f"Original user statement: {original}",
            f"Clarification question: {question}",
            f"Missing fields: {fields}",
            f"User clarification answer: {answer}",
            "Resolve the original request using the clarification answer.",
        ]
    )


# ---------------------------------------------------------------------------
# Scenario A: "I sold [30] shoes with price of 3,200 ETB."
# ---------------------------------------------------------------------------


def test_scenario_a_with_quantity_asks_scope_and_resolves_all_scope_answers() -> None:
    original = "I sold 30 shoes with price of 3,200 ETB."
    initial = _interpret(original)
    assert initial == {
        "type": "clarification",
        "question": "Is 3,200 ETB the total for all 30 shoes, or 3,200 ETB per shoe?",
        "missing_fields": ["amount_scope"],
    }

    for unit_answer in ("Per shoe.", "It is the unit price.", "Okay, per shoe"):
        payload = _interpret(
            _frontend_continuation(
                original,
                initial["question"],
                initial["missing_fields"],
                unit_answer,
            )
        )
        assert payload == {
            "type": "create_event",
            "event_type": "sale",
            "data": {
                "item": "shoes",
                "quantity": 30,
                "amount": 96000,
                "currency": "ETB",
            },
        }
        assert "unit_price" not in payload["data"]

    total_payload = _interpret(
        _frontend_continuation(
            original,
            initial["question"],
            initial["missing_fields"],
            "total",
        )
    )
    assert total_payload == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shoes",
            "quantity": 30,
            "amount": 3200,
            "currency": "ETB",
        },
    }


def test_scenario_a_without_quantity_accepts_bare_number_and_asks_scope() -> None:
    original = "I sold shoes with price of 3,200 ETB."
    turn1 = _interpret(original)
    assert turn1 == {
        "type": "clarification",
        "question": "How many shoes did you sell?",
        "missing_fields": ["quantity"],
    }

    # Bare "30" via frontend continuation must advance to scope, never loop on quantity.
    turn2_fc = _interpret(
        _frontend_continuation(original, turn1["question"], turn1["missing_fields"], "30")
    )
    assert turn2_fc == {
        "type": "clarification",
        "question": "Is 3,200 ETB the total for all 30 shoes, or 3,200 ETB per shoe?",
        "missing_fields": ["amount_scope"],
    }

    # Same via structured context.
    turn2_ctx = _interpret(
        "30",
        continuation=Continuation(original_text=original, missing_fields=("quantity",)),
    )
    assert turn2_ctx == turn2_fc


@pytest.mark.parametrize(
    ("missing", "answer", "expected_amount"),
    [
        (["quantity"], "Per shoe. 30", 96000),
        (["quantity"], "It is the unit price. 30", 96000),
        (["quantity"], "Okay, per shoe. 30", 96000),
        (["amount_scope"], "30. Per shoe.", 96000),
        (["amount_scope"], "30. It is the unit price.", 96000),
        (["amount_scope"], "30. Okay, per shoe", 96000),
        (["amount_scope"], "30. total", 3200),
        (["quantity"], "total. 30", 3200),
    ],
)
def test_scenario_a_without_quantity_accumulated_answers_resolve(
    missing: list[str],
    answer: str,
    expected_amount: int,
) -> None:
    original = "I sold shoes with price of 3,200 ETB."
    payload = _interpret(
        _frontend_continuation(
            original,
            "How many shoes did you sell?",
            missing,
            answer,
        )
    )
    assert payload == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shoes",
            "quantity": 30,
            "amount": expected_amount,
            "currency": "ETB",
        },
    }


def test_scenario_a_unit_scope_already_in_original_then_bare_quantity() -> None:
    original = "I sold shoes with price of 3,200 ETB per shoe."
    turn1 = _interpret(original)
    assert turn1["type"] == "clarification"
    assert turn1["missing_fields"] == ["quantity"]

    turn2 = _interpret(
        _frontend_continuation(original, turn1["question"], turn1["missing_fields"], "30")
    )
    assert turn2 == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shoes",
            "quantity": 30,
            "amount": 96000,
            "currency": "ETB",
        },
    }


# ---------------------------------------------------------------------------
# Scenario B: Purchase cost + profit, bare 70,000, scope resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "My purchase cost of 30 shoes I sold today was 70,000. How much is my profit?",
        "My cost for the shoes I sold today was 70,000. How much is my profit?",
    ],
)
def test_scenario_b_statement_with_profit_question_asks_one_at_a_time(text: str) -> None:
    payload = _interpret(text)
    assert payload["type"] == "clarification"
    assert payload["missing_fields"] == ["intent"]
    assert "one request at a time" in payload["question"].lower()


@pytest.mark.parametrize(
    "text",
    [
        "How much is my profit?",
        "What is my profit today?",
        "Show my net profit.",
    ],
)
def test_scenario_b_standalone_profit_question_returns_unsupported_yet(text: str) -> None:
    payload = _interpret(text)
    assert payload["type"] == "clarification"
    assert payload["missing_fields"] == ["intent"]
    lowered = payload["question"].lower()
    assert "profit" in lowered
    assert "not supported yet" in lowered


def test_scenario_b_bought_30_shoes_then_bare_70000_defaults_currency_etb() -> None:
    original = "I bought 30 shoes."
    turn1 = _interpret(original)
    assert turn1 == {
        "type": "clarification",
        "question": "How much was the purchase?",
        "missing_fields": ["amount"],
    }

    turn2 = _interpret(
        _frontend_continuation(original, turn1["question"], turn1["missing_fields"], "70,000")
    )
    assert turn2 == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {
            "item": "shoes",
            "quantity": 30,
            "amount": 70000,
            "currency": "ETB",
        },
    }


def test_scenario_b_purchase_cost_sentence_resolves_without_looping() -> None:
    original = "My purchase cost of 30 shoes I sold today was 70,000."
    turn1 = _interpret(original)
    assert turn1 == {
        "type": "clarification",
        "question": "Is 70,000 the total for all 30 shoes, or 70,000 per shoe?",
        "missing_fields": ["amount_scope"],
    }

    for answer, expected_amount in (
        ("total", 70000),
        ("70,000", 70000),
        ("70,000. total", 70000),
        ("per shoe", 2100000),
        ("70,000. per shoe", 2100000),
    ):
        payload = _interpret(
            _frontend_continuation(original, turn1["question"], turn1["missing_fields"], answer)
        )
        assert payload == {
            "type": "create_event",
            "event_type": "purchase",
            "data": {
                "item": "shoes",
                "quantity": 30,
                "amount": expected_amount,
                "currency": "ETB",
            },
        }


# ---------------------------------------------------------------------------
# Chitchat, relative dates, clean item names, passive inventory, compound, query
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["Hi, how are you?", "hello"])
def test_chitchat_returns_capabilities_clarification_never_query(text: str) -> None:
    payload = _interpret(text)
    assert payload["type"] == "clarification"
    assert payload["missing_fields"] == ["intent"]
    lowered = payload["question"].lower()
    assert "sales" in lowered
    assert "purchases" in lowered
    assert "expenses" in lowered


@pytest.mark.parametrize(
    "text",
    [
        "I sold 5 shirts for 900 birr total yesterday.",
        "I sold 5 shirts for 900 birr total last Friday.",
    ],
)
def test_relative_dates_ask_for_date_never_silently_dropped(text: str) -> None:
    payload = _interpret(text)
    assert payload["type"] == "clarification"
    assert "date" in payload["missing_fields"]
    assert "YYYY-MM-DD" in payload["question"]
    assert "data" not in payload


def test_item_names_are_free_of_price_and_date_words() -> None:
    s1 = _interpret("I sold 30 shoes with price of 3,200 ETB each.")
    assert s1["type"] == "create_event"
    assert s1["data"]["item"] == "shoes"

    s2 = _interpret("I sold 30 shoes earlier today for 3,200 ETB each.")
    assert s2["type"] == "create_event"
    assert s2["data"]["item"] == "shoes"
    assert "date" not in s2["data"]

    p1 = _interpret("My purchase cost of 30 shoes I sold today was 70,000 total.")
    assert p1["type"] == "create_event"
    assert p1["data"]["item"] == "shoes"

    ev = analyze("I sold 5 shirts last Friday for 900 birr total.")
    assert ev.item == "shirts"
    assert ev.relative_date is True


def test_passive_inventory_damaged() -> None:
    payload = _interpret("2 shoes were damaged.")
    assert payload == {
        "type": "create_event",
        "event_type": "inventory_adjustment",
        "data": {
            "item": "shoes",
            "quantity": -2,
            "reason": "damaged",
        },
    }


def test_statement_and_question_in_one_message() -> None:
    payload = _interpret("I sold 5 shirts for 900 birr total. How much did I sell today?")
    assert payload["type"] == "clarification"
    assert payload["missing_fields"] == ["intent"]
    assert "one request at a time" in payload["question"].lower()


def test_sales_today_query_remains_query() -> None:
    assert _interpret("How much did I sell today?") == {
        "type": "query",
        "query": "How much did I sell today?",
    }


# ---------------------------------------------------------------------------
# Previously deployed working cases
# ---------------------------------------------------------------------------


def test_deployed_working_cases_still_pass() -> None:
    purchase = _interpret("I bought 10 shirts for 1,000 ETB each.")
    assert purchase == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {
            "item": "shirts",
            "quantity": 10,
            "amount": 10000,
            "currency": "ETB",
        },
    }

    sale_follow_up = _interpret(
        _frontend_continuation(
            "I sold 3 shoes.",
            "How much was the sale?",
            ["amount"],
            "3,000 ETB each",
        )
    )
    assert sale_follow_up == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shoes",
            "quantity": 3,
            "amount": 9000,
            "currency": "ETB",
        },
    }

    correction = _interpret(
        _frontend_continuation(
            "I sold 30 shoes for 3000 ETB each.",
            "How much was the sale?",
            ["amount"],
            "No, I sold 20 shoes for 2000 ETB each.",
        )
    )
    assert correction == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shoes",
            "quantity": 20,
            "amount": 40000,
            "currency": "ETB",
        },
    }


# ---------------------------------------------------------------------------
# Provider failure fallback (no exception raised, HTTP 200)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("error_cls", [ProviderUnavailable, ProviderBadResponse])
def test_provider_failure_falls_back_without_raising(error_cls: type[Exception]) -> None:
    class FailingProvider:
        def interpret(self, text: str, language: str) -> Draft:
            raise error_cls("upstream error")

    result = _interpret("Client took coffees home.", provider=FailingProvider())
    assert result["type"] == "clarification"
    assert result["missing_fields"] == ["intent"]
    assert "data" not in result

    client = TestClient(create_app(FailingProvider()))
    response = client.post("/interpret", json={"text": "Client took coffees home."})
    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "clarification"
    assert body["missing_fields"] == ["intent"]
