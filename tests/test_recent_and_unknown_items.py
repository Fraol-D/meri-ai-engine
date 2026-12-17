"""Tests for Change C (default to most recent item) and Change D (unknown named item)."""

from __future__ import annotations

from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from app.interpreter.raw import Draft
from app.interpreter.service import interpret_text
from app.main import create_app


def _client() -> TestClient:
    return TestClient(create_app(provider=None, transcriber=None))


def _post(
    client: TestClient,
    text: str,
    context: dict[str, object] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {"text": text, "language": "en"}
    if context is not None:
        payload["context"] = context
    response = client.post("/interpret", json=payload)
    assert response.status_code == 200
    return response.json()


# ---------------------------------------------------------------------------
# Change C: default to the most recent item
# ---------------------------------------------------------------------------


def test_c_recent_item_defaults_over_multiple_known_items_and_total() -> None:
    client = _client()
    result = _post(
        client,
        "I sold 5 pair each 6,000 birr",
        context={
            "recent_items": ["Shoes"],
            "known_items": ["Shoes", "Socks"],
            "known_items_total": 2,
        },
    )
    assert result == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "Shoes",
            "quantity": 5,
            "amount": 30000,
            "currency": "ETB",
        },
    }


def test_c_most_recent_first_picks_socks() -> None:
    client = _client()
    result = _post(
        client,
        "I sold 5 pair each 6,000 birr",
        context={
            "recent_items": ["Socks", "Shoes"],
            "known_items": ["Shoes", "Socks"],
            "known_items_total": 2,
        },
    )
    assert result == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "Socks",
            "quantity": 5,
            "amount": 30000,
            "currency": "ETB",
        },
    }


def test_c_no_recent_and_multiple_known_returns_clarification_with_both_options() -> None:
    client = _client()
    result = _post(
        client,
        "I sold 5 pair each 6,000 birr",
        context={
            "recent_items": [],
            "known_items": ["Shoes", "Socks"],
            "known_items_total": 2,
        },
    )
    assert result == {
        "type": "clarification",
        "question": "Which item did you sell: Shoes or Socks?",
        "missing_fields": ["item"],
        "options": ["Shoes", "Socks"],
    }


def test_c_single_known_candidate_still_auto_resolves() -> None:
    client = _client()
    result = _post(
        client,
        "I sold 5 pair each 6,000 birr",
        context={
            "known_items": ["Shoes"],
            "known_items_total": 1,
        },
    )
    assert result == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "Shoes",
            "quantity": 5,
            "amount": 30000,
            "currency": "ETB",
        },
    }


def test_c_text_matching_two_candidates_equally_asks_clarification() -> None:
    client = _client()
    # Truncated prefix "s..." matches Shoes and Socks equally, even with recent_items
    result = _post(
        client,
        "I sold 5 of the s... for 6,000 birr each",
        context={
            "recent_items": ["Shoes"],
            "known_items": ["Shoes", "Socks"],
            "known_items_total": 2,
        },
    )
    assert result == {
        "type": "clarification",
        "question": "Which item did you sell: Shoes or Socks?",
        "missing_fields": ["item"],
        "options": ["Shoes", "Socks"],
    }

    # Following up with "Socks" resolves cleanly
    reply = _post(
        client,
        "Socks",
        context={
            "original_text": "I sold 5 of the s... for 6,000 birr each",
            "previous_result": {
                "type": "clarification",
                "missing_fields": ["item"],
                "question": str(result["question"]),
            },
            "recent_items": ["Shoes"],
            "known_items": ["Shoes", "Socks"],
            "known_items_total": 2,
        },
    )
    assert reply == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "Socks",
            "quantity": 5,
            "amount": 30000,
            "currency": "ETB",
        },
    }

    # LLM path where text mentions both candidates equally also clarifies
    class UnitReturningLLM:
        def interpret(self, text: str, language: str) -> Draft:
            return Draft(
                kind="create_event",
                event_type="sale",
                item="pair",
                quantity=Decimal(5),
                unit_price=Decimal(6000),
                amount_scope="unit",
                currency="ETB",
            )

    llm_ambiguous = interpret_text(
        "Dispatched 5 pair of shoes or socks for 6000 birr each.",
        "en",
        UnitReturningLLM(),
        recent_items=["Shoes"],
        known_items=["Shoes", "Socks"],
        known_items_total=2,
    ).model_dump(mode="json", exclude_none=True)
    assert llm_ambiguous == {
        "type": "clarification",
        "question": "Which item did you sell: Shoes or Socks?",
        "missing_fields": ["item"],
        "options": ["Shoes", "Socks"],
    }


def test_c_inventory_adjustment_defaults_to_most_recent_item() -> None:
    client = _client()
    result = _post(
        client,
        "I damaged 2 pairs.",
        context={
            "recent_items": ["Shoes"],
            "known_items": ["Shoes", "Socks"],
            "known_items_total": 2,
        },
    )
    assert result == {
        "type": "create_event",
        "event_type": "inventory_adjustment",
        "data": {
            "item": "Shoes",
            "quantity": -2,
            "reason": "damaged",
        },
    }


def test_c_purchase_with_unit_word_defaults_to_most_recent_item() -> None:
    client = _client()
    result = _post(
        client,
        "bought 10 more pairs for 4500 each",
        context={
            "recent_items": ["Shoes"],
            "known_items": ["Shoes", "Socks"],
            "known_items_total": 2,
        },
    )
    assert result == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {
            "item": "Shoes",
            "quantity": 10,
            "amount": 45000,
            "currency": "ETB",
        },
    }


def test_c_friends_original_replay_still_yields_shoes() -> None:
    client = _client()
    turn1 = _post(client, "Stock in 34 Shoes each costing 4500 birr")
    assert turn1 == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {
            "item": "Shoes",
            "quantity": 34,
            "amount": 153000,
            "currency": "ETB",
        },
    }
    turn2 = _post(
        client,
        "I sold 5 pair each 6,000 birr",
        context={
            "recent_items": ["Shoes"],
            "known_items": ["Shoes"],
            "known_items_total": 1,
        },
    )
    assert turn2 == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "Shoes",
            "quantity": 5,
            "amount": 30000,
            "currency": "ETB",
        },
    }


# ---------------------------------------------------------------------------
# Change D: unknown named item
# ---------------------------------------------------------------------------


def test_d_close_match_clarification_and_continuations() -> None:
    client = _client()
    ctx: dict[str, object] = {"known_items": ["Socks"], "known_items_total": 1}

    turn1 = _post(client, "I sold 2 sokcs for 300 each", context=ctx)
    assert turn1["type"] == "clarification"
    assert turn1["missing_fields"] == ["item"]
    assert turn1["options"] == ["Socks", "New item: sokcs"]
    assert "sokcs" in str(turn1["question"])
    assert "Socks" in str(turn1["question"])

    # Reply "Socks" via continuation -> sale Socks 2 600
    reply_existing = _post(
        client,
        "Socks",
        context={
            "original_text": "I sold 2 sokcs for 300 each",
            "previous_result": {
                "type": "clarification",
                "missing_fields": ["item"],
                "question": str(turn1["question"]),
            },
            "known_items": ["Socks"],
            "known_items_total": 1,
        },
    )
    assert reply_existing == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "Socks",
            "quantity": 2,
            "amount": 600,
            "currency": "ETB",
        },
    }

    # Reply "New item: sokcs" -> sale item sokcs, not asked again
    reply_new = _post(
        client,
        "New item: sokcs",
        context={
            "original_text": "I sold 2 sokcs for 300 each",
            "previous_result": {
                "type": "clarification",
                "missing_fields": ["item"],
                "question": str(turn1["question"]),
            },
            "known_items": ["Socks"],
            "known_items_total": 1,
        },
    )
    assert reply_new == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "sokcs",
            "quantity": 2,
            "amount": 600,
            "currency": "ETB",
        },
    }


@pytest.mark.parametrize("reply_text", ["New item: sokcs", "new", "yes", "yes new item", "sokcs"])
def test_d_all_new_item_confirmation_replies_record_without_reasking(reply_text: str) -> None:
    client = _client()
    result = _post(
        client,
        reply_text,
        context={
            "original_text": "I sold 2 sokcs for 300 USD each",
            "previous_result": {
                "type": "clarification",
                "missing_fields": ["item"],
                "question": (
                    'I don\'t see "sokcs" in your stock. '
                    'Did you mean Socks, or is "sokcs" a new item?'
                ),
            },
            "known_items": ["Socks"],
            "known_items_total": 1,
        },
    )
    assert result == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "sokcs",
            "quantity": 2,
            "amount": 600,
            "currency": "USD",
        },
    }


def test_d_no_close_match_returns_new_item_clarification() -> None:
    client = _client()
    result = _post(
        client,
        "I sold 2 sandals for 500 each",
        context={"known_items": ["Shoes"], "known_items_total": 1},
    )
    assert result == {
        "type": "clarification",
        "question": '"sandals" is not in your stock yet. Record it as a new item?',
        "missing_fields": ["item"],
        "options": ["New item: sandals", "Shoes"],
    }

    # Confirming with "yes" completes the sale cleanly
    confirmed = _post(
        client,
        "yes",
        context={
            "original_text": "I sold 2 sandals for 500 each",
            "previous_result": {
                "type": "clarification",
                "missing_fields": ["item"],
                "question": str(result["question"]),
            },
            "known_items": ["Shoes"],
            "known_items_total": 1,
        },
    )
    assert confirmed == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "sandals",
            "quantity": 2,
            "amount": 1000,
            "currency": "ETB",
        },
    }


def test_d_purchase_stock_in_new_item_created_directly() -> None:
    client = _client()
    result = _post(
        client,
        "Stock in 10 Sandals each costing 400 birr",
        context={"known_items": ["Shoes"], "known_items_total": 1},
    )
    assert result == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {
            "item": "Sandals",
            "quantity": 10,
            "amount": 4000,
            "currency": "ETB",
        },
    }


def test_d_no_inventory_context_keeps_todays_behavior() -> None:
    client = _client()
    result = _post(client, "I sold 2 sandals for 500 each")
    assert result == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "sandals",
            "quantity": 2,
            "amount": 1000,
            "currency": "ETB",
        },
    }


def test_d_known_item_exact_and_singular_plural_match_no_clarification() -> None:
    client = _client()
    exact = _post(
        client,
        "I sold 2 socks for 300 each",
        context={"known_items": ["Socks"], "known_items_total": 1},
    )
    assert exact == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "socks",
            "quantity": 2,
            "amount": 600,
            "currency": "ETB",
        },
    }

    singular = _post(
        client,
        "I sold 1 sock for 300",
        context={"known_items": ["Socks"], "known_items_total": 1},
    )
    assert singular == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "sock",
            "quantity": 1,
            "amount": 300,
            "currency": "ETB",
        },
    }


def test_d_inventory_adjustment_unknown_item_clarifies_and_continues() -> None:
    client = _client()
    turn1 = _post(
        client,
        "I damaged 3 sokcs.",
        context={"known_items": ["Socks"], "known_items_total": 1},
    )
    assert turn1["type"] == "clarification"
    assert turn1["missing_fields"] == ["item"]
    assert turn1["options"] == ["Socks", "New item: sokcs"]

    turn2_existing = _post(
        client,
        "Socks",
        context={
            "original_text": "I damaged 3 sokcs.",
            "previous_result": {
                "type": "clarification",
                "missing_fields": ["item"],
                "question": str(turn1["question"]),
            },
            "known_items": ["Socks"],
            "known_items_total": 1,
        },
    )
    assert turn2_existing == {
        "type": "create_event",
        "event_type": "inventory_adjustment",
        "data": {
            "item": "Socks",
            "quantity": -3,
            "reason": "damaged",
        },
    }

    turn2_new = _post(
        client,
        "New item: sokcs",
        context={
            "original_text": "I damaged 3 sokcs.",
            "previous_result": {
                "type": "clarification",
                "missing_fields": ["item"],
                "question": str(turn1["question"]),
            },
            "known_items": ["Socks"],
            "known_items_total": 1,
        },
    )
    assert turn2_new == {
        "type": "create_event",
        "event_type": "inventory_adjustment",
        "data": {
            "item": "sokcs",
            "quantity": -3,
            "reason": "damaged",
        },
    }


def test_d_expenses_debts_and_queries_unaffected_by_inventory_context() -> None:
    client = _client()
    ctx: dict[str, object] = {"known_items": ["Shoes"], "known_items_total": 1}

    expense = _post(client, "I spent 500 birr on coffee", context=ctx)
    assert expense == {
        "type": "create_event",
        "event_type": "expense",
        "data": {"description": "coffee", "amount": 500, "currency": "ETB"},
    }

    debt = _post(client, "Abebe owes me 500 birr", context=ctx)
    assert debt == {
        "type": "create_event",
        "event_type": "customer_debt",
        "data": {
            "customer": "Abebe",
            "amount": 500,
            "direction": "owed_to_business",
            "currency": "ETB",
        },
    }

    query = _post(client, "What is my inventory cost?", context=ctx)
    assert query == {"type": "query", "query": "What is my inventory cost?"}


def test_d_option_caps_and_frontend_string_continuation() -> None:
    client = _client()

    # Up to 4 close matches followed by 'New item: X'
    close_cap = _post(
        client,
        "I sold 2 shirts for 500 each",
        context={
            "known_items": [
                "Red Shirt",
                "Blue Shirt",
                "Green Shirt",
                "White Shirt",
                "Black Shirt",
            ],
            "known_items_total": 5,
        },
    )
    assert close_cap["type"] == "clarification"
    assert close_cap["missing_fields"] == ["item"]
    assert len(close_cap["options"]) == 5  # type: ignore[arg-type]
    assert close_cap["options"][-1] == "New item: shirts"  # type: ignore[index]

    # No close matches -> ['New item: X'] plus up to 3 recent/known items
    fallback_cap = _post(
        client,
        "I sold 2 umbrellas for 500 each",
        context={
            "recent_items": ["Shoes"],
            "known_items": ["Socks", "Hats", "Belts", "Scarves"],
            "known_items_total": 5,
        },
    )
    assert fallback_cap["type"] == "clarification"
    assert fallback_cap["missing_fields"] == ["item"]
    assert fallback_cap["options"] == ["New item: umbrellas", "Shoes", "Socks", "Hats"]

    # Frontend single-string continuation also works for unknown item replies
    frontend_reply = _post(
        client,
        (
            "Original user statement: I sold 2 sokcs for 300 each\n"
            'Clarification question: I don\'t see "sokcs" in your stock. '
            'Did you mean Socks, or is "sokcs" a new item?\n'
            "Missing fields: item\n"
            "User clarification answer: New item: sokcs\n"
            "Resolve the original request using the clarification answer."
        ),
        context={"known_items": ["Socks"], "known_items_total": 1},
    )
    assert frontend_reply == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "sokcs",
            "quantity": 2,
            "amount": 600,
            "currency": "ETB",
        },
    }
