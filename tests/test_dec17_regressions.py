"""Regression tests for Dec 17 engine fixes (issues 10, 8, and 5)."""

from __future__ import annotations

from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.interpreter.normalization import (
    MAX_AMOUNT,
    MAX_QUANTITY,
    ArithmeticSafetyError,
    multiply_unit_price,
    to_json_number,
)
from app.interpreter.prompts import SYSTEM_PROMPT
from app.interpreter.raw import Draft, LLMRaw
from app.interpreter.rules import analyze
from app.interpreter.service import interpret_text
from app.interpreter.units import UNIT_WORD_LIST
from app.interpreter.validation import decide
from app.llm.client import _parse_raw
from app.llm.errors import ProviderBadResponse
from app.llm.provider import GeminiProvider
from app.main import create_app
from app.schemas.requests import InterpretContext
from app.schemas.responses import CreateEventResult, EventData


def _client(provider=None) -> TestClient:
    return TestClient(create_app(provider=provider))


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
# Issue 10: Unit words never become items; context item resolution; queries
# ---------------------------------------------------------------------------


def test_bug10_conversation_replay_stock_in_and_pair_sale() -> None:
    client = _client()

    # (1) Stock in 34 Shoes each costing 4500 birr -> purchase Shoes 34 / 153000 ETB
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

    # (2a) "I sold 5 pair each 6,000 birr" with known_items ["Shoes"]
    turn2_known = _post(
        client,
        "I sold 5 pair each 6,000 birr",
        context={"known_items": ["Shoes"]},
    )
    assert turn2_known == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "Shoes",
            "quantity": 5,
            "amount": 30000,
            "currency": "ETB",
        },
    }

    # (2b) Same text separately with recent_items ["Shoes"]
    turn2_recent = _post(
        client,
        "I sold 5 pair each 6,000 birr",
        context={"recent_items": ["Shoes"]},
    )
    assert turn2_recent == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "Shoes",
            "quantity": 5,
            "amount": 30000,
            "currency": "ETB",
        },
    }

    # (3) Same text with no context -> clarification asking which item, no item "pair"
    turn3_no_ctx = _post(client, "I sold 5 pair each 6,000 birr")
    assert turn3_no_ctx == {
        "type": "clarification",
        "question": "Which item did you sell?",
        "missing_fields": ["item"],
    }
    assert "data" not in turn3_no_ctx
    assert "pair" not in str(turn3_no_ctx).lower()

    # (4) With known_items ["Shoes", "Socks"] -> clarification with options Shoes and Socks
    turn4_two = _post(
        client,
        "I sold 5 pair each 6,000 birr",
        context={"known_items": ["Shoes", "Socks"]},
    )
    assert turn4_two == {
        "type": "clarification",
        "question": "Which item did you sell: Shoes or Socks?",
        "missing_fields": ["item"],
        "options": ["Shoes", "Socks"],
    }

    # (4b) Answering the item clarification completes the sale cleanly
    turn4_reply = _post(
        client,
        "Shoes",
        context={
            "original_text": "I sold 5 pair each 6,000 birr",
            "previous_result": {
                "type": "clarification",
                "missing_fields": ["item"],
                "question": str(turn4_two["question"]),
            },
            "known_items": ["Shoes", "Socks"],
        },
    )
    assert turn4_reply == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "Shoes",
            "quantity": 5,
            "amount": 30000,
            "currency": "ETB",
        },
    }

    # (5) "What is my inventory cost?" -> query
    turn5_query = _post(client, "What is my inventory cost?")
    assert turn5_query == {
        "type": "query",
        "query": "What is my inventory cost?",
    }


@pytest.mark.parametrize(
    ("text", "expected_event", "expected_item", "expected_qty", "expected_amount"),
    [
        ("I sold 5 pairs of shoes for 6000 each", "sale", "shoes", 5, 30000),
        ("I bought 3 kg of sugar for 300 birr total", "purchase", "sugar", 3, 300),
        ("I sold 4 liters of oil for 200 birr each", "sale", "oil", 4, 800),
    ],
)
def test_bug10_explicit_unit_of_item_strips_unit(
    text: str,
    expected_event: str,
    expected_item: str,
    expected_qty: int,
    expected_amount: int,
) -> None:
    result = interpret_text(text, "en").model_dump(mode="json", exclude_none=True)
    assert result == {
        "type": "create_event",
        "event_type": expected_event,
        "data": {
            "item": expected_item,
            "quantity": expected_qty,
            "amount": expected_amount,
            "currency": "ETB",
        },
    }


@pytest.mark.parametrize(
    ("text", "expected_item", "expected_qty", "expected_amount"),
    [
        ("I bought 2 boxes of nails for 500 birr total", "nails", 2, 500),
        ("I bought 6 packets of tea for 120 birr total", "tea", 6, 120),
    ],
)
def test_bug10_explicit_container_unit_of_item_strips_unit_and_clarifies(
    text: str,
    expected_item: str,
    expected_qty: int,
    expected_amount: int,
) -> None:
    from app.interpreter.continuation import Continuation

    result = interpret_text(text, "en").model_dump(mode="json", exclude_none=True)
    assert result["type"] == "clarification"
    assert result["missing_fields"] == ["quantity"]
    assert result["options"] == [f"Record as {expected_qty}"]
    assert f"units of {expected_item}" in str(result["question"]).lower()
    assert f"boxes of {expected_item}" not in str(result["question"]).lower()
    assert f"packets of {expected_item}" not in str(result["question"]).lower()

    resolved = interpret_text(
        f"Record as {expected_qty}",
        "en",
        continuation=Continuation(
            original_text=text,
            missing_fields=("quantity",),
            question=str(result["question"]),
        ),
    ).model_dump(mode="json", exclude_none=True)
    assert resolved == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {
            "item": expected_item,
            "quantity": expected_qty,
            "amount": expected_amount,
            "currency": "ETB",
        },
    }


@pytest.mark.parametrize("unit", UNIT_WORD_LIST)
def test_bug10_all_unit_words_never_become_item_name(unit: str) -> None:
    result = interpret_text(f"I sold 5 {unit} for 6000 birr each", "en").model_dump(
        mode="json",
        exclude_none=True,
    )
    assert result["type"] == "clarification"
    assert result["missing_fields"] == ["item"]
    assert "data" not in result


def test_bug10_purchases_and_inventory_adjustments_with_unit_words() -> None:
    client = _client()

    # Purchase: single candidate -> resolved
    buy_one = _post(
        client,
        "I bought 4 cartons for 2,000 birr each",
        context={"known_items": ["Cooking Oil"]},
    )
    assert buy_one == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {
            "item": "Cooking Oil",
            "quantity": 4,
            "amount": 8000,
            "currency": "ETB",
        },
    }

    # Purchase: two candidates -> clarification with options
    buy_two = _post(
        client,
        "I bought 4 cartons for 2,000 birr each",
        context={"known_items": ["Oil", "Sugar"]},
    )
    assert buy_two == {
        "type": "clarification",
        "question": "Which item did you buy: Oil or Sugar?",
        "missing_fields": ["item"],
        "options": ["Oil", "Sugar"],
    }

    # Purchase: no context -> clarification
    buy_none = _post(client, "I bought 4 cartons for 2,000 birr each")
    assert buy_none == {
        "type": "clarification",
        "question": "Which item did you buy?",
        "missing_fields": ["item"],
    }

    # Inventory adjustment: single candidate -> resolved
    adj_one = _post(
        client,
        "I damaged 2 pairs.",
        context={"recent_items": ["Shoes"]},
    )
    assert adj_one == {
        "type": "create_event",
        "event_type": "inventory_adjustment",
        "data": {
            "item": "Shoes",
            "quantity": -2,
            "reason": "damaged",
        },
    }

    # Inventory adjustment: two candidates -> clarification with options
    adj_two = _post(
        client,
        "I broke 4 items.",
        context={"known_items": ["Glasses", "Mugs"]},
    )
    assert adj_two == {
        "type": "clarification",
        "question": "Which item changed: Glasses or Mugs?",
        "missing_fields": ["item"],
        "options": ["Glasses", "Mugs"],
    }

    # Inventory adjustment: no context -> clarification (never "I" or "items")
    adj_none = _post(client, "I broke 4 items.")
    assert adj_none == {
        "type": "clarification",
        "question": "Which item changed?",
        "missing_fields": ["item"],
    }


def test_bug10_context_dedup_ordering_caps_and_sanitization() -> None:
    client = _client()

    # Case-insensitive & singular/plural-insensitive dedup collapses to single candidate
    dedup_single = _post(
        client,
        "I sold 5 pair each 6,000 birr",
        context={
            "recent_items": ["Shoes"],
            "known_items": ["shoes", "shoe", "SHOES", "pair", "", "   "],
            "extra_ignored_field": "ignored",
        },
    )
    assert dedup_single["type"] == "create_event"
    assert dedup_single["data"]["item"] == "Shoes"  # type: ignore[index]

    # With recent_items present, unit-only sale defaults to recent_items[0] (Change C)
    recent_wins = _post(
        client,
        "I sold 5 pair each 6,000 birr",
        context={
            "recent_items": ["Boots", "Sandals"],
            "known_items": ["sandal", "Shoes", "Socks", "Hats", "Belts", "Scarves"],
        },
    )
    assert recent_wins["type"] == "create_event"
    assert recent_wins["data"]["item"] == "Boots"  # type: ignore[index]

    # More than 5 known candidates with no recent_items -> capped at 5 options
    many = _post(
        client,
        "I sold 5 pair each 6,000 birr",
        context={
            "known_items": [
                "Boots",
                "Sandals",
                "sandal",
                "Shoes",
                "Socks",
                "Hats",
                "Belts",
                "Scarves",
            ],
        },
    )
    assert many["type"] == "clarification"
    assert many["missing_fields"] == ["item"]
    assert many["options"] == ["Boots", "Sandals", "Shoes", "Socks", "Hats"]

    # Schema sanitization: max 200 known_items, max 20 recent_items, trim, drop >80 chars/invalid
    ctx = InterpretContext.model_validate(
        {
            "known_items": [
                "  Alpha  ",
                "",
                "   ",
                123,
                None,
                "x" * 81,
                "pair",
                *[f"Item {i}" for i in range(250)],
            ],
            "recent_items": [f"Recent {i}" for i in range(30)],
            "unknown_key": True,
        }
    )
    assert ctx.original_text is None
    assert ctx.previous_result is None
    assert len(ctx.known_items) == 200
    assert ctx.known_items[0] == "Alpha"
    assert len(ctx.recent_items) == 20
    assert ctx.recent_items[0] == "Recent 0"


@pytest.mark.parametrize(
    "text",
    [
        "What is my inventory cost?",
        "How much is my stock worth?",
        "inventory value",
        "inventory cost",
        "stock worth",
        "Show my inventory value",
        "total inventory cost",
    ],
)
def test_bug10_inventory_cost_and_value_classified_as_query(text: str) -> None:
    client = _client()
    result = _post(client, text)
    assert result == {"type": "query", "query": text}

    # Also breaks out of a pending clarification as a new query
    continued = _post(
        client,
        text,
        context={
            "original_text": "I sold 5 pair each 6,000 birr",
            "previous_result": {
                "type": "clarification",
                "missing_fields": ["item"],
                "question": "Which item did you sell?",
            },
        },
    )
    assert continued == {"type": "query", "query": text}


def test_bug10_llm_prompt_and_post_validation_strip_unit_word_item() -> None:
    assert "never the item" in SYSTEM_PROMPT.lower()
    assert "pair" in SYSTEM_PROMPT.lower()

    class UnitReturningLLM:
        def __init__(self, returned_item: str) -> None:
            self.returned_item = returned_item

        def interpret(self, text: str, language: str) -> Draft:
            return Draft(
                kind="create_event",
                event_type="sale",
                item=self.returned_item,
                quantity=Decimal(5),
                unit_price=Decimal(6000),
                amount_scope="unit",
                currency="ETB",
            )

    # Unrecognized verb forces LLM path; LLM returns unit word "pair"
    utterance = "Dispatched 5 pair for 6000 birr each."
    no_ctx = interpret_text(utterance, "en", UnitReturningLLM("pair")).model_dump(
        mode="json",
        exclude_none=True,
    )
    assert no_ctx == {
        "type": "clarification",
        "question": "Which item did you sell?",
        "missing_fields": ["item"],
    }

    with_ctx = interpret_text(
        utterance,
        "en",
        UnitReturningLLM("pair"),
        known_items=["Shoes"],
    ).model_dump(mode="json", exclude_none=True)
    assert with_ctx == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "Shoes",
            "quantity": 5,
            "amount": 30000,
            "currency": "ETB",
        },
    }

    # LLM returning "pairs of shoes" or "pairs shoes" is stripped to "shoes"
    with_unit_prefix = interpret_text(
        "Dispatched 5 pairs of shoes for 6000 birr each.",
        "en",
        UnitReturningLLM("pairs of shoes"),
    ).model_dump(mode="json", exclude_none=True)
    assert with_unit_prefix["type"] == "create_event"
    assert with_unit_prefix["data"]["item"] == "shoes"

    without_of = interpret_text(
        "Dispatched 5 pairs shoes for 6000 birr each.",
        "en",
        UnitReturningLLM("pairs shoes"),
    ).model_dump(mode="json", exclude_none=True)
    assert without_of["type"] == "create_event"
    assert without_of["data"]["item"] == "shoes"


def test_bug10_scope_options_do_not_leak_into_item_question() -> None:
    result = interpret_text(
        "I sold some pairs for 6000 birr",
        "en",
        known_items=["Shoes", "Socks"],
    ).model_dump(mode="json", exclude_none=True)
    assert result["type"] == "clarification"
    assert "Total or Each" not in result["question"]


# ---------------------------------------------------------------------------
# Issue 5: Reject Infinity, NaN, and absurd amounts/quantities everywhere
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "I sold 5 shirts for Infinity birr total.",
        "I sold 5 shirts for -Infinity birr total.",
        "I sold 5 shirts for 1e999 birr total.",
        "I sold 5 shirts for nan birr total.",
        "I sold 5 shirts for 999999999999999999999 birr total.",
        "I sold 999999999999999 shirts for 500 birr total.",
    ],
)
def test_bug5_rules_never_create_event_for_non_finite_or_absurd_values(text: str) -> None:
    result = interpret_text(text, "en").model_dump(mode="json", exclude_none=True)
    assert result["type"] == "clarification"
    assert "data" not in result


@pytest.mark.parametrize(
    "bad_value",
    [
        float("inf"),
        float("-inf"),
        float("nan"),
        "Infinity",
        "-Infinity",
        "inf",
        "nan",
        "NaN",
        "1e999",
        int(MAX_AMOUNT) + 1,
    ],
)
def test_bug5_llm_raw_rejects_non_finite_and_oversize_amount(bad_value: object) -> None:
    with pytest.raises(ValidationError):
        LLMRaw.model_validate(
            {
                "kind": "create_event",
                "event_type": "sale",
                "item": "shoes",
                "quantity": 5,
                "amount": bad_value,
            }
        )


def test_bug5_llm_raw_rejects_oversize_quantity() -> None:
    with pytest.raises(ValidationError):
        LLMRaw.model_validate(
            {
                "kind": "create_event",
                "event_type": "sale",
                "item": "shoes",
                "quantity": int(MAX_QUANTITY) + 1,
                "amount": 500,
            }
        )


@pytest.mark.parametrize(
    "raw_json",
    [
        '{"kind":"create_event","event_type":"sale","item":"shoes","quantity":5,"amount":"Infinity"}',
        '{"kind":"create_event","event_type":"sale","item":"shoes","quantity":5,"amount":"1e999"}',
        '{"kind":"create_event","event_type":"sale","item":"shoes","quantity":5,"amount":"nan"}',
        '{"kind":"create_event","event_type":"sale","item":"shoes","quantity":5,"amount":1e999}',
        '{"kind":"create_event","event_type":"sale","item":"shoes","quantity":1e999,"amount":500}',
    ],
)
def test_bug5_parse_raw_and_provider_reject_non_finite_json(raw_json: str) -> None:
    with pytest.raises(ProviderBadResponse):
        _parse_raw(raw_json)

    class BadNumberClient:
        def complete(self, messages: list[dict[str, str]]) -> dict[str, object]:
            return {
                "kind": "create_event",
                "event_type": "sale",
                "item": "shoes",
                "quantity": 5,
                "amount": "Infinity",
            }

    provider = GeminiProvider(api_key="test-key", client=BadNumberClient())
    client = _client(provider=provider)
    response = _post(client, "Dispatched shoes to client.")
    assert response["type"] == "clarification"
    assert "data" not in response


@pytest.mark.parametrize(
    ("qty", "amount", "unit_price"),
    [
        (Decimal(5), Decimal("Infinity"), None),
        (Decimal(5), Decimal("-Infinity"), None),
        (Decimal(5), Decimal("NaN"), None),
        (Decimal("Infinity"), Decimal(500), None),
        (Decimal("NaN"), Decimal(500), None),
        (Decimal(5), None, Decimal("Infinity")),
        (Decimal(5), None, Decimal("NaN")),
        (Decimal(5), MAX_AMOUNT + 1, None),
        (MAX_QUANTITY + 1, Decimal(500), None),
    ],
)
def test_bug5_decide_sanitizes_non_finite_or_oversize_draft_numbers(
    qty: Decimal,
    amount: Decimal | None,
    unit_price: Decimal | None,
) -> None:
    evidence = analyze("I sold 5 shoes for 500 birr total.")
    draft = Draft(
        kind="create_event",
        event_type="sale",
        item="shoes",
        quantity=qty,
        amount=amount,
        unit_price=unit_price,
        amount_scope="unit" if unit_price is not None else "total",
        currency="ETB",
    )
    result = decide(draft, evidence).model_dump(mode="json", exclude_none=True)
    assert result["type"] == "clarification"
    assert "data" not in result


@pytest.mark.parametrize(
    "bad_amount",
    [float("inf"), float("-inf"), float("nan"), "Infinity", "1e999", "nan", int(MAX_AMOUNT) + 1],
)
def test_bug5_create_event_schema_rejects_non_finite_and_oversize_amount(
    bad_amount: object,
) -> None:
    with pytest.raises(ValidationError):
        CreateEventResult(
            type="create_event",
            event_type="sale",
            data=EventData(item="shoes", quantity=1, amount=bad_amount, currency="ETB"),  # type: ignore[arg-type]
        )


def test_bug5_normalization_rejects_non_finite_decimals() -> None:
    for bad in (Decimal("Infinity"), Decimal("-Infinity"), Decimal("NaN")):
        with pytest.raises(ArithmeticSafetyError):
            multiply_unit_price(Decimal(5), bad)
        with pytest.raises(ArithmeticSafetyError):
            multiply_unit_price(bad, Decimal(100))
        with pytest.raises(ArithmeticSafetyError):
            to_json_number(bad)
