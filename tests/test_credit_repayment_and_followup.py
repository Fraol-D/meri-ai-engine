"""Tests for credit sales, partial payments, debt_payment, recent_event, and update_event."""

from __future__ import annotations

from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.interpreter.raw import Draft, LLMRaw
from app.interpreter.service import interpret_text
from app.main import create_app
from app.schemas.requests import InterpretContext, RecentEvent
from app.schemas.responses import (
    CreateEventResult,
    EventData,
    UpdateEventResult,
)


def _client(provider=None) -> TestClient:
    return TestClient(create_app(provider=provider, transcriber=None))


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
# 1. Schema validation: debt_payment, sale.paid_amount, recent_event, update_event
# ---------------------------------------------------------------------------


def test_schema_debt_payment_contract() -> None:
    valid = CreateEventResult(
        type="create_event",
        event_type="debt_payment",
        data=EventData(customer="Abebe", amount=400, currency="ETB", note="for shirts"),
    )
    assert valid.model_dump(mode="json", exclude_none=True) == {
        "type": "create_event",
        "event_type": "debt_payment",
        "data": {"customer": "Abebe", "amount": 400, "currency": "ETB", "note": "for shirts"},
    }

    # Missing customer -> rejected
    with pytest.raises(ValidationError):
        CreateEventResult(
            type="create_event",
            event_type="debt_payment",
            data=EventData(amount=400, currency="ETB"),
        )

    # Blank customer -> rejected
    with pytest.raises(ValidationError):
        CreateEventResult(
            type="create_event",
            event_type="debt_payment",
            data=EventData(customer="   ", amount=400, currency="ETB"),
        )

    # Non-positive amount -> rejected
    with pytest.raises(ValidationError):
        CreateEventResult(
            type="create_event",
            event_type="debt_payment",
            data=EventData(customer="Abebe", amount=0, currency="ETB"),
        )

    # Disallowed fields (item / quantity / direction) -> rejected
    with pytest.raises(ValidationError):
        CreateEventResult(
            type="create_event",
            event_type="debt_payment",
            data=EventData(customer="Abebe", amount=400, item="shirts"),
        )


def test_schema_sale_paid_amount_bounds_and_customer_requirement() -> None:
    # Full credit with customer -> valid
    full_credit = CreateEventResult(
        type="create_event",
        event_type="sale",
        data=EventData(
            item="shirts",
            quantity=2,
            amount=1000,
            currency="ETB",
            customer="Abebe",
            paid_amount=0,
        ),
    )
    assert full_credit.data.paid_amount == 0

    # Partial payment without customer -> rejected
    with pytest.raises(ValidationError):
        CreateEventResult(
            type="create_event",
            event_type="sale",
            data=EventData(item="shirts", quantity=2, amount=1000, currency="ETB", paid_amount=600),
        )

    # paid_amount < 0 -> rejected
    with pytest.raises(ValidationError):
        CreateEventResult(
            type="create_event",
            event_type="sale",
            data=EventData(
                item="shirts",
                quantity=2,
                amount=1000,
                customer="Abebe",
                paid_amount=-10,
            ),
        )

    # paid_amount > amount -> rejected
    with pytest.raises(ValidationError):
        CreateEventResult(
            type="create_event",
            event_type="sale",
            data=EventData(
                item="shirts",
                quantity=2,
                amount=1000,
                customer="Abebe",
                paid_amount=1200,
            ),
        )

    # paid_amount == amount without customer -> valid (unpaid == 0)
    fully_paid = CreateEventResult(
        type="create_event",
        event_type="sale",
        data=EventData(item="shirts", quantity=2, amount=1000, paid_amount=1000),
    )
    assert fully_paid.data.paid_amount == 1000


def test_schema_recent_event_sanitization_and_invalid_ignored_without_422() -> None:
    # Valid recent_event with extra fields ignored and whitespace trimmed
    ctx = InterpretContext.model_validate(
        {
            "recent_event": {
                "id": "  ev-42  ",
                "event_type": "SALE",
                "item": "  shirts  ",
                "quantity": 3,
                "amount": 1500,
                "unit_price": 500,
                "currency": "birr",
                "customer": "  Abebe  ",
                "paid_amount": 600,
                "date": "2026-04-12T10:30:00Z",
                "extra_ignored": "drop me",
            }
        }
    )
    assert ctx.recent_event is not None
    assert ctx.recent_event.id == "ev-42"
    assert ctx.recent_event.event_type == "sale"
    assert ctx.recent_event.item == "shirts"
    assert ctx.recent_event.currency == "ETB"
    assert ctx.recent_event.customer == "Abebe"
    assert ctx.recent_event.paid_amount == 600
    assert ctx.recent_event.date == "2026-04-12"

    # Invalid recent_event shapes are silently ignored (never 422)
    client = _client()
    bad_payloads: list[object] = [
        "not-a-dict",
        123,
        [],
        True,
        {},
        {"id": "", "event_type": "sale"},
        {"id": "x" * 200, "event_type": "sale"},
        {"id": "ev-1", "event_type": "bogus_type"},
        {"id": "ev-1", "event_type": "sale", "amount": "NaN"},
        {"id": "ev-1", "event_type": "sale", "amount": -50},
        {"id": "ev-1", "event_type": "sale", "quantity": True},
        {"id": "ev-1", "event_type": "sale", "amount": 500, "paid_amount": 600},
    ]
    for bad in bad_payloads:
        parsed_ctx = InterpretContext.model_validate({"recent_event": bad})
        assert parsed_ctx.recent_event is None
        res = client.post(
            "/interpret",
            json={
                "text": "I sold 2 shirts at 500 birr each",
                "language": "en",
                "context": {"recent_event": bad},
            },
        )
        assert res.status_code == 200
        assert res.json()["type"] == "create_event"


def test_schema_update_event_shape_and_internal_term_rejection() -> None:
    valid = UpdateEventResult(
        type="update_event",
        event_id="ev-1",
        event_type="sale",
        data=EventData(item="shirts", quantity=4, amount=2000, currency="ETB", customer="Abebe"),
        changes={
            "quantity": {"from": 3, "to": 4},
            "amount": {"from": 1500, "to": 2000},
            "customer": {"from": None, "to": "Abebe"},
        },
        message=(
            "Updated quantity from 3 to 4, amount from 1500 to 2000 ETB, "
            "and customer to Abebe."
        ),
    )
    dumped = valid.model_dump(mode="json", exclude_none=True)
    assert dumped["changes"]["customer"] == {"from": None, "to": "Abebe"}

    # Empty changes -> rejected
    with pytest.raises(ValidationError):
        UpdateEventResult(
            type="update_event",
            event_id="ev-1",
            event_type="sale",
            data=EventData(item="shirts", quantity=4, amount=2000, currency="ETB"),
            changes={},
            message="Updated nothing.",
        )

    # Disallowed field in changes -> rejected
    with pytest.raises(ValidationError):
        UpdateEventResult(
            type="update_event",
            event_id="ev-1",
            event_type="sale",
            data=EventData(item="shirts", quantity=4, amount=2000, currency="ETB"),
            changes={"unit_price": {"from": 500, "to": 600}},
            message="Updated price.",
        )

    # Internal term leaked into message -> rejected
    for bad_msg in (
        "Updated paid_amount to 600.",
        "Emitted update_event for event_id ev-1.",
        "Changed debt_payment amount.",
    ):
        with pytest.raises(ValidationError):
            UpdateEventResult(
                type="update_event",
                event_id="ev-1",
                event_type="sale",
                data=EventData(item="shirts", quantity=4, amount=2000, currency="ETB"),
                changes={"quantity": {"from": 3, "to": 4}},
                message=bad_msg,
            )


# ---------------------------------------------------------------------------
# 2. Credit sales and partial-payment interpretation (Section F)
# ---------------------------------------------------------------------------


def test_credit_sale_abebe_bought_shirts_on_credit() -> None:
    client = _client()
    body = _post(
        client,
        "Abebe bought 2 shirts at 500 each on credit",
        context={"known_items": ["shirts"]},
    )
    assert body == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 1000,
            "currency": "ETB",
            "customer": "Abebe",
            "paid_amount": 0,
        },
    }


@pytest.mark.parametrize(
    "text",
    [
        "Abebe bought 2 shirts at 500 each on credit",
        "Abebe bought 2 shirts at 500 each on tab",
        "I sold 2 shirts to Abebe at 500 each on credit",
        "I sold 2 shirts to Abebe at 500 each, he will pay later",
        "I sold 2 shirts at 500 each, Abebe will pay later",
        "I sold 2 shirts to Abebe at 500 each በዱቤ",
        "Abebe bought 2 shirts at 500 each ዱቤ",
    ],
)
def test_credit_sale_wording_variants(text: str) -> None:
    client = _client()
    body = _post(client, text, context={"known_items": ["shirts"]})
    assert body == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 1000,
            "currency": "ETB",
            "customer": "Abebe",
            "paid_amount": 0,
        },
    }


def test_amharic_credit_sale_resolves_alias_to_known_stock() -> None:
    client = _client()
    body = _post(
        client,
        "ለአበበ 2 ሸሚዝ በዱቤ ሸጥኩ 500 ብር እያንዳንዱ",
        context={"known_items": ["shirts"]},
    )
    assert body == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 1000,
            "currency": "ETB",
            "customer": "አበበ",
            "paid_amount": 0,
        },
    }

    # Without customer -> asks who owes the remaining 1000 ETB
    missing_cust = _post(
        client,
        "2 ሸሚዝ በዱቤ ሸጥኩ 500 ብር እያንዳንዱ",
        context={"known_items": ["shirts"]},
    )
    assert missing_cust == {
        "type": "clarification",
        "question": "Who owes the remaining 1000 ETB?",
        "missing_fields": ["customer"],
    }


def test_partial_payment_sale_without_customer_clarifies_and_continues() -> None:
    client = _client()
    original = "I sold 2 shirts at 500 each, customer paid 600 and owes 400"

    turn1 = _post(client, original)
    assert turn1 == {
        "type": "clarification",
        "question": "Who owes the remaining 400 ETB?",
        "missing_fields": ["customer"],
    }
    assert "500" not in str(turn1["question"])

    # Continuation via context object
    turn2_ctx = _post(
        client,
        "Abebe",
        context={
            "original_text": original,
            "previous_result": {
                "type": "clarification",
                "missing_fields": ["customer"],
                "question": str(turn1["question"]),
            },
        },
    )
    expected = {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 1000,
            "currency": "ETB",
            "customer": "Abebe",
            "paid_amount": 600,
        },
    }
    assert turn2_ctx == expected

    # Continuation via frontend single-string wrapper
    wrapper = (
        f"Original user statement: {original}\n"
        f"Clarification question: {turn1['question']}\n"
        "Missing fields: customer\n"
        "User clarification answer: Abebe\n"
        "Resolve the original request using the clarification answer."
    )
    turn2_wrapper = _post(client, wrapper)
    assert turn2_wrapper == expected


@pytest.mark.parametrize(
    "text",
    [
        "I sold 2 shirts at 500 each, Abebe paid 600 and owes 400",
        "I sold 2 shirts at 500 each to Abebe, he paid 600 and owes the rest",
        "I sold 2 shirts at 500 each, Abebe paid 600 and owes the rest",
        "I sold 2 shirts for 1000 birr total, Abebe paid 600 and owes 400",
    ],
)
def test_partial_payment_sale_with_customer_completes_directly(text: str) -> None:
    client = _client()
    body = _post(client, text)
    assert body == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 1000,
            "currency": "ETB",
            "customer": "Abebe",
            "paid_amount": 600,
        },
    }


@pytest.mark.parametrize(
    "text",
    [
        "I sold 2 shirts at 500 each, customer paid 600 and owes 500",
        "I sold 2 shirts at 500 each, Abebe paid 600 and owes 300",
        "I sold 2 shirts at 500 each, Abebe paid 1200 and owes 0",
        "I sold 2 shirts at 500 each, Abebe paid 1200",
    ],
)
def test_partial_payment_math_mismatch_asks_clarification(text: str) -> None:
    client = _client()
    body = _post(client, text)
    assert body["type"] == "clarification"
    assert body["missing_fields"] == ["amount"]
    assert "data" not in body
    assert "which amount is right" not in str(body["question"]).lower()


def test_credit_sale_without_customer_continuation_completes() -> None:
    client = _client()
    original = "I sold 2 shirts at 500 each on credit"
    turn1 = _post(client, original)
    assert turn1 == {
        "type": "clarification",
        "question": "Who owes the remaining 1000 ETB?",
        "missing_fields": ["customer"],
    }
    turn2 = _post(
        client,
        "It was Abebe",
        context={
            "original_text": original,
            "previous_result": {
                "type": "clarification",
                "missing_fields": ["customer"],
                "question": str(turn1["question"]),
            },
        },
    )
    assert turn2 == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 1000,
            "currency": "ETB",
            "customer": "Abebe",
            "paid_amount": 0,
        },
    }


# ---------------------------------------------------------------------------
# 3. Debt repayments (debt_payment) and plain debts (customer_debt)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected_customer", "expected_amount", "expected_currency"),
    [
        ("Abebe paid me 400 birr for the shirts", "Abebe", 400, "ETB"),
        ("Abebe paid back 400 birr", "Abebe", 400, "ETB"),
        ("Abebe paid me back 400 birr", "Abebe", 400, "ETB"),
        ("Abebe settled 400 of his debt", "Abebe", 400, "ETB"),
        ("Abebe repaid 400 birr", "Abebe", 400, "ETB"),
        ("Abebe 400 ብር ከፈለኝ", "Abebe", 400, "ETB"),
        ("አበበ 400 ብር ከፈለኝ", "አበበ", 400, "ETB"),
        ("አበበ 400 ብር መለሰ", "አበበ", 400, "ETB"),
    ],
)
def test_debt_repayments_create_debt_payment_never_sale(
    text: str,
    expected_customer: str,
    expected_amount: int,
    expected_currency: str,
) -> None:
    client = _client()
    body = _post(client, text, context={"known_items": ["shirts"]})
    assert body == {
        "type": "create_event",
        "event_type": "debt_payment",
        "data": {
            "customer": expected_customer,
            "amount": expected_amount,
            "currency": expected_currency,
        },
    }


def test_debt_repayment_foreign_currency_asks_rate_and_converts() -> None:
    client = _client()
    asked = _post(client, "Abebe repaid me 400 USD", context={"known_items": ["shirts"]})
    assert asked["type"] == "clarification"
    assert asked["missing_fields"] == ["exchange_rate"]
    assert "400 USD" in str(asked["question"])

    converted = _post(
        client,
        "Abebe repaid me 400 USD at 120 ETB/USD",
        context={"known_items": ["shirts"]},
    )
    assert converted == {
        "type": "create_event",
        "event_type": "debt_payment",
        "data": {
            "customer": "Abebe",
            "amount": 48000,
            "currency": "ETB",
            "original_amount": 400,
            "original_currency": "USD",
            "exchange_rate": 120,
        },
    }


def test_debt_repayment_missing_fields_never_asks_for_item_quantity() -> None:
    client = _client()

    no_customer = _post(client, "paid me 400 birr for the shirts")
    assert no_customer["type"] == "clarification"
    assert no_customer["missing_fields"] == ["customer"]
    assert "how many" not in str(no_customer["question"]).lower()
    assert "quantity" not in no_customer["missing_fields"]  # type: ignore[operator]

    no_amount = _post(client, "Abebe paid back his debt")
    assert no_amount["type"] == "clarification"
    assert no_amount["missing_fields"] == ["amount"]
    assert "how many" not in str(no_amount["question"]).lower()
    assert "quantity" not in no_amount["missing_fields"]  # type: ignore[operator]

    # Answering the missing customer completes the debt_payment
    completed = _post(
        client,
        "Abebe",
        context={
            "original_text": "paid me 400 birr for the shirts",
            "previous_result": {
                "type": "clarification",
                "missing_fields": ["customer"],
                "question": str(no_customer["question"]),
            },
        },
    )
    assert completed == {
        "type": "create_event",
        "event_type": "debt_payment",
        "data": {"customer": "Abebe", "amount": 400, "currency": "ETB"},
    }


def test_plain_debts_remain_customer_debt() -> None:
    client = _client()
    assert _post(client, "Abebe owes me 300") == {
        "type": "create_event",
        "event_type": "customer_debt",
        "data": {
            "customer": "Abebe",
            "amount": 300,
            "direction": "owed_to_business",
            "currency": "ETB",
        },
    }
    assert _post(client, "I bought 5 shirts on credit from Kebede for 1000 birr total") == {
        "type": "create_event",
        "event_type": "customer_debt",
        "data": {
            "customer": "Kebede",
            "amount": 1000,
            "direction": "owed_by_business",
            "currency": "ETB",
        },
    }


# ---------------------------------------------------------------------------
# 4. Follow-up corrections using context.recent_event (Section E)
# ---------------------------------------------------------------------------


_RECENT_SALE: dict[str, object] = {
    "id": "evt-sale-1",
    "event_type": "sale",
    "item": "shirts",
    "quantity": 3,
    "amount": 1500,
    "unit_price": 500,
    "currency": "ETB",
}


@pytest.mark.parametrize(
    ("text", "expected_qty", "expected_amount"),
    [
        ("no, I meant 4", 4, 2000),
        ("make it 4", 4, 2000),
        ("it was 4 shirts", 4, 2000),
        ("sorry, 5 not 3", 5, 2500),
        ("አይ 4 ነው", 4, 2000),
    ],
)
def test_followup_quantity_corrections_keep_unit_price_and_recompute_amount(
    text: str,
    expected_qty: int,
    expected_amount: int,
) -> None:
    client = _client()
    body = _post(client, text, context={"recent_event": _RECENT_SALE})
    assert body["type"] == "update_event"
    assert body["event_id"] == "evt-sale-1"
    assert body["event_type"] == "sale"
    assert body["data"] == {
        "item": "shirts",
        "quantity": expected_qty,
        "amount": expected_amount,
        "currency": "ETB",
    }
    assert body["changes"] == {
        "quantity": {"from": 3, "to": expected_qty},
        "amount": {"from": 1500, "to": expected_amount},
    }
    assert isinstance(body["message"], str) and body["message"]
    assert "unit_price" not in body["data"]  # type: ignore[operator]


def test_followup_unit_price_and_total_corrections() -> None:
    client = _client()

    unit_res = _post(client, "actually 600 each", context={"recent_event": _RECENT_SALE})
    assert unit_res["type"] == "update_event"
    assert unit_res["event_id"] == "evt-sale-1"
    assert unit_res["data"] == {
        "item": "shirts",
        "quantity": 3,
        "amount": 1800,
        "currency": "ETB",
    }
    assert unit_res["changes"] == {"amount": {"from": 1500, "to": 1800}}

    total_res = _post(client, "the total was 2000", context={"recent_event": _RECENT_SALE})
    assert total_res["type"] == "update_event"
    assert total_res["event_id"] == "evt-sale-1"
    assert total_res["data"] == {
        "item": "shirts",
        "quantity": 3,
        "amount": 2000,
        "currency": "ETB",
    }
    assert total_res["changes"] == {"amount": {"from": 1500, "to": 2000}}

    # Works even when recent_event omits unit_price (derived from amount / quantity)
    no_unit_price_recent = {k: v for k, v in _RECENT_SALE.items() if k != "unit_price"}
    derived_res = _post(client, "no, I meant 4", context={"recent_event": no_unit_price_recent})
    assert derived_res["type"] == "update_event"
    assert derived_res["data"]["quantity"] == 4  # type: ignore[index]
    assert derived_res["data"]["amount"] == 2000  # type: ignore[index]


def test_followup_customer_and_paid_amount_corrections() -> None:
    client = _client()

    cust_res = _post(client, "it was Abebe", context={"recent_event": _RECENT_SALE})
    assert cust_res["type"] == "update_event"
    assert cust_res["event_id"] == "evt-sale-1"
    assert cust_res["data"] == {
        "item": "shirts",
        "quantity": 3,
        "amount": 1500,
        "currency": "ETB",
        "customer": "Abebe",
    }
    assert cust_res["changes"] == {"customer": {"from": None, "to": "Abebe"}}

    # Paid amount update when customer already exists
    recent_with_customer = {**_RECENT_SALE, "customer": "Abebe"}
    paid_res = _post(client, "he paid 1000", context={"recent_event": recent_with_customer})
    assert paid_res["type"] == "update_event"
    assert paid_res["data"]["paid_amount"] == 1000  # type: ignore[index]
    assert paid_res["changes"] == {"paid_amount": {"from": None, "to": 1000}}
    assert "paid_amount" not in str(paid_res["message"]).lower()

    # Paid amount update with unpaid > 0 and no customer asks who owes remaining
    missing_cust = _post(client, "he paid 1000", context={"recent_event": _RECENT_SALE})
    assert missing_cust == {
        "type": "clarification",
        "question": "Who owes the remaining 500 ETB?",
        "missing_fields": ["customer"],
    }

    # Switching an unpaid sale to paid in full
    recent_credit = {**_RECENT_SALE, "customer": "Abebe", "paid_amount": 0}
    full_res = _post(client, "actually he paid in full", context={"recent_event": recent_credit})
    assert full_res["type"] == "update_event"
    assert full_res["data"]["paid_amount"] == 1500  # type: ignore[index]
    assert full_res["changes"] == {"paid_amount": {"from": 0, "to": 1500}}


def test_followup_ambiguous_or_empty_correction_returns_clarification() -> None:
    client = _client()

    # Ambiguous currency amount on multi-item sale -> asks Total or Each
    ambig = _post(client, "no, I meant 600 birr", context={"recent_event": _RECENT_SALE})
    assert ambig["type"] == "clarification"
    assert ambig["missing_fields"] == ["amount_scope"]
    assert ambig["options"] == ["Total", "Each"]

    # Rejection without replacement -> asks what to change
    empty = _post(client, "no, that is wrong", context={"recent_event": _RECENT_SALE})
    assert empty["type"] == "clarification"
    assert empty["missing_fields"] == ["intent"]


def test_followup_complete_new_event_and_query_stay_normal_with_recent_event() -> None:
    client = _client()

    new_sale = _post(
        client,
        "I sold 2 belts at 300 each",
        context={"recent_event": _RECENT_SALE},
    )
    assert new_sale == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "belts", "quantity": 2, "amount": 600, "currency": "ETB"},
    }

    new_repayment = _post(
        client,
        "Abebe paid me 400 birr",
        context={"recent_event": _RECENT_SALE},
    )
    assert new_repayment == {
        "type": "create_event",
        "event_type": "debt_payment",
        "data": {"customer": "Abebe", "amount": 400, "currency": "ETB"},
    }

    query = _post(
        client,
        "How much did I sell today?",
        context={"recent_event": _RECENT_SALE},
    )
    assert query == {"type": "query", "query": "How much did I sell today?"}

    # Pending clarification takes precedence over recent_event
    pending = _post(
        client,
        "500 each",
        context={
            "original_text": "I sold 2 belts",
            "previous_result": {
                "type": "clarification",
                "missing_fields": ["amount"],
                "question": "How much was the sale?",
            },
            "recent_event": _RECENT_SALE,
        },
    )
    assert pending == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "belts", "quantity": 2, "amount": 1000, "currency": "ETB"},
    }


def test_without_recent_event_keeps_backward_compatible_behavior() -> None:
    client = _client()
    body = _post(client, "no, I meant 4")
    assert body["type"] == "clarification"
    assert body["missing_fields"] == ["quantity", "amount"]
    assert "4" in str(body["question"])


def test_llm_update_event_validation_and_event_id_guard() -> None:
    recent = RecentEvent.model_validate(_RECENT_SALE)

    class MatchingUpdateLLM:
        def interpret(self, text: str, language: str) -> Draft:
            return Draft(
                kind="update_event",
                event_id="evt-sale-1",
                event_type="sale",
                quantity=Decimal(4),
            )

    # Valid LLM update grounded in text & matching recent_event.id
    ok = interpret_text(
        "bump count to 4 please",
        "en",
        provider=MatchingUpdateLLM(),
        recent_event=recent,
    ).model_dump(mode="json", exclude_none=True)
    assert ok["type"] == "update_event"
    assert ok["event_id"] == "evt-sale-1"
    assert ok["data"]["quantity"] == 4
    assert ok["data"]["amount"] == 2000

    # Without recent_event, LLM update_event is NEVER emitted
    no_recent = interpret_text(
        "bump count to 4 please",
        "en",
        provider=MatchingUpdateLLM(),
    ).model_dump(mode="json", exclude_none=True)
    assert no_recent["type"] == "clarification"

    # Mismatched event_id is NEVER emitted
    class WrongIdUpdateLLM:
        def interpret(self, text: str, language: str) -> Draft:
            return Draft(
                kind="update_event",
                event_id="evt-other-999",
                event_type="sale",
                quantity=Decimal(4),
            )

    wrong_id = interpret_text(
        "bump count to 4 please",
        "en",
        provider=WrongIdUpdateLLM(),
        recent_event=recent,
    ).model_dump(mode="json", exclude_none=True)
    assert wrong_id["type"] == "clarification"

    # LLMRaw accepts update_event, debt_payment, paid_amount, note
    raw = LLMRaw.model_validate(
        {
            "kind": "create_event",
            "event_type": "debt_payment",
            "customer": "Abebe",
            "amount": 400,
            "currency": "ETB",
            "note": "partial repayment",
        }
    )
    assert raw.event_type == "debt_payment"
    assert raw.note == "partial repayment"
