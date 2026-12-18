"""Tests for Batch 6 (EO-10): bulk wipe confirmation and container+scope continuation fix."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.interpreter.continuation import Continuation
from app.interpreter.rules import detect_bulk_delete_scope
from app.interpreter.service import interpret_text
from app.main import create_app
from app.schemas.requests import RecentEvent
from app.schemas.responses import BulkDeleteResult


def _interpret(
    text: str,
    *,
    language: str = "en",
    continuation: Continuation | None = None,
    recent_event: RecentEvent | None = None,
    recent_events: list[RecentEvent] | None = None,
) -> dict[str, object]:
    return interpret_text(
        text,
        language,
        continuation=continuation,
        recent_event=recent_event,
        recent_events=recent_events,
    ).model_dump(mode="json", exclude_none=True)


def _client() -> TestClient:
    return TestClient(create_app(provider=None))


def _post(
    client: TestClient,
    text: str,
    *,
    language: str = "en",
    context: dict[str, object] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {"text": text, "language": language}
    if context is not None:
        payload["context"] = context
    resp = client.post("/interpret", json=payload)
    assert resp.status_code == 200
    return resp.json()


# ---------------------------------------------------------------------------
# Task 1: Extra confirmation before wiping/clearing all records
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("delete all my records", "en"),
        ("delete all records", "en"),
        ("clear everything", "en"),
        ("wipe everything", "en"),
        ("reset my data", "en"),
        ("reset all my data", "en"),
        ("clear all my data", "en"),
        ("delete everything", "en"),
        ("wipe all my records", "en"),
        ("erase all my records", "en"),
        ("remove all my records", "en"),
        ("clear all records", "en"),
        ("ሁሉንም መዝገቦቼን ሰርዝ", "am"),
        ("ሁሉንም መዝገቦች ሰርዝ", "am"),
        ("ሁሉንም አጥፋ", "am"),
        ("ሁሉንም ሰርዝ", "am"),
        ("ሁሉንም ዳታ አጥፋ", "am"),
        ("ሁሉንም ዳታ ሰርዝ", "am"),
        ("መዝገቦቼን ሁሉ ሰርዝ", "am"),
    ],
)
def test_bulk_wipe_all_first_turn_always_asks_confirmation(
    text: str,
    language: str,
) -> None:
    result = _interpret(text, language=language)
    assert result == {
        "type": "clarification",
        "question": (
            "Are you sure you want to delete ALL of your active records? "
            "Reply 'Yes, delete all' to confirm or 'Cancel' to abort."
        ),
        "missing_fields": ["bulk_delete_confirmation"],
        "options": ["Yes, delete all", "Cancel"],
    }


@pytest.mark.parametrize(
    ("text", "language", "expected_scope", "expected_label"),
    [
        ("wipe all my sales", "en", "sale", "sales"),
        ("delete all my sales", "en", "sale", "sales"),
        ("clear all sales", "en", "sale", "sales"),
        ("remove all sales", "en", "sale", "sales"),
        ("ሁሉንም ሽያጮቼን ሰርዝ", "am", "sale", "sales"),
        ("ሁሉንም ሽያጭ አጥፋ", "am", "sale", "sales"),
        ("delete all my expenses", "en", "expense", "expenses"),
        ("wipe all expenses", "en", "expense", "expenses"),
        ("clear all my expenses", "en", "expense", "expenses"),
        ("ሁሉንም ወጪዎቼን ሰርዝ", "am", "expense", "expenses"),
        ("delete all my purchases", "en", "purchase", "purchases"),
        ("wipe all purchases", "en", "purchase", "purchases"),
        ("clear all purchases", "en", "purchase", "purchases"),
        ("ሁሉንም ግዢዎቼን ሰርዝ", "am", "purchase", "purchases"),
        ("delete all my debts", "en", "customer_debt", "customer debts"),
        ("wipe all debts", "en", "customer_debt", "customer debts"),
        ("clear all customer debts", "en", "customer_debt", "customer debts"),
        ("delete all inventory adjustments", "en", "inventory_adjustment", "inventory adjustments"),
        ("clear all stock adjustments", "en", "inventory_adjustment", "inventory adjustments"),
    ],
)
def test_bulk_wipe_scoped_first_turn_always_asks_confirmation(
    text: str,
    language: str,
    expected_scope: str,
    expected_label: str,
) -> None:
    assert detect_bulk_delete_scope(text) == expected_scope
    result = _interpret(text, language=language)
    confirm_opt = f"Yes, delete all {expected_label}"
    assert result == {
        "type": "clarification",
        "question": (
            f"Are you sure you want to delete ALL of your active {expected_label} records? "
            f"Reply '{confirm_opt}' to confirm or 'Cancel' to abort."
        ),
        "missing_fields": ["bulk_delete_confirmation"],
        "options": [confirm_opt, "Cancel"],
    }


@pytest.mark.parametrize(
    "cancel_reply",
    [
        "cancel",
        "Cancel",
        "Cancel!",
        "no",
        "No.",
        "nope",
        "never mind",
        "nevermind",
        "stop",
        "abort",
        "don't",
        "do not",
        "keep them",
        "keep my records",
        "አይ",
        "ተወው",
        "አታጥፋ",
        "ይቅር",
    ],
)
def test_bulk_wipe_cancel_replies_return_info_clarification(cancel_reply: str) -> None:
    original = "delete all my records"
    turn1 = _interpret(original)
    result = _interpret(
        cancel_reply,
        continuation=Continuation(
            original_text=original,
            missing_fields=("bulk_delete_confirmation",),
            question=str(turn1["question"]),
        ),
    )
    assert result == {
        "type": "clarification",
        "question": "Bulk delete cancelled. Your records were not changed.",
        "missing_fields": ["intent"],
        "reply_kind": "info",
    }


@pytest.mark.parametrize(
    "confirm_reply",
    [
        "Yes, delete all",
        "yes delete all",
        "Yes, delete all!",
        "confirm",
        "confirm delete",
        "confirm delete all",
        "yes",
        "yes please",
        "delete all",
        "አዎ",
        "አዎ ሁሉንም አጥፋ",
        "አዎ ሰርዝ",
        "አዎ አጥፋ",
    ],
)
def test_bulk_wipe_all_explicit_confirm_returns_bulk_delete_result(confirm_reply: str) -> None:
    original = "delete all my records"
    turn1 = _interpret(original)
    typed = interpret_text(
        confirm_reply,
        continuation=Continuation(
            original_text=original,
            missing_fields=("bulk_delete_confirmation",),
            question=str(turn1["question"]),
        ),
    )
    assert isinstance(typed, BulkDeleteResult)
    assert typed.type == "bulk_delete"
    assert typed.scope == "all"
    assert typed.event_types is None
    assert typed.confirmed is True


@pytest.mark.parametrize(
    ("original", "confirm_reply", "expected_scope", "expected_event_types"),
    [
        ("wipe all my sales", "Yes, delete all sales", "sale", ["sale"]),
        ("delete all my sales", "yes delete all sales", "sale", ["sale"]),
        ("ሁሉንም ሽያጮቼን ሰርዝ", "አዎ አጥፋ", "sale", ["sale"]),
        ("delete all my expenses", "Yes, delete all expenses", "expense", ["expense"]),
        ("clear all purchases", "Yes, delete all purchases", "purchase", ["purchase"]),
        ("wipe all debts", "Yes, delete all debts", "customer_debt", ["customer_debt"]),
        (
            "clear all customer debts",
            "Yes, delete all customer debts",
            "customer_debt",
            ["customer_debt"],
        ),
        (
            "delete all inventory adjustments",
            "Yes, delete all inventory adjustments",
            "inventory_adjustment",
            ["inventory_adjustment"],
        ),
    ],
)
def test_bulk_wipe_scoped_confirm_returns_exact_scope_and_event_types(
    original: str,
    confirm_reply: str,
    expected_scope: str,
    expected_event_types: list[str],
) -> None:
    turn1 = _interpret(original)
    typed = interpret_text(
        confirm_reply,
        continuation=Continuation(
            original_text=original,
            missing_fields=("bulk_delete_confirmation",),
            question=str(turn1["question"]),
        ),
    )
    assert isinstance(typed, BulkDeleteResult)
    assert typed.type == "bulk_delete"
    assert typed.scope == expected_scope
    assert typed.event_types == expected_event_types
    assert typed.confirmed is True


@pytest.mark.parametrize("unclear_reply", ["maybe", "hmm", "what?", "not sure", "wait"])
def test_bulk_wipe_unclear_reply_reasks_without_deleting(unclear_reply: str) -> None:
    original = "wipe all my sales"
    turn1 = _interpret(original)
    turn2 = _interpret(
        unclear_reply,
        continuation=Continuation(
            original_text=original,
            missing_fields=("bulk_delete_confirmation",),
            question=str(turn1["question"]),
        ),
    )
    assert turn2 == turn1
    assert turn2["type"] == "clarification"
    assert turn2["missing_fields"] == ["bulk_delete_confirmation"]
    assert turn2["options"] == ["Yes, delete all sales", "Cancel"]


def test_bulk_wipe_frontend_block_confirm_cancel_and_reask_then_confirm() -> None:
    client = _client()

    turn1 = _post(client, "delete all my records")
    assert turn1["type"] == "clarification"
    assert turn1["missing_fields"] == ["bulk_delete_confirmation"]

    confirm_block = (
        "Original user statement: delete all my records\n"
        f"Clarification question: {turn1['question']}\n"
        "Missing fields: bulk_delete_confirmation\n"
        "User clarification answer: Yes, delete all"
    )
    confirmed = _post(client, confirm_block)
    assert confirmed == {
        "type": "bulk_delete",
        "scope": "all",
        "confirmed": True,
    }

    cancel_block = (
        "Original user statement: delete all my records\n"
        f"Clarification question: {turn1['question']}\n"
        "Missing fields: bulk_delete_confirmation\n"
        "User clarification answer: Cancel"
    )
    cancelled = _post(client, cancel_block)
    assert cancelled == {
        "type": "clarification",
        "question": "Bulk delete cancelled. Your records were not changed.",
        "missing_fields": ["intent"],
        "reply_kind": "info",
    }

    accumulated_confirm_block = (
        "Original user statement: wipe all my sales\n"
        "Clarification question: Are you sure you want to delete ALL of your active sales "
        "records? Reply 'Yes, delete all sales' to confirm or 'Cancel' to abort.\n"
        "Missing fields: bulk_delete_confirmation\n"
        "User clarification answer: maybe. Yes, delete all sales"
    )
    accumulated = _post(client, accumulated_confirm_block)
    assert accumulated == {
        "type": "bulk_delete",
        "scope": "sale",
        "event_types": ["sale"],
        "confirmed": True,
    }


@pytest.mark.parametrize(
    "single_delete_text",
    [
        "delete my last sale",
        "delete that record",
        "undo my last sale",
        "cancel the shirt sale",
        "remove 5 shirts",
    ],
)
def test_single_record_deletes_are_not_bulk_wipes(single_delete_text: str) -> None:
    assert detect_bulk_delete_scope(single_delete_text) is None
    recent_sale = RecentEvent(
        id="evt-1",
        event_type="sale",
        item="shirt",
        quantity=2,
        amount=600,
        currency="ETB",
    )
    result = _interpret(single_delete_text, recent_event=recent_sale, recent_events=[recent_sale])
    assert result["type"] != "bulk_delete"
    if result["type"] == "clarification":
        assert result["missing_fields"] != ["bulk_delete_confirmation"]


def test_bulk_wipe_not_hijacked_by_recent_event_followup() -> None:
    recent_sale = RecentEvent(
        id="evt-1",
        event_type="sale",
        item="shirt",
        quantity=2,
        amount=600,
        currency="ETB",
    )
    result = _interpret("delete all my records", recent_event=recent_sale)
    assert result["type"] == "clarification"
    assert result["missing_fields"] == ["bulk_delete_confirmation"]


# ---------------------------------------------------------------------------
# Task 2: 3-turn container + amount_scope continuation fix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_question", [True, False])
def test_container_3turn_24_per_crate_then_total_and_each(with_question: bool) -> None:
    original = "sold 2 crates of soda for 800"
    turn1 = _interpret(original)
    assert turn1["type"] == "clarification"
    assert turn1["missing_fields"] == ["quantity"]

    turn2 = _interpret(
        "24 per crate",
        continuation=Continuation(
            original_text=original,
            missing_fields=("quantity",),
            question=str(turn1["question"]),
        ),
    )
    assert turn2 == {
        "type": "clarification",
        "question": "Is 800 the total for all 48 soda, or 800 per soda?",
        "missing_fields": ["amount_scope"],
        "options": ["Total", "Each"],
    }

    q = str(turn2["question"]) if with_question else None

    turn3_total = _interpret(
        "24 per crate. Total",
        continuation=Continuation(
            original_text=original,
            missing_fields=("amount_scope",),
            question=q,
        ),
    )
    assert turn3_total == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "soda",
            "quantity": 48,
            "amount": 800,
            "currency": "ETB",
        },
    }

    turn3_each = _interpret(
        "24 per crate. Each",
        continuation=Continuation(
            original_text=original,
            missing_fields=("amount_scope",),
            question=q,
        ),
    )
    assert turn3_each == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "soda",
            "quantity": 48,
            "amount": 38400,
            "currency": "ETB",
        },
    }


@pytest.mark.parametrize("with_question", [True, False])
def test_container_3turn_record_as_2_then_total_and_each(with_question: bool) -> None:
    original = "sold 2 crates of soda for 800"
    turn2 = _interpret(
        "Record as 2",
        continuation=Continuation(
            original_text=original,
            missing_fields=("quantity",),
        ),
    )
    assert turn2 == {
        "type": "clarification",
        "question": "Is 800 the total for all 2 soda, or 800 per soda?",
        "missing_fields": ["amount_scope"],
        "options": ["Total", "Each"],
    }

    q = str(turn2["question"]) if with_question else None

    turn3_total = _interpret(
        "Record as 2. Total",
        continuation=Continuation(
            original_text=original,
            missing_fields=("amount_scope",),
            question=q,
        ),
    )
    assert turn3_total == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "soda",
            "quantity": 2,
            "amount": 800,
            "currency": "ETB",
        },
    }

    turn3_each = _interpret(
        "Record as 2. Each",
        continuation=Continuation(
            original_text=original,
            missing_fields=("amount_scope",),
            question=q,
        ),
    )
    assert turn3_each == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "soda",
            "quantity": 2,
            "amount": 1600,
            "currency": "ETB",
        },
    }


@pytest.mark.parametrize(
    ("combined_answer", "expected_qty", "expected_amount"),
    [
        ("24 per crate. Total", 48, 800),
        ("24 per crate. Each", 48, 38400),
        ("24 per crate, Total", 48, 800),
        ("24 per crate, Each", 48, 38400),
        ("24 per crate\nTotal", 48, 800),
        ("Record as 2. Total", 2, 800),
        ("Record as 2. Each", 2, 1600),
        ("48 total. Total", 48, 800),
        ("48 total. Each", 48, 38400),
        ("48. Total", 48, 800),
        ("24 each. Total", 48, 800),
    ],
)
def test_container_3turn_frontend_block_variants(
    combined_answer: str,
    expected_qty: int,
    expected_amount: int,
) -> None:
    block = (
        "Original user statement: sold 2 crates of soda for 800\n"
        f"Clarification question: Is 800 the total for all {expected_qty} soda, "
        "or 800 per soda?\n"
        "Missing fields: amount_scope\n"
        f"User clarification answer: {combined_answer}"
    )
    result = _interpret(block)
    assert result == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "soda",
            "quantity": expected_qty,
            "amount": expected_amount,
            "currency": "ETB",
        },
    }


def test_per_container_count_never_treated_as_competing_price() -> None:
    # Even if amount_scope is pending and only "24 per crate" is replayed,
    # 24 must NEVER compete with 800 as a conflicting money amount.
    res = _interpret(
        "24 per crate",
        continuation=Continuation(
            original_text="sold 2 crates of soda for 800",
            missing_fields=("amount_scope",),
            question="Is 800 the total for all 48 soda, or 800 per soda?",
        ),
    )
    assert res == {
        "type": "clarification",
        "question": "Is 800 the total for all 48 soda, or 800 per soda?",
        "missing_fields": ["amount_scope"],
        "options": ["Total", "Each"],
    }

    # Even if original was already expanded to 48 soda and "24 per crate. Total" arrives,
    # 24 per crate is ignored as a container count, not parsed as a competing price.
    expanded_res = _interpret(
        "24 per crate. Total",
        continuation=Continuation(
            original_text="sold 48 soda for 800",
            missing_fields=("amount_scope",),
            question="Is 800 the total for all 48 soda, or 800 per soda?",
        ),
    )
    assert expanded_res == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "soda",
            "quantity": 48,
            "amount": 800,
            "currency": "ETB",
        },
    }
