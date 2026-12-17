"""Tests for Batch 3 edge cases:
1. Refunds and returns (first-class ``sale_return`` event type).
2. Prices with decimals or missing currency symbols / prepositions.
3. Zero-quantity asks (0, 0.0, "zero", "ዜሮ") with amount preservation.
4. Midnight boundary in Africa/Addis_Ababa (UTC+3) and date-call audit.
"""

from __future__ import annotations

import ast
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.interpreter import normalization
from app.interpreter.continuation import Continuation
from app.interpreter.raw import Draft
from app.interpreter.service import interpret_text
from app.main import create_app
from app.schemas.requests import RecentEvent
from app.schemas.responses import CreateEventResult, EventData


def _client(provider: Any = None) -> TestClient:
    return TestClient(create_app(provider=provider, transcriber=None))


def _post(
    client: TestClient,
    text: str,
    *,
    language: str = "en",
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"text": text, "language": language}
    if context is not None:
        payload["context"] = context
    resp = client.post("/interpret", json=payload)
    assert resp.status_code == 200
    return resp.json()


def _run(
    text: str,
    *,
    language: str = "en",
    known_items: list[str] | None = None,
    recent_items: list[str] | None = None,
    known_items_total: int | None = None,
    continuation: Continuation | None = None,
    recent_event: RecentEvent | None = None,
    recent_events: list[RecentEvent] | None = None,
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
        recent_event=recent_event,
        recent_events=recent_events,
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
# 1. Refunds and returns (first-class sale_return event type)
# ---------------------------------------------------------------------------


def test_schema_sale_return_contract() -> None:
    valid = CreateEventResult(
        type="create_event",
        event_type="sale_return",
        data=EventData(
            item="shirts",
            quantity=2,
            amount=400,
            currency="ETB",
            customer="Abebe",
            unit="pcs",
            date="2026-12-17",
        ),
    )
    assert valid.model_dump(mode="json", exclude_none=True) == {
        "type": "create_event",
        "event_type": "sale_return",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 400,
            "currency": "ETB",
            "customer": "Abebe",
            "unit": "pcs",
            "date": "2026-12-17",
        },
    }

    # Missing required fields -> rejected
    for bad_data in (
        EventData(quantity=2, amount=400),
        EventData(item="   ", quantity=2, amount=400),
        EventData(item="shirts", quantity=0, amount=400),
        EventData(item="shirts", quantity=-1, amount=400),
        EventData(item="shirts", quantity=2, amount=0),
        EventData(item="shirts", quantity=2, amount=-50),
        EventData(item="shirts", quantity=2, amount=400, paid_amount=100),
        EventData(item="shirts", quantity=2, amount=400, reason="damaged"),
    ):
        with pytest.raises(ValidationError):
            CreateEventResult(type="create_event", event_type="sale_return", data=bad_data)


@pytest.mark.parametrize(
    ("text", "expected_data"),
    [
        (
            "customer returned 1 shirt and I gave back 200 birr",
            {"item": "shirt", "quantity": 1, "amount": 200, "currency": "ETB"},
        ),
        (
            "refund 200 birr for 1 shirt",
            {"item": "shirt", "quantity": 1, "amount": 200, "currency": "ETB"},
        ),
        (
            "customer brought back 1 shirt for 200",
            {"item": "shirt", "quantity": 1, "amount": 200, "currency": "ETB"},
        ),
        (
            "return 2 shirts for 400 total",
            {"item": "shirts", "quantity": 2, "amount": 400, "currency": "ETB"},
        ),
        (
            "Abebe returned 2 shirts for 400 birr total",
            {
                "item": "shirts",
                "quantity": 2,
                "amount": 400,
                "currency": "ETB",
                "customer": "Abebe",
            },
        ),
        (
            "customer returned 2 pairs of shoes for 500 each",
            {"item": "shoes", "quantity": 2, "amount": 1000, "currency": "ETB", "unit": "pairs"},
        ),
    ],
)
def test_sale_return_direct_english_phrasings(
    text: str,
    expected_data: dict[str, Any],
) -> None:
    payload = _run(text)
    assert payload == {
        "type": "create_event",
        "event_type": "sale_return",
        "data": expected_data,
    }


@pytest.mark.parametrize(
    ("text", "expected_item", "expected_qty", "expected_amount", "expected_customer"),
    [
        ("customer returned 2 shirts for 400 birr", "shirts", 2, 400, None),
        ("refunded 400 birr for 2 shirts", "shirts", 2, 400, None),
        ("Abebe returned 2 shirts for 400", "shirts", 2, 400, "Abebe"),
    ],
)
def test_sale_return_ambiguous_scope_and_total_each_followups(
    text: str,
    expected_item: str,
    expected_qty: int,
    expected_amount: int,
    expected_customer: str | None,
) -> None:
    turn1 = _run(text)
    assert turn1["type"] == "clarification"
    assert turn1["missing_fields"] == ["amount_scope"]
    assert turn1["options"] == ["Total", "Each"]
    assert "total refund" in turn1["question"].lower()
    assert "sale_return" not in turn1["question"].lower()

    total_turn = _run(_wrap_answer(text, turn1, "Total"))
    expected_total_data: dict[str, Any] = {
        "item": expected_item,
        "quantity": expected_qty,
        "amount": expected_amount,
        "currency": "ETB",
    }
    if expected_customer is not None:
        expected_total_data["customer"] = expected_customer
    assert total_turn == {
        "type": "create_event",
        "event_type": "sale_return",
        "data": expected_total_data,
    }

    each_turn = _run(_wrap_answer(text, turn1, "Each"))
    expected_each_data = dict(expected_total_data)
    expected_each_data["amount"] = expected_amount * expected_qty
    assert each_turn == {
        "type": "create_event",
        "event_type": "sale_return",
        "data": expected_each_data,
    }


def test_sale_return_missing_amount_clarifies_and_completes() -> None:
    original = "customer returned 2 shirts"
    turn1 = _run(original)
    assert turn1 == {
        "type": "clarification",
        "question": "How much did you refund for the 2 shirts?",
        "missing_fields": ["amount"],
    }

    # Answering with bare amount on qty=2 asks amount_scope, then "Total" completes
    turn2 = _run(_wrap_answer(original, turn1, "400"))
    assert turn2["type"] == "clarification"
    assert turn2["missing_fields"] == ["amount_scope"]
    assert turn2["options"] == ["Total", "Each"]

    # Answering with explicit total completes directly
    turn2_total = _run(_wrap_answer(original, turn1, "400 birr total"))
    assert turn2_total == {
        "type": "create_event",
        "event_type": "sale_return",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 400,
            "currency": "ETB",
        },
    }


def test_sale_return_ref_sale_resolves_against_recent_events_via_api() -> None:
    client = _client()
    recent_sales = [
        {
            "id": "evt-sale-2",
            "event_type": "sale",
            "item": "shoes",
            "quantity": 1,
            "amount": 1200,
            "currency": "ETB",
        },
        {
            "id": "evt-sale-1",
            "event_type": "sale",
            "item": "shirts",
            "quantity": 2,
            "amount": 400,
            "currency": "ETB",
            "customer": "Abebe",
        },
    ]

    # Matches shirt sale by item
    refund_shirt = _post(
        client,
        "refund the shirt sale",
        context={"recent_events": recent_sales},
    )
    assert refund_shirt == {
        "type": "create_event",
        "event_type": "sale_return",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 400,
            "currency": "ETB",
            "customer": "Abebe",
        },
    }

    cancel_shirt = _post(
        client,
        "cancel the shirt sale",
        context={"recent_events": recent_sales},
    )
    assert cancel_shirt == refund_shirt

    # "undo last sale" resolves to the most recent sale (shoes)
    undo_last = _post(
        client,
        "undo last sale",
        context={"recent_events": recent_sales},
    )
    assert undo_last == {
        "type": "create_event",
        "event_type": "sale_return",
        "data": {
            "item": "shoes",
            "quantity": 1,
            "amount": 1200,
            "currency": "ETB",
        },
    }

    # Also works if caller sends recent_event (singular)
    undo_single = _post(
        client,
        "undo last sale",
        context={"recent_event": recent_sales[1]},
    )
    assert undo_single == refund_shirt


@pytest.mark.parametrize(
    ("text", "expected_missing", "expected_phrase"),
    [
        ("refund the shirt sale", ["quantity", "amount"], "How many shirts were returned"),
        ("cancel the shirt sale", ["quantity", "amount"], "How many shirts were returned"),
        ("undo last sale", ["item", "quantity", "amount"], "Which item was returned"),
    ],
)
def test_sale_return_ref_sale_without_recent_events_clarifies_never_misclassifies(
    text: str,
    expected_missing: list[str],
    expected_phrase: str,
) -> None:
    payload = _run(text, recent_items=["shirts"])
    assert payload["type"] == "clarification"
    assert payload["missing_fields"] == expected_missing
    assert expected_phrase in payload["question"]
    assert "data" not in payload


@pytest.mark.parametrize(
    ("text", "expected_data"),
    [
        (
            "2 ሸሚዝ ተመለሰ 400 ብር ጠቅላላ",
            {"item": "shirts", "quantity": 2, "amount": 400, "currency": "ETB"},
        ),
        (
            "1 ሸሚዝ ተመለሰ እና 200 ብር ገንዘብ መለስኩ",
            {"item": "shirts", "quantity": 1, "amount": 200, "currency": "ETB"},
        ),
        (
            "ደንበኛ 2 ሸሚዝ መለሰ 400 ብር በጠቅላላ",
            {"item": "shirts", "quantity": 2, "amount": 400, "currency": "ETB"},
        ),
        (
            "አበበ 2 ሸሚዝ መለሰ 400 ብር ጠቅላላ",
            {"item": "shirts", "quantity": 2, "amount": 400, "currency": "ETB", "customer": "አበበ"},
        ),
        (
            "2 ሸሚዝ ተመላሽ 400 ብር ጠቅላላ",
            {"item": "shirts", "quantity": 2, "amount": 400, "currency": "ETB"},
        ),
    ],
)
def test_amharic_sale_returns_and_debt_repayment_preserved(
    text: str,
    expected_data: dict[str, Any],
) -> None:
    payload = _run(text, language="am", known_items=["shirts"])
    assert payload == {
        "type": "create_event",
        "event_type": "sale_return",
        "data": expected_data,
    }

    # Existing Amharic debt repayment (no item/qty) must remain debt_payment!
    debt = _run("አበበ 400 ብር መለሰ", language="am", known_items=["shirts"])
    assert debt == {
        "type": "create_event",
        "event_type": "debt_payment",
        "data": {"customer": "አበበ", "amount": 400, "currency": "ETB"},
    }


# ---------------------------------------------------------------------------
# 2. Prices with decimals or missing currency symbols / prepositions
# ---------------------------------------------------------------------------


def test_decimal_sale_with_for_and_scope_followups() -> None:
    original = "sold 2 shirts for 150.50"
    turn1 = _run(original)
    assert turn1["type"] == "clarification"
    assert turn1["missing_fields"] == ["amount_scope"]
    assert turn1["options"] == ["Total", "Each"]
    assert "150.50" in turn1["question"]

    total = _run(_wrap_answer(original, turn1, "Total"))
    assert total == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "shirts", "quantity": 2, "amount": 150.5, "currency": "ETB"},
    }

    each = _run(_wrap_answer(original, turn1, "Each"))
    assert each == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "shirts", "quantity": 2, "amount": 301, "currency": "ETB"},
    }


def test_decimal_bare_price_without_for_or_currency() -> None:
    # "sold 2 shirts 150.50" -> asks amount_scope, Total -> 150.5, Each -> 301
    sale_ambig = _run("sold 2 shirts 150.50")
    assert sale_ambig["type"] == "clarification"
    assert sale_ambig["missing_fields"] == ["amount_scope"]
    assert sale_ambig["options"] == ["Total", "Each"]
    assert "150.50" in sale_ambig["question"]
    assert _run(_wrap_answer("sold 2 shirts 150.50", sale_ambig, "Total")) == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "shirts", "quantity": 2, "amount": 150.5, "currency": "ETB"},
    }
    assert _run(_wrap_answer("sold 2 shirts 150.50", sale_ambig, "Each")) == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "shirts", "quantity": 2, "amount": 301, "currency": "ETB"},
    }

    # "bought 3 pens 12.75" -> asks amount_scope, Total -> 12.75, Each -> 38.25
    buy_ambig = _run("bought 3 pens 12.75")
    assert buy_ambig["type"] == "clarification"
    assert buy_ambig["missing_fields"] == ["amount_scope"]
    assert buy_ambig["options"] == ["Total", "Each"]
    assert _run(_wrap_answer("bought 3 pens 12.75", buy_ambig, "Total")) == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {"item": "pens", "quantity": 3, "amount": 12.75, "currency": "ETB"},
    }
    assert _run(_wrap_answer("bought 3 pens 12.75", buy_ambig, "Each")) == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {"item": "pens", "quantity": 3, "amount": 38.25, "currency": "ETB"},
    }


@pytest.mark.parametrize(
    ("text", "expected_event", "expected_data"),
    [
        (
            "sold 2 shirts 150.50 total",
            "sale",
            {"item": "shirts", "quantity": 2, "amount": 150.5, "currency": "ETB"},
        ),
        (
            "sold 1 shirt 150.50",
            "sale",
            {"item": "shirt", "quantity": 1, "amount": 150.5, "currency": "ETB"},
        ),
        (
            "bought 5 pens 12.75 each",
            "purchase",
            {"item": "pens", "quantity": 5, "amount": 63.75, "currency": "ETB"},
        ),
        (
            "bought 5 pens for 12.75 each",
            "purchase",
            {"item": "pens", "quantity": 5, "amount": 63.75, "currency": "ETB"},
        ),
        (
            "paid 45.25 transport",
            "expense",
            {"description": "transport", "amount": 45.25, "currency": "ETB"},
        ),
        (
            "paid 45.25 for transport",
            "expense",
            {"description": "transport", "amount": 45.25, "currency": "ETB"},
        ),
        # Exact Decimal math (no 0.30000000000000004 float artifact)
        (
            "bought 3 candies 0.10 each",
            "purchase",
            {"item": "candies", "quantity": 3, "amount": 0.3, "currency": "ETB"},
        ),
    ],
)
def test_decimal_and_missing_currency_direct_events(
    text: str,
    expected_event: str,
    expected_data: dict[str, Any],
) -> None:
    payload = _run(text)
    assert payload == {
        "type": "create_event",
        "event_type": expected_event,
        "data": expected_data,
    }


# ---------------------------------------------------------------------------
# 3. Zero-quantity asks (0, 0.0, "zero", "ዜሮ")
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "sold 0 shirts for 500",
        "bought 0 pens for 100",
        "sold 0 shirts for 500 total",
        "bought 0 pens for 12.75 each",
        "sold 0 shirts",
        "sold 0.0 shirts for 500 total",
        "sold zero shirts for 500 total",
        "customer returned 0 shirts for 400",
        "lost 0 shirts",
        "adjust stock shirts by 0",
    ],
)
def test_zero_quantity_clarifies_explicitly_with_quantity_only(text: str) -> None:
    payload = _run(text)
    assert payload["type"] == "clarification"
    assert payload["missing_fields"] == ["quantity"]
    assert "greater than zero" in payload["question"].lower()
    assert "data" not in payload


def test_zero_quantity_amharic_clarifies_in_amharic() -> None:
    for text in ("ዜሮ ሸሚዝ ሸጥኩ 500 ብር ጠቅላላ", "0 ሸሚዝ ሸጥኩ"):
        payload = _run(text, language="am")
        assert payload["type"] == "clarification"
        assert payload["missing_fields"] == ["quantity"]
        assert "ብዛቱ ከዜሮ በላይ መሆን አለበት" in payload["question"]


def test_zero_quantity_recovery_preserves_already_provided_amount() -> None:
    # "sold 0 shirts for 500" -> follow-up "2" preserves 500 -> "Total" saves 500
    orig1 = "sold 0 shirts for 500"
    t1 = _run(orig1)
    assert t1["missing_fields"] == ["quantity"]
    t2 = _run(_wrap_answer(orig1, t1, "2"))
    assert t2["type"] == "clarification"
    assert t2["missing_fields"] == ["amount_scope"]
    assert "500" in t2["question"]
    t3 = _run(_wrap_answer("sold 2 shirts for 500", t2, "Total"))
    assert t3 == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "shirts", "quantity": 2, "amount": 500, "currency": "ETB"},
    }

    # "sold 0 shirts for 500 total" -> follow-up "3" saves directly with 500!
    orig2 = "sold 0 shirts for 500 total"
    q2 = _run(orig2)
    assert q2["missing_fields"] == ["quantity"]
    done2 = _run(_wrap_answer(orig2, q2, "3"))
    assert done2 == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "shirts", "quantity": 3, "amount": 500, "currency": "ETB"},
    }

    # "bought 0 pens for 12.75 each" -> follow-up "5" computes 63.75!
    orig3 = "bought 0 pens for 12.75 each"
    q3 = _run(orig3)
    assert q3["missing_fields"] == ["quantity"]
    done3 = _run(_wrap_answer(orig3, q3, "5"))
    assert done3 == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {"item": "pens", "quantity": 5, "amount": 63.75, "currency": "ETB"},
    }

    # "lost 0 shirts" -> follow-up "2" records -2!
    orig4 = "lost 0 shirts"
    q4 = _run(orig4)
    assert q4["missing_fields"] == ["quantity"]
    done4 = _run(_wrap_answer(orig4, q4, "2"))
    assert done4 == {
        "type": "create_event",
        "event_type": "inventory_adjustment",
        "data": {"item": "shirts", "quantity": -2, "reason": "lost"},
    }

    # "ዜሮ ሸሚዝ ሸጥኩ 500 ብር ጠቅላላ" -> follow-up "2" saves with 500!
    orig5 = "ዜሮ ሸሚዝ ሸጥኩ 500 ብር ጠቅላላ"
    q5 = _run(orig5, language="am")
    assert q5["missing_fields"] == ["quantity"]
    done5 = _run(_wrap_answer(orig5, q5, "2"), language="am", known_items=["shirts"])
    assert done5 == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "shirts", "quantity": 2, "amount": 500, "currency": "ETB"},
    }


def test_schema_strictly_rejects_zero_and_negative_quantities() -> None:
    for event_type in ("sale", "purchase", "sale_return"):
        for bad_qty in (0, 0.0, -1):
            with pytest.raises(ValidationError):
                CreateEventResult(
                    type="create_event",
                    event_type=event_type,  # type: ignore[arg-type]
                    data=EventData(item="shirts", quantity=bad_qty, amount=500, currency="ETB"),
                )

    for bad_qty in (0, 0.0):
        with pytest.raises(ValidationError):
            CreateEventResult(
                type="create_event",
                event_type="inventory_adjustment",
                data=EventData(item="shirts", quantity=bad_qty, reason="lost"),
            )

    # LLM draft returning quantity=0 is also rejected with zero-quantity clarification
    provider = _StubProvider(
        Draft(
            kind="create_event",
            confident=True,
            event_type="sale",
            item="shirts",
            quantity=Decimal(0),
            amount=Decimal(500),
            currency="ETB",
            amount_scope="total",
        )
    )
    res = _run("recorded 0 shirts 500 birr total", provider=provider)
    assert res["type"] == "clarification"
    assert res["missing_fields"] == ["quantity"]
    assert "greater than zero" in res["question"].lower()


# ---------------------------------------------------------------------------
# 4. Midnight boundary in Africa/Addis_Ababa (UTC+3) and date-call audit
# ---------------------------------------------------------------------------


def test_midnight_addis_utc_plus_3_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    """At 2026-12-17T22:30:00Z, UTC is Dec 17 but Africa/Addis_Ababa (UTC+3) is 2026-12-18 01:30."""
    fixed_utc = datetime(2026, 12, 17, 22, 30, 0, tzinfo=UTC)

    class _FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            assert tz is not None, "normalization must pass explicit Addis timezone"
            return fixed_utc.astimezone(tz)

    monkeypatch.setattr(normalization, "datetime", _FrozenDateTime)

    assert normalization.addis_today() == date(2026, 12, 18)
    assert normalization.addis_yesterday_iso() == "2026-12-17"

    # 1. "today" resolves to Addis 2026-12-18 (omitted date)
    today_res = _run("sold 1 shirt today for 500")
    assert today_res == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "shirt", "quantity": 1, "amount": 500, "currency": "ETB"},
    }
    assert "date" not in today_res["data"]

    # 2. "yesterday" resolves to "2026-12-17"
    yesterday_res = _run("sold 1 shirt yesterday for 500")
    assert yesterday_res == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirt",
            "quantity": 1,
            "amount": 500,
            "currency": "ETB",
            "date": "2026-12-17",
        },
    }

    # 3. Explicit "2026-12-18" is accepted (NOT rejected as future!)
    dec18_res = _run("sold 1 shirt on 2026-12-18 for 500")
    assert dec18_res == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirt",
            "quantity": 1,
            "amount": 500,
            "currency": "ETB",
            "date": "2026-12-18",
        },
    }

    # 4. Explicit "2026-12-19" is rejected as future
    dec19_res = _run("sold 1 shirt on 2026-12-19 for 500")
    assert dec19_res["type"] == "clarification"
    assert dec19_res["missing_fields"] == ["date"]
    assert "2026-12-19 is in the future" in dec19_res["question"]
    assert "2026-12-18" in dec19_res["question"]


def test_interpreter_has_no_naive_now_utcnow_or_date_today() -> None:
    """Audit all modules in app/interpreter/ for forbidden local/naive clock calls."""
    interp_dir = Path(__file__).resolve().parents[1] / "app" / "interpreter"
    py_files = sorted(interp_dir.glob("*.py"))
    assert py_files

    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            attr = node.func.attr
            is_date = isinstance(node.func.value, ast.Name) and node.func.value.id == "date"
            is_dt = isinstance(node.func.value, ast.Name) and node.func.value.id == "datetime"
            if attr == "today" and is_date:
                violations.append(f"{path.name}:{node.lineno}: date.today()")
            elif attr == "utcnow":
                violations.append(f"{path.name}:{node.lineno}: datetime.utcnow()")
            elif attr == "now" and is_dt:
                if not node.args and not node.keywords:
                    violations.append(f"{path.name}:{node.lineno}: naive datetime.now()")

    assert violations == []
