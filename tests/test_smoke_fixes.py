"""HTTP regression tests for production smoke-test fixes 1, 2, and 3."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


def _client() -> TestClient:
    return TestClient(create_app(provider=None))


def _continuation_text(
    original: str,
    question: str,
    missing_fields: list[str],
    answer: str,
) -> str:
    fields = ", ".join(missing_fields)
    return (
        f"Original user statement: {original}\n"
        f"Clarification question: {question}\n"
        f"Missing fields: {fields}\n"
        f"User clarification answer: {answer}\n"
        "Resolve the original request using the clarification answer."
    )


def _context(
    original: str,
    question: str,
    missing_fields: list[str],
) -> dict[str, object]:
    return {
        "original_text": original,
        "previous_result": {
            "type": "clarification",
            "missing_fields": missing_fields,
            "question": question,
        },
    }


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
# Fix 1: Bare price after amount / scope question never guesses total on qty > 1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bare_price", "expected_money_label"),
    [
        ("3,200", "3,200"),
        ("3200", "3200"),
        ("3,200 ETB", "3,200 ETB"),
        ("3,200 birr", "3,200 birr"),
    ],
)
@pytest.mark.parametrize("mode", ["both", "text_only", "context_only"])
def test_fix1_bare_price_after_sale_amount_asks_scope(
    bare_price: str,
    expected_money_label: str,
    mode: str,
) -> None:
    client = _client()
    original = "I sold 30 shoes"
    turn1 = _post(client, original)
    assert turn1 == {
        "type": "clarification",
        "question": "How much was the sale?",
        "missing_fields": ["amount"],
    }

    q1 = str(turn1["question"])
    m1 = list(turn1["missing_fields"])  # type: ignore[arg-type]
    if mode == "both":
        turn2 = _post(
            client,
            _continuation_text(original, q1, m1, bare_price),
            _context(original, q1, m1),
        )
    elif mode == "text_only":
        turn2 = _post(client, _continuation_text(original, q1, m1, bare_price))
    else:
        turn2 = _post(client, bare_price, _context(original, q1, m1))

    assert turn2 == {
        "type": "clarification",
        "question": (
            f"Is {expected_money_label} the total for all 30 shoes, "
            f"or {expected_money_label} per shoe?"
        ),
        "missing_fields": ["amount_scope"],
        "options": ["Total", "Each"],
    }
    assert "reply_kind" not in turn2


@pytest.mark.parametrize("mode", ["both", "text_only", "context_only"])
def test_fix1_bare_price_after_purchase_amount_asks_scope(mode: str) -> None:
    client = _client()
    original = "I bought 30 shoes"
    turn1 = _post(client, original)
    assert turn1 == {
        "type": "clarification",
        "question": "How much was the purchase?",
        "missing_fields": ["amount"],
    }

    q1 = str(turn1["question"])
    m1 = list(turn1["missing_fields"])  # type: ignore[arg-type]
    if mode == "both":
        turn2 = _post(
            client,
            _continuation_text(original, q1, m1, "70,000"),
            _context(original, q1, m1),
        )
    elif mode == "text_only":
        turn2 = _post(client, _continuation_text(original, q1, m1, "70,000"))
    else:
        turn2 = _post(client, "70,000", _context(original, q1, m1))

    assert turn2 == {
        "type": "clarification",
        "question": "Is 70,000 the total for all 30 shoes, or 70,000 per shoe?",
        "missing_fields": ["amount_scope"],
        "options": ["Total", "Each"],
    }


@pytest.mark.parametrize(
    ("cued_answer", "expected_amount"),
    [
        ("3,200 each", 96000),
        ("3,200 total", 3200),
        ("3,200 for all", 3200),
        ("per shoe 3,200", 96000),
    ],
)
def test_fix1_cued_price_after_amount_resolves_directly(
    cued_answer: str,
    expected_amount: int,
) -> None:
    client = _client()
    original = "I sold 30 shoes"
    q1 = "How much was the sale?"
    m1 = ["amount"]
    body = _post(
        client,
        _continuation_text(original, q1, m1, cued_answer),
        _context(original, q1, m1),
    )
    assert body == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shoes",
            "quantity": 30,
            "amount": expected_amount,
            "currency": "ETB",
        },
    }


def test_fix1_quantity_one_resolves_directly() -> None:
    client = _client()
    original = "I sold 1 shoe"
    turn1 = _post(client, original)
    assert turn1["type"] == "clarification"
    assert turn1["missing_fields"] == ["amount"]

    q1 = str(turn1["question"])
    m1 = list(turn1["missing_fields"])  # type: ignore[arg-type]
    turn2 = _post(
        client,
        _continuation_text(original, q1, m1, "3,200"),
        _context(original, q1, m1),
    )
    assert turn2 == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shoe",
            "quantity": 1,
            "amount": 3200,
            "currency": "ETB",
        },
    }

    direct = _post(client, "I sold 1 shoe for 3,200")
    assert direct == turn2


@pytest.mark.parametrize("answer_line", ["3,200", "3,200. 3,200"])
@pytest.mark.parametrize("with_context", [True, False])
def test_fix1_bare_number_again_on_amount_scope_reasks_scope(
    answer_line: str,
    with_context: bool,
) -> None:
    client = _client()
    original = "I sold 30 shoes"
    scope_q = "Is 3,200 ETB the total for all 30 shoes, or 3,200 ETB per shoe?"
    scope_m = ["amount_scope"]
    ctx = _context(original, scope_q, scope_m) if with_context else None

    body = _post(client, _continuation_text(original, scope_q, scope_m, answer_line), ctx)
    assert body == {
        "type": "clarification",
        "question": scope_q,
        "missing_fields": ["amount_scope"],
        "options": ["Total", "Each"],
    }
    assert "reply_kind" not in body


@pytest.mark.parametrize("turn3_answer", ["per shoe", "30. per shoe"])
@pytest.mark.parametrize("with_context", [True, False])
def test_fix1_quantity_in_answer_variant_and_clean_item(
    turn3_answer: str,
    with_context: bool,
) -> None:
    client = _client()
    original = "I sold shoes for 3,200"
    turn1 = _post(client, original)
    assert turn1 == {
        "type": "clarification",
        "question": "How many shoes did you sell?",
        "missing_fields": ["quantity"],
    }

    q1 = str(turn1["question"])
    m1 = list(turn1["missing_fields"])  # type: ignore[arg-type]
    turn2 = _post(
        client,
        _continuation_text(original, q1, m1, "30"),
        _context(original, q1, m1) if with_context else None,
    )
    assert turn2 == {
        "type": "clarification",
        "question": "Is 3,200 the total for all 30 shoes, or 3,200 per shoe?",
        "missing_fields": ["amount_scope"],
        "options": ["Total", "Each"],
    }

    q2 = str(turn2["question"])
    m2 = list(turn2["missing_fields"])  # type: ignore[arg-type]
    turn3 = _post(
        client,
        _continuation_text(original, q2, m2, turn3_answer),
        _context(original, q2, m2) if with_context else None,
    )
    assert turn3 == {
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
# Fix 2: Per-unit and total scope replies continue the pending sale
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "expected_amount"),
    [
        ("Okay, per shoe", 96000),
        ("per shoe", 96000),
        ("Per shoe.", 96000),
        ("ok, each", 96000),
        ("each", 96000),
        ("unit price", 96000),
        ("it is the unit price", 96000),
        ("Total", 3200),
        ("total", 3200),
        ("ok, total", 3200),
        ("yes, total", 3200),
    ],
)
@pytest.mark.parametrize("accumulated", [False, True])
@pytest.mark.parametrize("with_context", [True, False])
def test_fix2_scope_replies_resolve_in_all_payload_forms(
    reply: str,
    expected_amount: int,
    accumulated: bool,
    with_context: bool,
) -> None:
    client = _client()
    original = "I sold 30 shoes"
    scope_q = "Is 3,200 ETB the total for all 30 shoes, or 3,200 ETB per shoe?"
    scope_m = ["amount_scope"]
    answer_line = f"3,200. {reply}" if accumulated else reply
    ctx = _context(original, scope_q, scope_m) if with_context else None

    body = _post(client, _continuation_text(original, scope_q, scope_m, answer_line), ctx)
    assert body == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shoes",
            "quantity": 30,
            "amount": expected_amount,
            "currency": "ETB",
        },
    }


@pytest.mark.parametrize("accumulated", [False, True])
@pytest.mark.parametrize("with_context", [True, False])
def test_fix2_per_pair_for_pairs_resolves(accumulated: bool, with_context: bool) -> None:
    client = _client()
    original = "I sold 30 pairs of shoes"
    scope_q = "Is 3,200 ETB the total for all 30 shoes, or 3,200 ETB per shoe?"
    scope_m = ["amount_scope"]
    answer_line = "3,200. per pair" if accumulated else "per pair"
    ctx = _context(original, scope_q, scope_m) if with_context else None

    body = _post(client, _continuation_text(original, scope_q, scope_m, answer_line), ctx)
    assert body == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shoes",
            "quantity": 30,
            "amount": 96000,
            "currency": "ETB",
        },
    }


def test_fix2_context_only_plain_reply_resolves() -> None:
    client = _client()
    original = "I sold 30 shoes"
    scope_q = "Is 3,200 ETB the total for all 30 shoes, or 3,200 ETB per shoe?"
    scope_m = ["amount_scope"]
    ctx = _context(original, scope_q, scope_m)

    cases = (
        ("Okay, per shoe", 96000),
        ("3,200. Okay, per shoe.", 96000),
        ("ok, total", 3200),
    )
    for reply, expected in cases:
        body = _post(client, reply, ctx)
        assert body == {
            "type": "create_event",
            "event_type": "sale",
            "data": {
                "item": "shoes",
                "quantity": 30,
                "amount": expected,
                "currency": "ETB",
            },
        }


# ---------------------------------------------------------------------------
# Fix 3: reply_kind="info" on informational replies, omitted on real questions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Hi, how are you?",
        "Hello",
        "Thanks",
        "What can you do?",
        "How much is my profit?",
        "I sold 5 shirts for 900 birr total. How much did I sell today?",
        "Client took coffees home.",
    ],
)
def test_fix3_informational_replies_include_reply_kind_info(text: str) -> None:
    client = _client()
    body = _post(client, text)
    assert body["type"] == "clarification"
    assert body["missing_fields"] == ["intent"]
    assert body.get("reply_kind") == "info"


@pytest.mark.parametrize(
    ("text", "expected_missing"),
    [
        ("I sold 30 shoes", ["amount"]),
        ("I sold shoes for 3,200", ["quantity"]),
        ("sold 2 at 500 each", ["item"]),
        ("I sold 5 shirts for 900 birr total yesterday.", ["date"]),
        ("I sold 30 shoes for 3,200 ETB", ["amount_scope"]),
        ("I paid 70,000 birr and 80,000 birr for rent", ["amount"]),
        ("delivered 4 pairs of sandals for 2,000 birr total", ["intent"]),
        ("5 shoes", ["intent"]),
    ],
)
def test_fix3_real_questions_omit_reply_kind(
    text: str,
    expected_missing: list[str],
) -> None:
    client = _client()
    body = _post(client, text)
    assert body["type"] == "clarification"
    assert body["missing_fields"] == expected_missing
    assert "reply_kind" not in body
