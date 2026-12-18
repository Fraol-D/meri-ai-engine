"""Tests for Batch 5 (EO-9): timeless query period clarification and unit-word handling."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.interpreter.continuation import Continuation
from app.interpreter.rules import is_query
from app.interpreter.service import interpret_text
from app.interpreter.units import CONTAINER_UNITS, UNIT_WORD_LIST
from app.main import create_app


def _interpret(
    text: str,
    *,
    language: str = "en",
    continuation: Continuation | None = None,
    known_items: list[str] | None = None,
    recent_items: list[str] | None = None,
) -> dict[str, object]:
    return interpret_text(
        text,
        language,
        continuation=continuation,
        known_items=known_items,
        recent_items=recent_items,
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
# Case 1: Timeless total or summary queries (no time period at all)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected_topic"),
    [
        ("say my spending", "spending"),
        ("what are my sales?", "sales"),
        ("show my expenses", "spending"),
        ("my total spending", "spending"),
        ("how much did I spend?", "spending"),
        ("show my summary", "summary"),
        ("my sales", "sales"),
        ("show my sales", "sales"),
        ("my expenses", "spending"),
        ("tell me my spending", "spending"),
        ("give me my summary", "summary"),
        ("business summary", "summary"),
        ("summary", "summary"),
        ("total sales", "sales"),
        ("total expenses", "spending"),
        ("total spending", "spending"),
        ("total purchases", "purchases"),
        ("my purchases", "purchases"),
        ("what are my expenses?", "spending"),
        ("how much did I sell?", "sales"),
        ("how much did I buy?", "purchases"),
        ("show my purchases", "purchases"),
    ],
)
def test_case1_timeless_total_and_summary_queries_clarify_period(
    text: str,
    expected_topic: str,
) -> None:
    assert is_query(text) is True
    result = _interpret(text)
    assert result["type"] == "clarification"
    assert result["missing_fields"] == ["period"]
    assert result["options"] == ["Today", "This week", "This month", "All time"]
    assert expected_topic in str(result["question"]).lower()
    assert "time period" in str(result["question"]).lower()


@pytest.mark.parametrize(
    "text",
    [
        "spent 500 on rent",
        "I spent 200",
        "sold 2 shirts",
        "my expense was 500",
        "I sold 3 shirts for 900 total",
        "bought 5 pens for 100 total",
        "paid 300 for electricity",
    ],
)
def test_case1_transaction_statements_are_not_queries(text: str) -> None:
    assert is_query(text) is False
    result = _interpret(text)
    assert result["type"] != "query"
    if result["type"] == "clarification":
        assert result["missing_fields"] != ["period"]


@pytest.mark.parametrize(
    "text",
    [
        # Supported periods
        "say my spending today",
        "what are my sales tonight?",
        "show my expenses yesterday",
        "my total spending this week",
        "how much did I spend the week?",
        "show my summary last week",
        "my sales this month",
        "show my sales the month",
        "my expenses last month",
        "total sales all time",
        "total expenses all-time",
        "business summary overall",
        "total purchases so far",
        "my sales ever",
        "total spending lifetime",
        # Unsupported / explicit date/period cues pass through to backend
        "what are my sales tomorrow?",
        "show my sales next week",
        "my expenses next month",
        "total sales next year",
        "show my spending last year",
        "my sales past week",
        "total expenses past month",
        "business summary this year",
        "show my sales last 7 days",
        "my spending past 30 days",
        "what are my sales on 2026-04-01?",
        "show my expenses on 04/01/2026",
    ],
)
def test_case1_queries_with_period_pass_straight_through(text: str) -> None:
    result = _interpret(text)
    assert result == {"type": "query", "query": text}


@pytest.mark.parametrize(
    "text",
    [
        "how many shirts left?",
        "how many shirts do I have left?",
        "what is my inventory value?",
        "what is my inventory cost?",
        "inventory value",
        "who owes me money?",
        "how much does Abebe owe?",
    ],
)
def test_case1_point_in_time_queries_do_not_ask_for_period(text: str) -> None:
    result = _interpret(text)
    assert result == {"type": "query", "query": text}


def test_case1_profit_query_still_returns_unsupported_profit() -> None:
    result = _interpret("what is my profit?")
    assert result["type"] == "clarification"
    assert result["missing_fields"] == ["intent"]
    assert "profit" in str(result["question"]).lower()


@pytest.mark.parametrize(
    ("original", "answer", "expected_query"),
    [
        ("say my spending", "This week", "say my spending this week"),
        ("what are my sales?", "All time", "what are my sales all time"),
        ("what are my sales?", "all-time", "what are my sales all time"),
        ("show my summary", "Today", "show my summary today"),
        ("my total spending", "for this month please", "my total spending this month"),
        ("show my expenses", "Yesterday", "show my expenses yesterday"),
        ("total purchases", "last week", "total purchases last week"),
        ("my purchases", "last month", "my purchases last month"),
        ("business summary", "overall", "business summary overall"),
        ("how much did I spend?", "so far", "how much did I spend so far"),
        ("total sales", "ever", "total sales ever"),
        ("summary", "lifetime", "summary lifetime"),
        # Unsupported periods also pass through cleanly for backend reply
        ("what are my sales?", "last year", "what are my sales last year"),
        ("show my expenses", "tomorrow", "show my expenses tomorrow"),
    ],
)
def test_case1_period_continuation_combines_into_query(
    original: str,
    answer: str,
    expected_query: str,
) -> None:
    turn1 = _interpret(original)
    assert turn1["type"] == "clarification"
    assert turn1["missing_fields"] == ["period"]

    turn2 = _interpret(
        answer,
        continuation=Continuation(
            original_text=original,
            missing_fields=("period",),
            question=str(turn1["question"]),
        ),
    )
    assert turn2 == {"type": "query", "query": expected_query}


def test_case1_period_continuation_non_period_reasks_with_options() -> None:
    client = _client()
    turn1 = _post(client, "say my spending")
    assert turn1["type"] == "clarification"
    assert turn1["missing_fields"] == ["period"]
    assert turn1["options"] == ["Today", "This week", "This month", "All time"]

    turn2 = _post(
        client,
        "bananas",
        context={
            "original_text": "say my spending",
            "previous_result": {
                "type": "clarification",
                "missing_fields": ["period"],
                "question": str(turn1["question"]),
            },
        },
    )
    assert turn2["type"] == "clarification"
    assert turn2["missing_fields"] == ["period"]
    assert turn2["options"] == ["Today", "This week", "This month", "All time"]
    assert "spending" in str(turn2["question"]).lower()


def test_case1_period_continuation_frontend_block_format() -> None:
    block = (
        "Original user statement: say my spending\n"
        "Clarification question: Which time period would you like to check for your spending?\n"
        "Missing fields: period\n"
        "User clarification answer: This week"
    )
    result = _interpret(block)
    assert result == {"type": "query", "query": "say my spending this week"}


# ---------------------------------------------------------------------------
# Case 2: Unit words, exact count units, Amharic prefix, container units
# ---------------------------------------------------------------------------


def test_case2_unit_word_list_and_container_units_expanded() -> None:
    expected_units = {
        "crate",
        "crates",
        "sack",
        "sacks",
        "bag",
        "bags",
        "tray",
        "trays",
        "case",
        "cases",
        "bale",
        "bales",
        "gross",
        "ደርዘን",
        "ካርቶን",
        "ሳጥን",
        "ጆንያ",
        "እሽግ",
    }
    assert expected_units.issubset(set(UNIT_WORD_LIST))
    expected_containers = {
        "crate",
        "crates",
        "carton",
        "cartons",
        "box",
        "boxes",
        "sack",
        "sacks",
        "bag",
        "bags",
        "bundle",
        "bundles",
        "pack",
        "packs",
        "packet",
        "packets",
        "tray",
        "trays",
        "case",
        "cases",
        "bale",
        "bales",
        "ካርቶን",
        "ሳጥን",
        "ጆንያ",
        "እሽግ",
    }
    assert expected_containers == set(CONTAINER_UNITS)


@pytest.mark.parametrize(
    ("text", "language", "expected_event", "expected_item", "expected_qty", "expected_amount"),
    [
        ("sold a dozen eggs for 180", "en", "sale", "eggs", 12, 180),
        ("sold one dozen eggs for 180", "en", "sale", "eggs", 12, 180),
        ("sold half a dozen shirts for 600", "en", "sale", "shirts", 6, 600),
        ("sold half dozen shirts for 600", "en", "sale", "shirts", 6, 600),
        ("bought a gross of pencils for 1440", "en", "purchase", "pencils", 144, 1440),
        ("bought one gross of pencils for 1440", "en", "purchase", "pencils", 144, 1440),
        ("bought 2 gross of pencils for 2880 total", "en", "purchase", "pencils", 288, 2880),
        ("bought 2 dozen pens for 240 total", "en", "purchase", "pens", 24, 240),
        ("bought 2 dozens of pens for 240 total", "en", "purchase", "pens", 24, 240),
        ("bought 2 dozen pens for 10 each", "en", "purchase", "pens", 24, 240),
        ("አንድ ደርዘን እንቁላል በ180 ብር ሸጥኩ", "am", "sale", "እንቁላል", 12, 180),
        ("ግማሽ ደርዘን እንቁላል በ90 ብር ሸጥኩ", "am", "sale", "እንቁላል", 6, 90),
        ("2 ደርዘን እስክሪብቶ በ240 ብር ጠቅላላ ገዛሁ", "am", "purchase", "እስክሪብቶ", 24, 240),
    ],
)
def test_case2_exact_universal_count_units(
    text: str,
    language: str,
    expected_event: str,
    expected_item: str,
    expected_qty: int,
    expected_amount: int,
) -> None:
    result = _interpret(text, language=language)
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


def test_case2_multiple_dozen_without_scope_clarifies_expanded_quantity() -> None:
    original = "bought 2 dozen pens for 240"
    turn1 = _interpret(original)
    assert turn1 == {
        "type": "clarification",
        "question": "Is 240 the total for all 24 pens, or 240 per pen?",
        "missing_fields": ["amount_scope"],
        "options": ["Total", "Each"],
    }

    total_res = _interpret(
        "Total",
        continuation=Continuation(
            original_text=original,
            missing_fields=("amount_scope",),
            question=str(turn1["question"]),
        ),
    )
    assert total_res == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {
            "item": "pens",
            "quantity": 24,
            "amount": 240,
            "currency": "ETB",
        },
    }

    each_res = _interpret(
        "Each",
        continuation=Continuation(
            original_text=original,
            missing_fields=("amount_scope",),
            question=str(turn1["question"]),
        ),
    )
    assert each_res == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {
            "item": "pens",
            "quantity": 24,
            "amount": 5760,
            "currency": "ETB",
        },
    }


def test_case2_pair_is_never_multiplied() -> None:
    result = _interpret("sold 2 pairs of shoes for 1800 total")
    assert result == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shoes",
            "quantity": 2,
            "amount": 1800,
            "currency": "ETB",
        },
    }


@pytest.mark.parametrize(
    ("text", "expected_item", "expected_option", "expected_fragments"),
    [
        (
            "sold 2 crates of soda for 800",
            "soda",
            "Record as 2",
            ("units of soda", "each crate", "Record as 2", "2 crates"),
        ),
        (
            "bought 1 carton of soap for 500",
            "soap",
            "Record as 1",
            ("units of soap", "1 carton", "Record as 1"),
        ),
        (
            "bought a sack of flour for 3000",
            "flour",
            "Record as 1",
            ("units of flour", "1 sack", "Record as 1"),
        ),
        (
            "bought 3 trays of eggs for 900 total",
            "eggs",
            "Record as 3",
            ("units of eggs", "each tray", "Record as 3", "3 trays"),
        ),
        (
            "sold 2 cases of water for 600 total",
            "water",
            "Record as 2",
            ("units of water", "each case", "Record as 2", "2 cases"),
        ),
        (
            "bought 2 bales of cloth for 4000 total",
            "cloth",
            "Record as 2",
            ("units of cloth", "each bale", "Record as 2", "2 bales"),
        ),
    ],
)
def test_case2_container_unit_of_item_clarifies_without_corrupting_item(
    text: str,
    expected_item: str,
    expected_option: str,
    expected_fragments: tuple[str, ...],
) -> None:
    result = _interpret(text)
    assert result["type"] == "clarification"
    assert result["missing_fields"] == ["quantity"]
    assert result["options"] == [expected_option]
    question = str(result["question"])
    for fragment in expected_fragments:
        assert fragment in question
    for bad in ("crates of", "carton of", "sack of", "trays of", "cases of", "bales of"):
        assert bad not in question.lower()


def test_case2_container_single_pack_continuations() -> None:
    original = "bought 1 carton of soap for 500"
    turn1 = _interpret(original)
    assert turn1["type"] == "clarification"
    assert turn1["missing_fields"] == ["quantity"]
    assert turn1["options"] == ["Record as 1"]

    # Record as 1 -> quantity=1, amount=500
    rec1 = _interpret(
        "Record as 1",
        continuation=Continuation(
            original_text=original,
            missing_fields=("quantity",),
            question=str(turn1["question"]),
        ),
    )
    assert rec1 == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {"item": "soap", "quantity": 1, "amount": 500, "currency": "ETB"},
    }

    # "1 carton" -> quantity=1, amount=500
    keep1 = _interpret(
        "1 carton",
        continuation=Continuation(
            original_text=original,
            missing_fields=("quantity",),
            question=str(turn1["question"]),
        ),
    )
    assert keep1 == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {"item": "soap", "quantity": 1, "amount": 500, "currency": "ETB"},
    }

    # "12 per carton" -> 1 * 12 = 12 soaps for 500 total
    per12 = _interpret(
        "12 per carton",
        continuation=Continuation(
            original_text=original,
            missing_fields=("quantity",),
            question=str(turn1["question"]),
        ),
    )
    assert per12 == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {"item": "soap", "quantity": 12, "amount": 500, "currency": "ETB"},
    }

    # Bare number "24" -> 24 soaps for 500 total
    bare24 = _interpret(
        "24",
        continuation=Continuation(
            original_text=original,
            missing_fields=("quantity",),
            question=str(turn1["question"]),
        ),
    )
    assert bare24 == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {"item": "soap", "quantity": 24, "amount": 500, "currency": "ETB"},
    }


def test_case2_container_article_sack_continuations() -> None:
    original = "bought a sack of flour for 3000"
    turn1 = _interpret(original)
    assert turn1["type"] == "clarification"
    assert turn1["missing_fields"] == ["quantity"]
    assert turn1["options"] == ["Record as 1"]

    rec1 = _interpret(
        "Record as 1",
        continuation=Continuation(
            original_text=original,
            missing_fields=("quantity",),
            question=str(turn1["question"]),
        ),
    )
    assert rec1 == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {"item": "flour", "quantity": 1, "amount": 3000, "currency": "ETB"},
    }

    per50 = _interpret(
        "50 per sack",
        continuation=Continuation(
            original_text=original,
            missing_fields=("quantity",),
            question=str(turn1["question"]),
        ),
    )
    assert per50 == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {"item": "flour", "quantity": 50, "amount": 3000, "currency": "ETB"},
    }


def test_case2_container_multi_pack_continuations_and_scope_turn() -> None:
    original = "sold 2 crates of soda for 800"
    turn1 = _interpret(original)
    assert turn1["type"] == "clarification"
    assert turn1["missing_fields"] == ["quantity"]
    assert turn1["options"] == ["Record as 2"]

    # "24 per crate" -> 48 sodas, then clarifies amount_scope because 800 has no total/each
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

    # Turn 3: answering "Total" even when frontend keeps original_text resolves cleanly!
    turn3 = _interpret(
        "Total",
        continuation=Continuation(
            original_text=original,
            missing_fields=("amount_scope",),
            question=str(turn2["question"]),
        ),
    )
    assert turn3 == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "soda", "quantity": 48, "amount": 800, "currency": "ETB"},
    }

    # "24 each" / "24 in each" also multiply 2 * 24 = 48
    for reply in ("24 each", "24 in each", "48 total", "48"):
        step = _interpret(
            reply,
            continuation=Continuation(
                original_text="sold 2 crates of soda for 800 total",
                missing_fields=("quantity",),
                question=str(turn1["question"]),
            ),
        )
        assert step == {
            "type": "create_event",
            "event_type": "sale",
            "data": {"item": "soda", "quantity": 48, "amount": 800, "currency": "ETB"},
        }

    # "Record as 2" / "2 crates" keep container quantity 2
    for reply in ("Record as 2", "2 crates"):
        step = _interpret(
            reply,
            continuation=Continuation(
                original_text="sold 2 crates of soda for 800 total",
                missing_fields=("quantity",),
                question=str(turn1["question"]),
            ),
        )
        assert step == {
            "type": "create_event",
            "event_type": "sale",
            "data": {"item": "soda", "quantity": 2, "amount": 800, "currency": "ETB"},
        }


def test_case2_amharic_container_unit_clarification_and_continuation() -> None:
    original = "አንድ ጆንያ ዱቄት በ3000 ብር ገዛሁ"
    turn1 = _interpret(original, language="am")
    assert turn1["type"] == "clarification"
    assert turn1["missing_fields"] == ["quantity"]
    assert turn1["options"] == ["Record as 1"]
    assert "ዱቄት" in str(turn1["question"])

    turn2 = _interpret(
        "Record as 1",
        language="am",
        continuation=Continuation(
            original_text=original,
            missing_fields=("quantity",),
            question=str(turn1["question"]),
        ),
    )
    assert turn2 == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {"item": "ዱቄት", "quantity": 1, "amount": 3000, "currency": "ETB"},
    }


def test_case2_bare_container_without_of_item_preserves_existing_context_behavior() -> None:
    result = _interpret(
        "I bought 4 cartons for 2,000 birr each",
        known_items=["Cooking Oil"],
    )
    assert result == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {
            "item": "Cooking Oil",
            "quantity": 4,
            "amount": 8000,
            "currency": "ETB",
        },
    }
