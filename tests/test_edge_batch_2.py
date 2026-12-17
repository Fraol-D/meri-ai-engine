"""Tests for Batch 2 edge cases: never-stocked queries, ambiguous references,
invalid/future dates, and mixed multi-item messages.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.interpreter import normalization
from app.interpreter.continuation import Continuation
from app.interpreter.raw import Draft
from app.interpreter.service import interpret_text
from app.main import app

STOCK = ["blue shirts", "blue jeans", "blue shoes"]
FIXED_TODAY = date(2026, 12, 17)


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
# Section 1: Item never added to stock (queries)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "question",
    [
        "how many jackets do I have?",
        "how many jackets are left?",
        "do I have any jackets?",
        "jackets in stock?",
    ],
)
def test_never_stocked_item_query_en(question: str) -> None:
    payload = _run(
        question,
        recent_items=STOCK,
        known_items_total=3,
    )
    assert payload == {
        "type": "clarification",
        "reply_kind": "info",
        "missing_fields": ["item"],
        "question": (
            "You haven't added jackets to your stock yet, so you don't have any. "
            "When you buy some, tell me and I'll add them."
        ),
    }


def test_never_stocked_item_query_empty_stock_total_zero() -> None:
    payload = _run(
        "how many jackets do I have?",
        known_items=[],
        recent_items=[],
        known_items_total=0,
    )
    assert payload["type"] == "clarification"
    assert payload["reply_kind"] == "info"
    assert payload["missing_fields"] == ["item"]
    assert "You haven't added jackets to your stock yet" in payload["question"]


@pytest.mark.parametrize(
    ("query_text", "expected_item"),
    [
        ("ስንት ጃኬት አለኝ?", "ጃኬት"),
        ("ስንት ጃኬቶች አሉኝ", "ጃኬቶች"),
    ],
)
def test_never_stocked_item_query_amharic(query_text: str, expected_item: str) -> None:
    payload = _run(
        query_text,
        language="am",
        recent_items=STOCK,
        known_items_total=3,
    )
    assert payload["type"] == "clarification"
    assert payload["reply_kind"] == "info"
    assert payload["missing_fields"] == ["item"]
    assert expected_item in payload["question"]
    assert "ክምችትዎ" in payload["question"]


def test_stocked_item_query_and_sales_total_query_unchanged() -> None:
    in_stock = _run(
        "how many blue shirts do I have?",
        known_items=["blue shirts"],
        recent_items=STOCK,
        known_items_total=3,
    )
    assert in_stock == {"type": "query", "query": "how many blue shirts do I have?"}

    singular_in_stock = _run(
        "how many blue shirt do I have?",
        known_items=["blue shirts"],
        recent_items=STOCK,
        known_items_total=3,
    )
    assert singular_in_stock == {"type": "query", "query": "how many blue shirt do I have?"}

    sales_total = _run(
        "how many jackets did I sell today?",
        recent_items=STOCK,
        known_items_total=3,
    )
    assert sales_total == {"type": "query", "query": "how many jackets did I sell today?"}


# ---------------------------------------------------------------------------
# Section 2: Ambiguous references ("the blue one")
# ---------------------------------------------------------------------------


def test_ambiguous_reference_sale_clarification_and_continuation() -> None:
    first = _run("sold the blue one for 500", recent_items=STOCK, known_items_total=3)
    assert first == {
        "type": "clarification",
        "question": "Which blue item do you mean: blue shirts, blue jeans or blue shoes?",
        "missing_fields": ["item"],
        "options": ["blue shirts", "blue jeans", "blue shoes"],
    }
    assert all("New item" not in opt for opt in first["options"])

    resolved = _run(
        _wrap_answer("sold the blue one for 500", first, "blue jeans"),
        recent_items=STOCK,
        known_items_total=3,
    )
    assert resolved == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "blue jeans",
            "quantity": 1,
            "amount": 500,
            "currency": "ETB",
        },
    }


def test_ambiguous_reference_query_clarification_and_continuation() -> None:
    original = "how many of the blue one do I have left?"
    first = _run(original, recent_items=STOCK, known_items_total=3)
    assert first == {
        "type": "clarification",
        "question": "Which blue item do you mean: blue shirts, blue jeans or blue shoes?",
        "missing_fields": ["item"],
        "options": ["blue shirts", "blue jeans", "blue shoes"],
    }

    resolved = _run(
        _wrap_answer(original, first, "blue jeans"),
        known_items=["blue jeans"],
        recent_items=STOCK,
        known_items_total=3,
    )
    assert resolved == {"type": "query", "query": "how many blue jeans do I have left?"}


def test_ambiguous_reference_purchase_and_inventory_adjustment() -> None:
    purchase = _run("bought the blue one for 300", recent_items=STOCK, known_items_total=3)
    assert purchase["type"] == "clarification"
    assert purchase["missing_fields"] == ["item"]
    assert purchase["options"] == STOCK
    assert all("New item" not in opt for opt in purchase["options"])

    purchase_done = _run(
        _wrap_answer("bought the blue one for 300", purchase, "blue shoes"),
        recent_items=STOCK,
        known_items_total=3,
    )
    assert purchase_done == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {
            "item": "blue shoes",
            "quantity": 1,
            "amount": 300,
            "currency": "ETB",
        },
    }

    loss = _run("lost the blue one", recent_items=STOCK, known_items_total=3)
    assert loss["type"] == "clarification"
    assert loss["missing_fields"] == ["item"]
    assert loss["options"] == STOCK

    loss_done = _run(
        _wrap_answer("lost the blue one", loss, "blue shirts"),
        recent_items=STOCK,
        known_items_total=3,
    )
    assert loss_done == {
        "type": "create_event",
        "event_type": "inventory_adjustment",
        "data": {
            "item": "blue shirts",
            "quantity": -1,
            "reason": "lost",
        },
    }


def test_reference_single_match_auto_resolves_sale_query_and_adjustment() -> None:
    sale = _run(
        "sold the big red one for 500",
        known_items=["big red scarf"],
        known_items_total=3,
    )
    assert sale == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "big red scarf",
            "quantity": 1,
            "amount": 500,
            "currency": "ETB",
        },
    }

    sale_qty = _run(
        "sold 2 of the big red ones for 500 each",
        known_items=["big red scarf"],
        known_items_total=3,
    )
    assert sale_qty == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "big red scarf",
            "quantity": 2,
            "amount": 1000,
            "currency": "ETB",
        },
    }

    that_sale = _run(
        "sold that black one for 400",
        known_items=["black belt"],
        known_items_total=2,
    )
    assert that_sale == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "black belt",
            "quantity": 1,
            "amount": 400,
            "currency": "ETB",
        },
    }

    query = _run(
        "how many of the big red one do I have left?",
        known_items=["big red scarf"],
        known_items_total=3,
    )
    assert query == {"type": "query", "query": "how many big red scarf do I have left?"}

    adj = _run("lost the big red one", known_items=["big red scarf"], known_items_total=3)
    assert adj == {
        "type": "create_event",
        "event_type": "inventory_adjustment",
        "data": {
            "item": "big red scarf",
            "quantity": -1,
            "reason": "lost",
        },
    }


def test_reference_zero_matches_and_plain_unknown_item_keep_existing_behavior() -> None:
    zero_match = _run("sold the purple one for 500", recent_items=STOCK, known_items_total=3)
    assert zero_match["type"] == "clarification"
    assert zero_match["missing_fields"] == ["item"]
    assert "New item: purple one" in zero_match["options"]

    plain_unknown = _run("sold 1 jacket for 500", recent_items=STOCK, known_items_total=3)
    assert plain_unknown["type"] == "clarification"
    assert plain_unknown["missing_fields"] == ["item"]
    assert "New item: jacket" in plain_unknown["options"]


def test_ambiguous_reference_amharic_question() -> None:
    payload = _run(
        "sold the blue one for 500",
        language="am",
        recent_items=STOCK,
        known_items_total=3,
    )
    assert payload["type"] == "clarification"
    assert payload["missing_fields"] == ["item"]
    assert payload["options"] == STOCK
    assert "ወይም" in payload["question"]


# ---------------------------------------------------------------------------
# Section 3: Invalid and future dates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected_label", "expected_event"),
    [
        ("I sold 2 blue shirts on Feb 30 for 500 each", "February 30", "sale"),
        ("I sold 2 blue shirts on February 31 for 500 each", "February 31", "sale"),
        ("I sold 2 blue shirts on 31 April for 500 each", "April 31", "sale"),
        ("I sold 2 blue shirts on 2026-02-30 for 500 each", '"2026-02-30"', "sale"),
        ("sold 1 blue shirt on 32/13/2026 for 500", '"32/13/2026"', "sale"),
        ("sold 1 blue shirt on 13/32/2026 for 500", '"13/32/2026"', "sale"),
        ("sold 1 blue shirt on 0/5/2026 for 500", '"0/5/2026"', "sale"),
        ("spent 500 on rent on Feb 30", "February 30", "expense"),
    ],
)
def test_invalid_calendar_dates_clarify_and_never_drop(
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    expected_label: str,
    expected_event: str,
) -> None:
    monkeypatch.setattr(normalization, "addis_today", lambda: FIXED_TODAY)
    payload = _run(text, known_items=["blue shirts"], known_items_total=3)
    assert payload == {
        "type": "clarification",
        "missing_fields": ["date"],
        "question": (
            f"{expected_label} isn't a real date. What date did this {expected_event} happen? "
            f"You can say today, yesterday, or a date like {FIXED_TODAY.isoformat()}."
        ),
    }


@pytest.mark.parametrize(
    ("text", "expected_phrase", "expected_plural"),
    [
        ("bought 5 blue shirts on 2099-12-31 at 300 each", "2099-12-31", "purchases"),
        ("sold 2 blue shirts tomorrow for 500 each", "tomorrow", "sales"),
        ("sold 2 blue shirts next week for 500 each", "next week", "sales"),
        ("sold 2 blue shirts next month for 500 each", "next month", "sales"),
        ("sold 2 blue shirts in 3 days for 500 each", "in 3 days", "sales"),
        ("sold 2 blue shirts next Monday for 500 each", "next Monday", "sales"),
    ],
)
def test_future_dates_rules_path_clarify(
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    expected_phrase: str,
    expected_plural: str,
) -> None:
    monkeypatch.setattr(normalization, "addis_today", lambda: FIXED_TODAY)
    payload = _run(text, known_items=["blue shirts"], known_items_total=3)
    assert payload == {
        "type": "clarification",
        "missing_fields": ["date"],
        "question": (
            f"I can only record {expected_plural} that already happened, "
            f"and {expected_phrase} is in the future. What date did it happen? "
            f"You can say today, yesterday, or a date like {FIXED_TODAY.isoformat()}."
        ),
    }


def test_llm_returned_future_and_invalid_dates_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(normalization, "addis_today", lambda: FIXED_TODAY)

    future_provider = _StubProvider(
        Draft(
            kind="create_event",
            confident=True,
            event_type="sale",
            item="blue shirts",
            quantity=Decimal(2),
            amount=Decimal(1000),
            currency="ETB",
            amount_scope="total",
            date="2099-12-31",
        )
    )
    future_res = _run(
        "recorded 2 blue shirts 1000 birr total",
        known_items=["blue shirts"],
        known_items_total=3,
        provider=future_provider,
    )
    assert future_provider.calls
    assert future_res["type"] == "clarification"
    assert future_res["missing_fields"] == ["date"]
    assert "2099-12-31 is in the future" in future_res["question"]

    invalid_provider = _StubProvider(
        Draft(
            kind="create_event",
            confident=True,
            event_type="sale",
            item="blue shirts",
            quantity=Decimal(2),
            amount=Decimal(1000),
            currency="ETB",
            amount_scope="total",
            date="2026-02-30",
        )
    )
    invalid_res = _run(
        "recorded 2 blue shirts 1000 birr total",
        known_items=["blue shirts"],
        known_items_total=3,
        provider=invalid_provider,
    )
    assert invalid_res["type"] == "clarification"
    assert invalid_res["missing_fields"] == ["date"]
    assert '"2026-02-30" isn\'t a real date' in invalid_res["question"]


def test_valid_past_dates_and_today_stay_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(normalization, "addis_today", lambda: FIXED_TODAY)

    past_iso = _run(
        "sold 2 blue shirts on 2026-12-15 for 500 each",
        known_items=["blue shirts"],
        known_items_total=3,
    )
    assert past_iso == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "blue shirts",
            "quantity": 2,
            "amount": 1000,
            "currency": "ETB",
            "date": "2026-12-15",
        },
    }

    past_month_day = _run(
        "sold 2 blue shirts on Dec 15 for 500 each",
        known_items=["blue shirts"],
        known_items_total=3,
    )
    assert past_month_day["type"] == "create_event"
    assert past_month_day["data"]["date"] == "2026-12-15"

    today_sale = _run(
        "sold 2 blue shirts today for 500 each",
        known_items=["blue shirts"],
        known_items_total=3,
    )
    assert today_sale == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "blue shirts",
            "quantity": 2,
            "amount": 1000,
            "currency": "ETB",
        },
    }

    yesterday_sale = _run(
        "sold 2 blue shirts yesterday for 500 each",
        known_items=["blue shirts"],
        known_items_total=3,
    )
    assert yesterday_sale["type"] == "create_event"
    assert yesterday_sale["data"]["date"] == "2026-12-16"


def test_date_clarification_continuations_valid_and_still_bad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(normalization, "addis_today", lambda: FIXED_TODAY)
    original = "I sold 2 blue shirts on Feb 30 for 500 each"
    first = _run(original, known_items=["blue shirts"], known_items_total=3)
    assert first["type"] == "clarification"
    assert first["missing_fields"] == ["date"]

    ans_today = _run(
        _wrap_answer(original, first, "today"),
        known_items=["blue shirts"],
        known_items_total=3,
    )
    assert ans_today == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "blue shirts",
            "quantity": 2,
            "amount": 1000,
            "currency": "ETB",
        },
    }

    ans_yesterday = _run(
        _wrap_answer(original, first, "yesterday"),
        known_items=["blue shirts"],
        known_items_total=3,
    )
    assert ans_yesterday["type"] == "create_event"
    assert ans_yesterday["data"]["date"] == "2026-12-16"

    ans_iso = _run(
        _wrap_answer(original, first, "2026-12-15"),
        known_items=["blue shirts"],
        known_items_total=3,
    )
    assert ans_iso["type"] == "create_event"
    assert ans_iso["data"]["date"] == "2026-12-15"

    ans_dec15 = _run(
        _wrap_answer(original, first, "Dec 15"),
        known_items=["blue shirts"],
        known_items_total=3,
    )
    assert ans_dec15["type"] == "create_event"
    assert ans_dec15["data"]["date"] == "2026-12-15"

    still_invalid = _run(
        _wrap_answer(original, first, "Feb 30"),
        known_items=["blue shirts"],
        known_items_total=3,
    )
    assert still_invalid["type"] == "clarification"
    assert still_invalid["missing_fields"] == ["date"]
    assert "February 30 isn't a real date" in still_invalid["question"]

    still_future = _run(
        _wrap_answer(original, first, "2099-12-31"),
        known_items=["blue shirts"],
        known_items_total=3,
    )
    assert still_future["type"] == "clarification"
    assert still_future["missing_fields"] == ["date"]
    assert "2099-12-31 is in the future" in still_future["question"]

    still_future_rel = _run(
        _wrap_answer(original, first, "tomorrow"),
        known_items=["blue shirts"],
        known_items_total=3,
    )
    assert still_future_rel["type"] == "clarification"
    assert still_future_rel["missing_fields"] == ["date"]
    assert "tomorrow is in the future" in still_future_rel["question"]


def test_invalid_and_future_dates_amharic_and_continuation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(normalization, "addis_today", lambda: FIXED_TODAY)

    invalid_am = _run(
        "I sold 2 blue shirts on Feb 30 for 500 each",
        language="am",
        known_items=["blue shirts"],
        known_items_total=3,
    )
    assert invalid_am["type"] == "clarification"
    assert invalid_am["missing_fields"] == ["date"]
    assert "ትክክለኛ ቀን አይደለም" in invalid_am["question"]

    future_am = _run(
        "ነገ ሁለት ሸሚዝ ሸጥኩ 500 ብር እያንዳንዱ",
        language="am",
        known_items=["shirts"],
        known_items_total=3,
    )
    assert future_am["type"] == "clarification"
    assert future_am["missing_fields"] == ["date"]
    assert "የወደፊት ቀን ነው" in future_am["question"]

    resolved_am = _run(
        _wrap_answer("ነገ ሁለት ሸሚዝ ሸጥኩ 500 ብር እያንዳንዱ", future_am, "ትናንት"),
        language="am",
        known_items=["shirts"],
        known_items_total=3,
    )
    assert resolved_am == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 1000,
            "currency": "ETB",
            "date": "2026-12-16",
        },
    }


# ---------------------------------------------------------------------------
# Section 4: Mixed messages with several items
# ---------------------------------------------------------------------------


def test_multi_item_valid_and_negative_qty_clarification_and_continuations() -> None:
    original = "sold 2 blue shirts for 500 each and -3 blue shoes for 200"
    first = _run(original, known_items=STOCK, known_items_total=3)
    assert first == {
        "type": "clarification",
        "question": (
            "I can save one item per message. "
            "Ready to save: 2 blue shirts for 1,000 ETB. "
            "Not saved: -3 blue shoes (quantity can't be negative). "
            "Save the blue shirts now? You can send the other item as a new message."
        ),
        "missing_fields": ["item"],
        "options": ["Save 2 blue shirts for 1,000 ETB", "Cancel"],
    }

    saved = _run(
        _wrap_answer(original, first, "Save 2 blue shirts for 1,000 ETB"),
        known_items=STOCK,
        known_items_total=3,
    )
    assert saved == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "blue shirts",
            "quantity": 2,
            "amount": 1000,
            "currency": "ETB",
        },
    }

    cancelled = _run(
        _wrap_answer(original, first, "Cancel"),
        known_items=STOCK,
        known_items_total=3,
    )
    assert cancelled == {
        "type": "clarification",
        "reply_kind": "info",
        "missing_fields": ["item"],
        "question": "Okay, nothing was saved.",
    }

    # Without "each", still never asks "Which amount is right"
    no_each = _run(
        "sold 2 blue shirts for 500 and -3 blue shoes for 200",
        known_items=STOCK,
        known_items_total=3,
    )
    assert no_each["type"] == "clarification"
    assert no_each["missing_fields"] == ["item"]
    assert "Which amount is right" not in no_each["question"]
    assert no_each["options"] == ["Save 2 blue shirts for 500 ETB", "Cancel"]


def test_multi_item_valid_and_missing_price_not_silently_dropped() -> None:
    payload = _run(
        "sold 2 blue shirts for 500 each and 1 blue jeans",
        known_items=STOCK,
        known_items_total=3,
    )
    assert payload == {
        "type": "clarification",
        "question": (
            "I can save one item per message. "
            "Ready to save: 2 blue shirts for 1,000 ETB. "
            "Not saved: 1 blue jeans (no price given). "
            "Save the blue shirts now? You can send the other item as a new message."
        ),
        "missing_fields": ["item"],
        "options": ["Save 2 blue shirts for 1,000 ETB", "Cancel"],
    }


def test_multi_item_valid_and_unknown_item() -> None:
    payload = _run(
        "sold 2 blue shirts for 500 each and 1 jacket for 1000",
        known_items=["blue shirts"],
        recent_items=STOCK,
        known_items_total=3,
    )
    assert payload == {
        "type": "clarification",
        "question": (
            "I can save one item per message. "
            "Ready to save: 2 blue shirts for 1,000 ETB. "
            'Not saved: 1 jacket ("jacket" isn\'t in your stock yet). '
            "Save the blue shirts now? You can send the other item as a new message."
        ),
        "missing_fields": ["item"],
        "options": ["Save 2 blue shirts for 1,000 ETB", "Cancel"],
    }


@pytest.mark.parametrize(
    "separator",
    [" and ", ", ", " & ", " plus ", " then "],
)
def test_multi_item_all_valid_across_separators(separator: str) -> None:
    text = f"sold 2 blue shirts for 500 each{separator}1 blue jeans for 800"
    payload = _run(text, known_items=STOCK, known_items_total=3)
    assert payload == {
        "type": "clarification",
        "question": (
            "I can save one item per message. "
            "Ready to save: 2 blue shirts for 1,000 ETB. "
            "Send next: 1 blue jeans for 800 ETB. "
            "Save the blue shirts now? You can send the other item as a new message."
        ),
        "missing_fields": ["item"],
        "options": ["Save 2 blue shirts for 1,000 ETB", "Cancel"],
    }


def test_multi_item_purchase_allows_new_item_and_first_valid_offered() -> None:
    purchase = _run(
        "bought 2 blue shirts for 300 each and 1 jacket for 1000",
        known_items=STOCK,
        known_items_total=3,
    )
    assert purchase["type"] == "clarification"
    assert "Ready to save: 2 blue shirts for 600 ETB." in purchase["question"]
    assert "Send next: 1 jacket for 1,000 ETB." in purchase["question"]
    assert purchase["options"] == ["Save 2 blue shirts for 600 ETB", "Cancel"]

    saved = _run(
        _wrap_answer(
            "bought 2 blue shirts for 300 each and 1 jacket for 1000",
            purchase,
            "Save 2 blue shirts for 600 ETB",
        ),
        known_items=STOCK,
        known_items_total=3,
    )
    assert saved == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {
            "item": "blue shirts",
            "quantity": 2,
            "amount": 600,
            "currency": "ETB",
        },
    }

    # First segment invalid, second valid -> offers the first valid segment
    second_valid = _run(
        "sold -3 blue shoes for 200 and 2 blue shirts for 500 each",
        known_items=STOCK,
        known_items_total=3,
    )
    assert second_valid["type"] == "clarification"
    assert second_valid["options"] == ["Save 2 blue shirts for 1,000 ETB", "Cancel"]
    assert "Not saved: -3 blue shoes (quantity can't be negative)." in second_valid["question"]


def test_multi_item_none_valid_has_no_options() -> None:
    payload = _run(
        "sold 0 blue shirts for 500 and 1 blue jeans for -800",
        known_items=STOCK,
        known_items_total=3,
    )
    assert payload["type"] == "clarification"
    assert payload["missing_fields"] == ["item"]
    assert "options" not in payload
    assert "quantity must be more than 0" in payload["question"]
    assert "price can't be negative" in payload["question"]


def test_multi_item_amharic_clarification_and_continuations() -> None:
    original = "sold 2 blue shirts for 500 each and -3 blue shoes for 200"
    first = _run(original, language="am", known_items=STOCK, known_items_total=3)
    assert first["type"] == "clarification"
    assert first["missing_fields"] == ["item"]
    assert "በአንድ መልዕክት አንድ እቃ" in first["question"]
    assert first["options"] == ["አስቀምጥ፦ 2 blue shirts በ 1,000 ETB", "ሰርዝ"]

    saved = _run(
        _wrap_answer(original, first, "አስቀምጥ፦ 2 blue shirts በ 1,000 ETB"),
        language="am",
        known_items=STOCK,
        known_items_total=3,
    )
    assert saved == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "blue shirts",
            "quantity": 2,
            "amount": 1000,
            "currency": "ETB",
        },
    }

    cancelled = _run(
        _wrap_answer(original, first, "ሰርዝ"),
        language="am",
        known_items=STOCK,
        known_items_total=3,
    )
    assert cancelled == {
        "type": "clarification",
        "reply_kind": "info",
        "missing_fields": ["item"],
        "question": "እሺ፣ ምንም አልተመዘገበም።",
    }


def test_single_item_discount_credit_and_correction_regressions_untouched() -> None:
    single = _run("sold 2 shirts at 500 each", known_items=["shirts"], known_items_total=3)
    assert single == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "shirts", "quantity": 2, "amount": 1000, "currency": "ETB"},
    }

    discount = _run(
        "sold 2 blue shirts at 500 each with 10% off",
        known_items=STOCK,
        known_items_total=3,
    )
    assert discount == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "blue shirts", "quantity": 2, "amount": 900, "currency": "ETB"},
    }

    credit = _run(
        "sold 2 blue shirts to Abebe for 1000 total, customer paid 600 and owes 400",
        known_items=STOCK,
        known_items_total=3,
    )
    assert credit["type"] == "create_event"
    assert credit["event_type"] == "sale"
    assert credit["data"]["amount"] == 1000
    assert credit["data"]["paid_amount"] == 600
    assert credit["data"]["customer"] == "Abebe"

    correction = _run(
        "I sold 2 shirts at 500 each. No, I meant 4.",
        known_items=["shirts"],
        known_items_total=3,
    )
    assert correction == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "shirts", "quantity": 4, "amount": 2000, "currency": "ETB"},
    }


def test_http_endpoint_batch_2_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(normalization, "addis_today", lambda: FIXED_TODAY)
    client = TestClient(app)

    # Section 1 via HTTP
    r1 = client.post(
        "/interpret",
        json={
            "text": "how many jackets do I have?",
            "language": "en",
            "context": {"known_items_total": 3, "recent_items": STOCK},
        },
    )
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["type"] == "clarification"
    assert b1["reply_kind"] == "info"
    assert b1["missing_fields"] == ["item"]

    # Section 2 via HTTP
    r2 = client.post(
        "/interpret",
        json={
            "text": "sold the blue one for 500",
            "language": "en",
            "context": {"known_items_total": 3, "recent_items": STOCK},
        },
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["type"] == "clarification"
    assert b2["options"] == STOCK

    # Section 3 via HTTP
    r3 = client.post(
        "/interpret",
        json={
            "text": "bought 5 blue shirts on 2099-12-31 at 300 each",
            "language": "en",
            "context": {"known_items": ["blue shirts"], "known_items_total": 3},
        },
    )
    assert r3.status_code == 200
    b3 = r3.json()
    assert b3["type"] == "clarification"
    assert b3["missing_fields"] == ["date"]
    assert "2099-12-31 is in the future" in b3["question"]

    # Section 4 via HTTP
    r4 = client.post(
        "/interpret",
        json={
            "text": "sold 2 blue shirts for 500 each and -3 blue shoes for 200",
            "language": "en",
            "context": {"known_items": STOCK, "known_items_total": 3},
        },
    )
    assert r4.status_code == 200
    b4 = r4.json()
    assert b4["type"] == "clarification"
    assert b4["options"] == ["Save 2 blue shirts for 1,000 ETB", "Cancel"]
