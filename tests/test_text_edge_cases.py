"""Focused tests for production text edge-case fixes (items 1-8)."""

from __future__ import annotations

from datetime import date

import pytest

from app.interpreter import normalization
from app.interpreter.continuation import Continuation
from app.interpreter.service import interpret_text


def _run(
    text: str,
    *,
    known_items: list[str] | None = None,
    recent_items: list[str] | None = None,
    continuation: Continuation | None = None,
) -> dict[str, object]:
    result = interpret_text(
        text,
        "en",
        provider=None,
        continuation=continuation,
        known_items=known_items,
        recent_items=recent_items,
    )
    return result.model_dump(mode="json", exclude_none=True)


@pytest.mark.parametrize(
    ("text", "expected_event", "expected_qty", "expected_amount"),
    [
        ("I sold two shirts at six thousand birr each", "sale", 2, 12000),
        ("I sold twenty five shirts at two hundred birr each", "sale", 25, 5000),
        ("I sold twenty-five shirts at two hundred and fifty birr each", "sale", 25, 6250),
        ("I sold two shirts for one thousand five hundred birr total", "sale", 2, 1500),
        ("I sold two shirts at two thousand five hundred birr each", "sale", 2, 5000),
        ("I bought one hundred twenty five pens at ten birr each", "purchase", 125, 1250),
    ],
)
def test_compound_english_number_words_amounts_and_quantities(
    text: str,
    expected_event: str,
    expected_qty: int,
    expected_amount: int,
) -> None:
    payload = _run(text)
    assert payload["type"] == "create_event"
    assert payload["event_type"] == expected_event
    data = payload["data"]
    assert isinstance(data, dict)
    assert data["quantity"] == expected_qty
    assert data["amount"] == expected_amount
    assert data["currency"] == "ETB"


@pytest.mark.parametrize(
    ("text", "expected_qty", "expected_amount"),
    [
        ("sold 2 shirts at 6k each", 2, 12000),
        ("I sold three shirts for 6k in total", 3, 6000),
        ("I sold 2 shirts at 1.5k each", 2, 3000),
        ("I sold 2 shirts at 6K birr each", 2, 12000),
        ("I sold 2 shirts at 6 thousand birr each", 2, 12000),
        ("I sold 2 shirts at 1.5 thousand birr each", 2, 3000),
        ("ሁለት ሸሚዝ ሸጥኩ 6k ብር እያንዳንዱ", 2, 12000),
    ],
)
def test_k_and_thousand_shorthand_english_and_amharic(
    text: str,
    expected_qty: int,
    expected_amount: int,
) -> None:
    payload = _run(text)
    assert payload["type"] == "create_event"
    assert payload["event_type"] == "sale"
    data = payload["data"]
    assert isinstance(data, dict)
    assert data["quantity"] == expected_qty
    assert data["amount"] == expected_amount
    assert data["currency"] == "ETB"

    # Scope clarification and continuation also preserve k shorthand.
    ambig = _run("I sold 2 shirts for 6k")
    assert ambig["type"] == "clarification"
    assert ambig["missing_fields"] == ["amount_scope"]
    resolved = _run(
        "each",
        continuation=Continuation(
            original_text="I sold 2 shirts for 6k",
            missing_fields=("amount_scope",),
        ),
    )
    assert resolved["type"] == "create_event"
    assert resolved["data"]["amount"] == 12000  # type: ignore[index]


@pytest.mark.parametrize(
    ("text", "expected_missing", "known_items"),
    [
        ("I sold 2 shirts at -500 birr each", ["amount"], None),
        ("I sold 2 shirts for -500 birr total", ["amount"], None),
        ("I sold 2 shirts for -500 birr", ["amount"], None),
        ("I bought 2 shirts at -500 birr each", ["amount"], None),
        ("I spent -500 birr on rent", ["amount"], None),
        ("I sold 2 shirts at -6k each", ["amount"], None),
        ("I sold -3 shirts at 500 birr each", ["quantity"], ["shirts"]),
        ("I sold -3 shirts at 500 birr each", ["quantity"], None),
        ("I bought -3 shirts at 500 birr each", ["quantity"], ["shirts"]),
        ("I sold 0 shirts at 500 birr each", ["quantity"], ["shirts"]),
        ("I sold -3 shirts at -500 birr each", ["quantity", "amount"], ["shirts"]),
    ],
)
def test_negative_price_and_negative_quantity_clarify_without_saving(
    text: str,
    expected_missing: list[str],
    known_items: list[str] | None,
) -> None:
    payload = _run(text, known_items=known_items)
    assert payload["type"] == "clarification"
    assert payload["missing_fields"] == expected_missing
    assert "data" not in payload
    assert "New item: -3 shirts" not in str(payload)
    assert "-3 shirts" not in str(payload)


@pytest.mark.parametrize(
    ("text", "expected_event", "expected_qty", "expected_amount"),
    [
        ("I sold 2 shirts at 500 birr each with a 10% discount", "sale", 2, 900),
        ("I sold 2 shirts at 500 birr each with 10% off", "sale", 2, 900),
        ("I sold 2 shirts at 500 birr each with a 10 percent discount", "sale", 2, 900),
        ("I sold 2 shirts at 500 birr each with a 10 per cent discount", "sale", 2, 900),
        ("I sold 2 shirts at 500 birr each with a discount of 100 birr", "sale", 2, 900),
        ("I sold 2 shirts at 500 birr each, 100 birr discount", "sale", 2, 900),
        ("I sold 2 shirts at 500 birr each less 100 birr", "sale", 2, 900),
        ("I sold 2 shirts for 1000 birr total with a 10% discount", "sale", 2, 900),
        ("I bought 4 shirts at 500 birr each with a 10% discount", "purchase", 4, 1800),
        ("I sold 2 shirts at 500 birr each with a 12.5% discount", "sale", 2, 875),
    ],
)
def test_explicit_percentage_and_fixed_discounts(
    text: str,
    expected_event: str,
    expected_qty: int,
    expected_amount: int,
) -> None:
    payload = _run(text)
    assert payload == {
        "type": "create_event",
        "event_type": expected_event,
        "data": {
            "item": "shirts",
            "quantity": expected_qty,
            "amount": expected_amount,
            "currency": "ETB",
        },
    }


@pytest.mark.parametrize(
    "text",
    [
        "I sold 2 shirts at 500 birr each with a discount",
        "I sold 2 shirts at 500 birr each with some discount",
        "I sold 2 shirts at 500 birr each with a 100% discount",
        "I sold 2 shirts at 500 birr each with a 120% discount",
        "I sold 2 shirts at 500 birr each with a -10% discount",
        "I sold 2 shirts at 500 birr each with a 1000 birr discount",
        "I sold 2 shirts at 500 birr each with a 1200 birr discount",
    ],
)
def test_unclear_or_excessive_discounts_clarify_never_negative(text: str) -> None:
    payload = _run(text)
    assert payload["type"] == "clarification"
    assert payload["missing_fields"] == ["amount"]
    assert "data" not in payload


@pytest.mark.parametrize(
    ("text", "expected_event", "expected_item", "expected_qty", "expected_amount"),
    [
        ("ሁለት ሸሚዝ ሸጥኩ 6k ብር እያንዳንዱ", "sale", "ሸሚዝ", 2, 12000),
        ("ዛሬ 5 ሸሚዝ ገዛሁ each 300 birr", "purchase", "ሸሚዝ", 5, 1500),
        ("ሶስት ጫማ ሸጥኩኝ 1.5k ብር በአንዱ", "sale", "ጫማ", 3, 4500),
        ("ሦስት ሸሚዝ ሸጨ 3000 ብር በጠቅላላ", "sale", "ሸሚዝ", 3, 3000),
        ("አራት ሸሚዝ ገዛን 2000 ብር ጠቅላላ", "purchase", "ሸሚዝ", 4, 2000),
        ("ሁለት shirts ሸጥኩ 6k ብር እያንዳንዱ", "sale", "shirts", 2, 12000),
    ],
)
def test_mixed_amharic_and_english_sales_and_purchases(
    text: str,
    expected_event: str,
    expected_item: str,
    expected_qty: int,
    expected_amount: int,
) -> None:
    payload = _run(text)
    assert payload == {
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
    ("word", "expected_qty"),
    [
        ("አንድ", 1),
        ("ሁለት", 2),
        ("ሶስት", 3),
        ("ሦስት", 3),
        ("አራት", 4),
        ("አምስት", 5),
        ("ስድስት", 6),
        ("ሰባት", 7),
        ("ስምንት", 8),
        ("ዘጠኝ", 9),
        ("አስር", 10),
        ("አሥር", 10),
        ("ሃያ", 20),
    ],
)
def test_amharic_number_words_and_known_items_matching(
    word: str,
    expected_qty: int,
) -> None:
    # Price uses Amharic መቶ (100) and ሺህ/ሺ (1000) too.
    payload = _run(f"{word} ሸሚዝ ሸጥኩ መቶ ብር እያንዳንዱ", known_items=["ሸሚዝ"])
    assert payload == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "ሸሚዝ",
            "quantity": expected_qty,
            "amount": expected_qty * 100,
            "currency": "ETB",
        },
    }

    thousand_sale = _run("ሁለት ሸሚዝ ሸጥኩ አንድ ሺህ ብር እያንዳንዱ")
    assert thousand_sale["data"]["amount"] == 2000  # type: ignore[index]

    short_thousand = _run("ሁለት ሸሚዝ ሸጥኩ 6 ሺ ብር እያንዳንዱ")
    assert short_thousand["data"]["amount"] == 12000  # type: ignore[index]

    # Does not map to a different good when known_items only contains "shirts".
    unmatched = _run("ሁለት ቦርሳ ሸጥኩ 6k ብር እያንዳንዱ", known_items=["shirts"])
    assert unmatched["type"] == "clarification"
    assert unmatched["missing_fields"] == ["item"]


def test_amharic_item_alias_resolves_sale_purchase_and_inventory() -> None:
    # Live bug 1: Amharic sale matches English known_items "shirts".
    sale = _run("ሁለት ሸሚዝ ሸጥኩ 6k ብር እያንዳንዱ", known_items=["shirts"])
    assert sale == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirts",
            "quantity": 2,
            "amount": 12000,
            "currency": "ETB",
        },
    }

    # Live bug 2: Amharic purchase matches English known_items "shirts" without duplicating stock.
    purchase = _run("ዛሬ 5 ሸሚዝ ገዛሁ each 300 birr", known_items=["shirts"])
    assert purchase == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {
            "item": "shirts",
            "quantity": 5,
            "amount": 1500,
            "currency": "ETB",
        },
    }

    # Inventory adjustment resolves via known_items and recent_items, preserving spelling.
    inv_known = _run("I damaged 2 ሸሚዝ", known_items=["shirts"])
    assert inv_known == {
        "type": "create_event",
        "event_type": "inventory_adjustment",
        "data": {
            "item": "shirts",
            "quantity": -2,
            "reason": "damaged",
        },
    }

    inv_recent = _run("I lost 3 ጫማዎች", recent_items=["Shoes"])
    assert inv_recent == {
        "type": "create_event",
        "event_type": "inventory_adjustment",
        "data": {
            "item": "Shoes",
            "quantity": -3,
            "reason": "lost",
        },
    }


def test_amharic_item_alias_plural_and_spelling_preservation() -> None:
    plural_shirts = _run("ሁለት ሸሚዞች ሸጥኩ 6k ብር እያንዳንዱ", known_items=["Shirts", "Shoes"])
    assert plural_shirts == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "Shirts",
            "quantity": 2,
            "amount": 12000,
            "currency": "ETB",
        },
    }

    plural_shoes = _run("ሶስት ጫማዎች ሸጥኩኝ 1.5k ብር በአንዱ", known_items=["shoe"])
    assert plural_shoes == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shoe",
            "quantity": 3,
            "amount": 4500,
            "currency": "ETB",
        },
    }

    trousers = _run("ሁለት ሱሪ ሸጥኩ 1000 ብር እያንዳንዱ", known_items=["Pants"])
    assert trousers["type"] == "create_event"
    assert trousers["data"]["item"] == "Pants"  # type: ignore[index]

    pen_purchase = _run("ዛሬ 10 እስክሪብቶዎች ገዛሁ each 20 birr", known_items=["pens"])
    assert pen_purchase == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {
            "item": "pens",
            "quantity": 10,
            "amount": 200,
            "currency": "ETB",
        },
    }

    # Exact Amharic match in stock takes precedence over English alias.
    exact_amharic = _run("ሁለት ሸሚዝ ሸጥኩ 6k ብር እያንዳንዱ", known_items=["ሸሚዝ", "shirts"])
    assert exact_amharic["type"] == "create_event"
    assert exact_amharic["data"]["item"] == "ሸሚዝ"  # type: ignore[index]


def test_amharic_item_alias_no_match_and_ambiguity_keep_existing_behavior() -> None:
    # Different good in known_items: sale asks unknown-item clarification.
    sale_no_match = _run("ሁለት ጫማ ሸጥኩ 6k ብር እያንዳንዱ", known_items=["shirts"])
    assert sale_no_match == {
        "type": "clarification",
        "question": '"ጫማ" is not in your stock yet. Record it as a new item?',
        "missing_fields": ["item"],
        "options": ["New item: ጫማ", "shirts"],
    }

    # Different good in known_items: purchase creates with item as written.
    purchase_no_match = _run("ዛሬ 5 ጫማ ገዛሁ each 300 birr", known_items=["shirts"])
    assert purchase_no_match == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {
            "item": "ጫማ",
            "quantity": 5,
            "amount": 1500,
            "currency": "ETB",
        },
    }

    # Unaliased Amharic word is never fuzzy-matched across languages.
    unaliased = _run("ሁለት መጽሐፍ ሸጥኩ 500 ብር እያንዳንዱ", known_items=["books"])
    assert unaliased["type"] == "clarification"
    assert unaliased["missing_fields"] == ["item"]

    # Never maps to a compound different good ("shoe laces" != "shoe").
    different_good = _run("ሁለት ጫማ ሸጥኩ 500 ብር እያንዳንዱ", known_items=["shoe laces"])
    assert different_good["type"] == "clarification"
    assert different_good["missing_fields"] == ["item"]

    # Ambiguous alias matching two distinct known items does not guess.
    ambiguous = _run("ሁለት ሱሪ ሸጥኩ 1000 ብር እያንዳንዱ", known_items=["trousers", "pants"])
    assert ambiguous["type"] == "clarification"
    assert ambiguous["missing_fields"] == ["item"]


def test_yesterday_resolves_deterministically_in_addis_ababa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(normalization, "addis_today", lambda: date(2026, 3, 1))

    en = _run("I sold 1 shirt at 500 birr yesterday")
    assert en == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": "shirt",
            "quantity": 1,
            "amount": 500,
            "currency": "ETB",
            "date": "2026-02-28",
        },
    }

    for am_word in ("ትናንት", "ትላንት"):
        am = _run(f"{am_word} ሁለት ሸሚዝ ሸጥኩ 500 ብር እያንዳንዱ")
        assert am == {
            "type": "create_event",
            "event_type": "sale",
            "data": {
                "item": "ሸሚዝ",
                "quantity": 2,
                "amount": 1000,
                "currency": "ETB",
                "date": "2026-02-28",
            },
        }

    # Year boundary rollover check.
    monkeypatch.setattr(normalization, "addis_today", lambda: date(2026, 1, 1))
    jan1 = _run("I sold 1 shirt at 500 birr yesterday")
    assert jan1["data"]["date"] == "2025-12-31"  # type: ignore[index]

    # today / ዛሬ omit date so backend uses Addis business date.
    assert "date" not in _run("I sold 1 shirt at 500 birr today")["data"]  # type: ignore[operator]
    assert "date" not in _run("ዛሬ 5 ሸሚዝ ገዛሁ each 300 birr")["data"]  # type: ignore[operator]

    # Other vague relative dates keep asking.
    for vague in (
        "I sold 1 shirt at 500 birr last week",
        "I sold 1 shirt at 500 birr two days ago",
        "I sold 1 shirt at 500 birr last year",
    ):
        clar = _run(vague)
        assert clar["type"] == "clarification"
        assert clar["missing_fields"] == ["date"]


@pytest.mark.parametrize(
    ("text", "expected_event", "expected_qty", "expected_amount"),
    [
        ("I sold 3 shirts at 500 birr each. No, I meant 4.", "sale", 4, 2000),
        ("I sold 3 shirts at 500 birr each. No I mean 4.", "sale", 4, 2000),
        ("I sold 3 shirts at 500 birr each. Actually 4.", "sale", 4, 2000),
        ("I bought 3 shirts at 500 birr each. No, I meant 4.", "purchase", 4, 2000),
        ("I sold 3 shirts at 500 birr each. No, I meant 4 each.", "sale", 3, 12),
        ("I sold 3 shirts at 500 birr each. The price was 600.", "sale", 3, 1800),
        ("sold 2 shirts at 500 each, actually 600 each", "sale", 2, 1200),
        ("sold 2 shirts at 500 each, actually 6k each", "sale", 2, 12000),
        ("I sold 3 shirts at 500 birr each. No, I meant 600 birr.", "sale", 3, 1800),
    ],
)
def test_in_message_bare_number_and_field_corrections(
    text: str,
    expected_event: str,
    expected_qty: int,
    expected_amount: int,
) -> None:
    payload = _run(text)
    assert payload == {
        "type": "create_event",
        "event_type": expected_event,
        "data": {
            "item": "shirts",
            "quantity": expected_qty,
            "amount": expected_amount,
            "currency": "ETB",
        },
    }


def test_core_regressions_preserved() -> None:
    assert _run("sold two shirts at 500 birr each") == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "shirts", "quantity": 2, "amount": 1000, "currency": "ETB"},
    }
    assert _run("I sold 4 shirts for 2000 birr in total") == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "shirts", "quantity": 4, "amount": 2000, "currency": "ETB"},
    }

    ambig = _run("I sold 4 shirts for 2000 birr")
    assert ambig["type"] == "clarification"
    assert ambig["missing_fields"] == ["amount_scope"]
    assert ambig["options"] == ["Total", "Each"]

    missing_amt = _run("I sold 2 shirts")
    assert missing_amt["type"] == "clarification"
    assert missing_amt["missing_fields"] == ["amount"]

    typo = _run("I sold 2 shrt at 500 birr each", known_items=["shirt"])
    assert typo["type"] == "clarification"
    assert typo["missing_fields"] == ["item"]
    assert "shirt" in typo["options"]  # type: ignore[operator]

    distinct = _run("I sold 2 shoes at 500 birr each", known_items=["shoe laces"])
    assert distinct["type"] == "clarification"
    assert distinct["missing_fields"] == ["item"]
    assert "New item: shoes" in distinct["options"]  # type: ignore[operator]
