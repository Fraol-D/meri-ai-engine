"""Parametrized HTTP tests for realistic English sale-logging phrasings."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import create_app


def _post_sale(text: str) -> dict[str, object]:
    client = TestClient(create_app(provider=None))
    response = client.post("/interpret", json={"text": text, "language": "en"})
    assert response.status_code == 200
    return response.json()


@pytest.mark.parametrize(
    ("text", "expected_item", "expected_qty", "expected_amount"),
    [
        ("I sold 4 sandals for 2,000 birr altogether", "sandals", 4, 2000),
        ("sold 3 shirts at 500 each", "shirts", 3, 1500),
        ("I sold 2 belts for 1,200 ETB total", "belts", 2, 1200),
        ("a customer bought 5 notebooks, 40 each", "notebooks", 5, 200),
        (
            "Today a customer took 4 pairs of sandals and paid 2,000 birr altogether",
            "sandals",
            4,
            2000,
        ),
        ("I sold 1 jacket for 3,500 birr", "jacket", 1, 3500),
        ("sold 6 cups of coffee at 80 birr per cup", "cups of coffee", 6, 480),
        ("someone bought 2 dresses from me for 3,000 br for both", "dresses", 2, 3000),
        ("customer paid 900 birr for 3 scarves", "scarves", 3, 900),
        ("I just sold 10 pens for 25 ETB apiece", "pens", 10, 250),
    ],
)
def test_resolved_sale_phrasings_over_http(
    text: str,
    expected_item: str,
    expected_qty: int,
    expected_amount: int,
) -> None:
    body = _post_sale(text)
    assert body == {
        "type": "create_event",
        "event_type": "sale",
        "data": {
            "item": expected_item,
            "quantity": expected_qty,
            "amount": expected_amount,
            "currency": "ETB",
        },
    }


@pytest.mark.parametrize(
    ("text", "expected_money_fragment", "expected_qty_fragment", "expected_item_fragment"),
    [
        ("sold 10 eggs for 150", "150", "10", "eggs"),
        (
            "Today a customer took 4 pairs of sandals and paid 2,000 birr",
            "2,000 birr",
            "4",
            "sandals",
        ),
        ("I sold 5 bottles of water for 100 birr", "100 birr", "5", "bottles of water"),
    ],
)
def test_ambiguous_sale_phrasings_ask_scope_instead_of_guessing(
    text: str,
    expected_money_fragment: str,
    expected_qty_fragment: str,
    expected_item_fragment: str,
) -> None:
    body = _post_sale(text)
    assert body["type"] == "clarification"
    assert body["missing_fields"] == ["amount_scope"]
    assert body["options"] == ["Total", "Each"]
    assert "reply_kind" not in body
    question = str(body["question"])
    assert expected_money_fragment in question
    assert expected_qty_fragment in question
    assert expected_item_fragment in question
