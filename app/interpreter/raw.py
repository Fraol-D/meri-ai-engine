"""Structured model output. Public responses are built from this, not returned raw."""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

from app.interpreter.normalization import MAX_AMOUNT, MAX_QUANTITY

EventTypeName = Literal[
    "sale",
    "sale_return",
    "expense",
    "purchase",
    "inventory_adjustment",
    "customer_debt",
    "debt_payment",
]
AmountScope = Literal["total", "unit", "ambiguous", "absent"]
DebtDirectionName = Literal["owed_to_business", "owed_by_business"]


class LLMRaw(BaseModel):
    """Schema sent to the provider. Unknown keys are dropped."""

    model_config = ConfigDict(extra="ignore")

    kind: Literal["create_event", "update_event", "query", "clarification"]
    event_id: str | None = None
    event_type: EventTypeName | None = None
    item: str | None = None
    quantity: int | float | None = None
    amount: int | float | None = None
    unit_price: int | float | None = None
    paid_amount: int | float | None = None
    amount_scope: AmountScope | None = None
    currency: str | None = None
    exchange_rate: int | float | None = None
    customer: str | None = None
    unit: str | None = None
    supplier: str | None = None
    description: str | None = None
    category: str | None = None
    reason: str | None = None
    direction: DebtDirectionName | None = None
    date: str | None = None
    note: str | None = None
    query: str | None = None
    vague_quantity: bool = False
    vague_amount: bool = False
    vague_item: bool = False

    @field_validator(
        "event_id",
        "item",
        "currency",
        "customer",
        "unit",
        "supplier",
        "description",
        "category",
        "reason",
        "date",
        "note",
        "query",
        mode="before",
    )
    @classmethod
    def blank_to_none(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator(
        "quantity",
        "amount",
        "unit_price",
        "paid_amount",
        "exchange_rate",
        mode="before",
    )
    @classmethod
    def reject_non_finite(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        if isinstance(value, bool):
            raise ValueError("boolean is not a number")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("number is not finite")
        if isinstance(value, str):
            try:
                parsed = Decimal(value.strip())
            except InvalidOperation as exc:
                raise ValueError("number is not valid") from exc
            if not parsed.is_finite():
                raise ValueError("number is not finite")
        return value

    @field_validator("quantity", mode="after")
    @classmethod
    def check_quantity_bounds(cls, value: int | float | None) -> int | float | None:
        if value is None:
            return None
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("number is not finite")
        parsed = Decimal(value) if isinstance(value, int) else Decimal(str(value))
        if not parsed.is_finite() or abs(parsed) > MAX_QUANTITY:
            raise ValueError("quantity exceeds allowed limit")
        return value

    @field_validator("amount", "unit_price", "paid_amount", "exchange_rate", mode="after")
    @classmethod
    def check_amount_bounds(cls, value: int | float | None) -> int | float | None:
        if value is None:
            return None
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("number is not finite")
        parsed = Decimal(value) if isinstance(value, int) else Decimal(str(value))
        if not parsed.is_finite() or abs(parsed) > MAX_AMOUNT:
            raise ValueError("amount exceeds allowed limit")
        return value


@dataclass
class Draft:
    kind: str
    confident: bool = False
    event_id: str | None = None
    event_type: str | None = None
    item: str | None = None
    quantity: Decimal | None = None
    amount: Decimal | None = None
    unit_price: Decimal | None = None
    paid_amount: Decimal | None = None
    owed_amount: Decimal | None = None
    is_credit: bool = False
    amount_scope: str | None = None
    currency: str | None = None
    original_amount: Decimal | None = None
    original_currency: str | None = None
    exchange_rate: Decimal | None = None
    exchange_rate_invalid: bool = False
    etb_equivalent: Decimal | None = None
    etb_equivalent_is_unit: bool = False
    fx_foreign_currency: str | None = None
    customer: str | None = None
    unit: str | None = None
    supplier: str | None = None
    description: str | None = None
    category: str | None = None
    reason: str | None = None
    direction: str | None = None
    date: str | None = None
    note: str | None = None
    query: str | None = None
    vague_quantity: bool = False
    vague_amount: bool = False
    vague_item: bool = False
    discount_type: str | None = None
    discount_value: Decimal | None = None
    discount_unclear: bool = False


def draft_from_llm(raw: LLMRaw) -> Draft:
    return Draft(
        kind=raw.kind,
        confident=False,
        event_id=raw.event_id,
        event_type=raw.event_type,
        item=raw.item,
        quantity=_decimal(raw.quantity),
        amount=_decimal(raw.amount),
        unit_price=_decimal(raw.unit_price),
        paid_amount=_decimal(raw.paid_amount),
        amount_scope=raw.amount_scope,
        currency=raw.currency,
        exchange_rate=_decimal(raw.exchange_rate),
        customer=raw.customer,
        unit=raw.unit,
        supplier=raw.supplier,
        description=raw.description,
        category=raw.category,
        reason=raw.reason,
        direction=raw.direction,
        date=raw.date,
        note=raw.note,
        query=raw.query,
        vague_quantity=raw.vague_quantity,
        vague_amount=raw.vague_amount,
        vague_item=raw.vague_item,
    )


def _decimal(value: int | float | None) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, int):
        return Decimal(value)
    parsed = Decimal(str(value))
    if not parsed.is_finite():
        raise ValueError("number is not finite")
    return parsed
