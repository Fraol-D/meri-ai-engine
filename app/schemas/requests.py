"""Interpret request. business_id is not required and is ignored."""

from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from app.interpreter.normalization import (
    MAX_AMOUNT,
    MAX_QUANTITY,
    normalize_currency,
    parse_iso_date,
)
from app.interpreter.units import (
    MAX_KNOWN_ITEMS,
    MAX_RECENT_ITEMS,
    normalize_known_items_total,
    sanitize_context_items,
)

_RECENT_EVENT_TYPES = frozenset(
    {
        "sale",
        "sale_return",
        "expense",
        "purchase",
        "inventory_adjustment",
        "customer_debt",
        "debt_payment",
    }
)
_RECENT_DIRECTIONS = frozenset({"owed_to_business", "owed_by_business"})
_MAX_RECENT_EVENTS = 20
_MAX_RECENT_ID_LEN = 128
_MAX_RECENT_TEXT_LEN = 120
_MAX_RECENT_NOTE_LEN = 200


def _sanitize_recent_text(value: object, *, max_len: int) -> str | None:
    if value is None or not isinstance(value, str):
        return None
    cleaned = re.sub(r"\s+", " ", value).strip()
    if not cleaned or len(cleaned) > max_len:
        return None
    return cleaned


def _parse_recent_number(value: object, *, limit: Decimal) -> int | float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("boolean is not a number")
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("number is not finite")
        parsed = Decimal(value) if isinstance(value, int) else Decimal(str(value))
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            parsed = Decimal(stripped)
        except InvalidOperation as exc:
            raise ValueError("number is not valid") from exc
    else:
        raise ValueError("invalid numeric value")
    if not parsed.is_finite() or abs(parsed) > limit:
        raise ValueError("number exceeds allowed bounds")
    integral = parsed.to_integral_value()
    if parsed == integral:
        return int(integral)
    return float(parsed)


class RecentEvent(BaseModel):
    """Most recent saved event in the caller's chat session, for follow-up corrections."""

    model_config = ConfigDict(extra="ignore")

    id: str
    event_type: Literal[
        "sale",
        "sale_return",
        "expense",
        "purchase",
        "inventory_adjustment",
        "customer_debt",
        "debt_payment",
    ]
    item: str | None = None
    quantity: int | float | None = None
    amount: int | float | None = None
    unit_price: int | float | None = None
    currency: str | None = None
    customer: str | None = None
    unit: str | None = None
    paid_amount: int | float | None = None
    date: str | None = None
    supplier: str | None = None
    description: str | None = None
    category: str | None = None
    reason: str | None = None
    direction: Literal["owed_to_business", "owed_by_business"] | None = None
    note: str | None = None

    @field_validator("id", mode="before")
    @classmethod
    def validate_id(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("recent_event.id must be a string")
        cleaned = value.strip()
        if not cleaned or len(cleaned) > _MAX_RECENT_ID_LEN:
            raise ValueError("recent_event.id must be non-empty and bounded")
        return cleaned

    @field_validator("event_type", mode="before")
    @classmethod
    def validate_event_type(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("recent_event.event_type must be a string")
        cleaned = value.strip().lower()
        if cleaned not in _RECENT_EVENT_TYPES:
            raise ValueError("unsupported recent_event.event_type")
        return cleaned

    @field_validator(
        "item",
        "customer",
        "unit",
        "supplier",
        "description",
        "category",
        "reason",
        mode="before",
    )
    @classmethod
    def validate_short_text(cls, value: object) -> str | None:
        return _sanitize_recent_text(value, max_len=_MAX_RECENT_TEXT_LEN)

    @field_validator("note", mode="before")
    @classmethod
    def validate_note(cls, value: object) -> str | None:
        return _sanitize_recent_text(value, max_len=_MAX_RECENT_NOTE_LEN)

    @field_validator("currency", mode="before")
    @classmethod
    def validate_currency(cls, value: object) -> str | None:
        if not isinstance(value, str):
            return None
        return normalize_currency(value)

    @field_validator("date", mode="before")
    @classmethod
    def validate_date(cls, value: object) -> str | None:
        if not isinstance(value, str):
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if len(cleaned) >= 10 and cleaned[10:11] in ("T", " "):
            cleaned = cleaned[:10]
        return parse_iso_date(cleaned)

    @field_validator("direction", mode="before")
    @classmethod
    def validate_direction(cls, value: object) -> str | None:
        if not isinstance(value, str):
            return None
        cleaned = value.strip().lower()
        return cleaned if cleaned in _RECENT_DIRECTIONS else None

    @field_validator("quantity", mode="before")
    @classmethod
    def validate_quantity(cls, value: object) -> int | float | None:
        return _parse_recent_number(value, limit=MAX_QUANTITY)

    @field_validator("amount", "unit_price", "paid_amount", mode="before")
    @classmethod
    def validate_money(cls, value: object) -> int | float | None:
        return _parse_recent_number(value, limit=MAX_AMOUNT)

    @model_validator(mode="after")
    def validate_ranges(self) -> RecentEvent:
        if self.amount is not None and self.amount <= 0:
            raise ValueError("recent_event.amount must be positive")
        if self.unit_price is not None and self.unit_price <= 0:
            raise ValueError("recent_event.unit_price must be positive")
        if self.paid_amount is not None:
            if self.paid_amount < 0:
                raise ValueError("recent_event.paid_amount must be non-negative")
            if self.amount is not None and Decimal(str(self.paid_amount)) > Decimal(
                str(self.amount)
            ):
                raise ValueError("recent_event.paid_amount cannot exceed amount")
        if self.quantity is not None:
            if self.event_type in {"sale", "purchase", "sale_return"} and self.quantity <= 0:
                raise ValueError("recent_event.quantity must be positive")
            if self.event_type == "inventory_adjustment" and self.quantity == 0:
                raise ValueError("recent_event.quantity must be non-zero")
        return self


class PreviousResult(BaseModel):
    """The clarification the caller is answering. Not stored by this service."""

    model_config = ConfigDict(extra="ignore")

    type: Literal["clarification"] = "clarification"
    missing_fields: list[str] = Field(default_factory=list, max_length=12)
    question: str | None = Field(default=None, max_length=2000)


class InterpretContext(BaseModel):
    """Caller-supplied context and optional clarification continuation."""

    model_config = ConfigDict(extra="ignore")

    original_text: str | None = Field(default=None, max_length=4000)
    previous_result: PreviousResult | None = None
    known_items: list[str] = Field(default_factory=list)
    recent_items: list[str] = Field(default_factory=list)
    known_items_total: int | None = None
    recent_event: RecentEvent | None = None
    recent_events: list[RecentEvent] = Field(default_factory=list)

    @field_validator("known_items", mode="before")
    @classmethod
    def validate_known_items(cls, value: object) -> object:
        if value is None:
            return []
        if not isinstance(value, (list, tuple)):
            return value
        return sanitize_context_items(value, max_entries=MAX_KNOWN_ITEMS)

    @field_validator("recent_items", mode="before")
    @classmethod
    def validate_recent_items(cls, value: object) -> object:
        if value is None:
            return []
        if not isinstance(value, (list, tuple)):
            return value
        return sanitize_context_items(value, max_entries=MAX_RECENT_ITEMS)

    @field_validator("known_items_total", mode="before")
    @classmethod
    def validate_known_items_total(cls, value: object) -> int | None:
        return normalize_known_items_total(value)

    @field_validator("recent_event", mode="before")
    @classmethod
    def validate_recent_event(cls, value: object) -> RecentEvent | None:
        if value is None:
            return None
        if isinstance(value, RecentEvent):
            return value
        if not isinstance(value, dict):
            return None
        try:
            return RecentEvent.model_validate(value)
        except (ValidationError, ValueError):
            return None

    @field_validator("recent_events", mode="before")
    @classmethod
    def validate_recent_events(cls, value: object) -> list[RecentEvent]:
        if value is None or not isinstance(value, (list, tuple)):
            return []
        validated: list[RecentEvent] = []
        for idx, entry in enumerate(value):
            if isinstance(entry, RecentEvent):
                validated.append(entry)
            elif isinstance(entry, dict):
                normalized = dict(entry)
                nested_data = normalized.get("data")
                if isinstance(nested_data, dict):
                    for key, val in nested_data.items():
                        normalized.setdefault(key, val)
                if "id" not in normalized:
                    normalized["id"] = f"recent-{idx}"
                try:
                    validated.append(RecentEvent.model_validate(normalized))
                except (ValidationError, ValueError):
                    continue
            if len(validated) >= _MAX_RECENT_EVENTS:
                break
        return validated


class InterpretRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str = Field(min_length=1, max_length=4000)
    language: str = Field(
        default="en",
        pattern=r"^[A-Za-z]{2,8}(?:-[A-Za-z0-9]{2,8})?$",
    )
    context: InterpretContext | None = None
