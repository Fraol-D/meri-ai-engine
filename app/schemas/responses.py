"""Public interpretation results. No model-only fields are accepted."""

from __future__ import annotations

import math
import re
from datetime import date
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.interpreter.normalization import MAX_AMOUNT, MAX_QUANTITY

EventType = Literal[
    "sale",
    "sale_return",
    "expense",
    "purchase",
    "inventory_adjustment",
    "customer_debt",
    "debt_payment",
]
DebtDirection = Literal["owed_to_business", "owed_by_business"]
ChangeValue = int | float | str | None

_REQUIRED: dict[str, set[str]] = {
    "sale": {"item", "quantity", "amount"},
    "sale_return": {"item", "quantity", "amount"},
    "expense": {"description", "amount"},
    "purchase": {"item", "quantity", "amount"},
    "inventory_adjustment": {"item", "quantity", "reason"},
    "customer_debt": {"customer", "amount", "direction"},
    "debt_payment": {"customer", "amount"},
}
_ALLOWED: dict[str, set[str]] = {
    "sale": {
        "item",
        "quantity",
        "amount",
        "currency",
        "customer",
        "paid_amount",
        "date",
        "original_amount",
        "original_currency",
        "exchange_rate",
    },
    "sale_return": {
        "item",
        "quantity",
        "amount",
        "currency",
        "customer",
        "unit",
        "date",
        "original_amount",
        "original_currency",
        "exchange_rate",
    },
    "expense": {
        "description",
        "amount",
        "currency",
        "category",
        "date",
        "original_amount",
        "original_currency",
        "exchange_rate",
    },
    "purchase": {
        "item",
        "quantity",
        "amount",
        "currency",
        "supplier",
        "date",
        "original_amount",
        "original_currency",
        "exchange_rate",
    },
    "inventory_adjustment": {"item", "quantity", "reason", "date"},
    "customer_debt": {
        "customer",
        "amount",
        "direction",
        "currency",
        "date",
        "original_amount",
        "original_currency",
        "exchange_rate",
    },
    "debt_payment": {
        "customer",
        "amount",
        "currency",
        "date",
        "note",
        "original_amount",
        "original_currency",
        "exchange_rate",
    },
}
_INTERNAL_TERMS = (
    "amount_scope",
    "exchange_rate",
    "owed_to_business",
    "owed_by_business",
    "create_event",
    "update_event",
    "event_type",
    "event_id",
    "recent_event",
    "paid_amount",
    "debt_payment",
    "sale_return",
    "vague_",
)


class EventData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item: str | None = None
    quantity: int | float | None = None
    amount: int | float | None = None
    currency: str | None = None
    original_amount: int | float | None = None
    original_currency: str | None = None
    exchange_rate: int | float | None = None
    customer: str | None = None
    unit: str | None = None
    paid_amount: int | float | None = None
    supplier: str | None = None
    description: str | None = None
    category: str | None = None
    reason: str | None = None
    direction: DebtDirection | None = None
    date: str | None = None
    note: str | None = None


def _validate_event_contract(event_type: str, data: EventData) -> None:
    present = {key for key, value in data.model_dump().items() if value is not None}
    required = _REQUIRED[event_type]
    allowed = _ALLOWED[event_type]
    if not required <= present or not present <= allowed:
        raise ValueError("event data does not match the backend contract")
    _check_ranges(event_type, data)
    if data.currency is not None and (
        data.currency == "BIRR" or re.fullmatch(r"[A-Z]{3}", data.currency) is None
    ):
        raise ValueError("currency must be an ISO code")
    if data.original_currency is not None and (
        data.original_currency == "BIRR"
        or re.fullmatch(r"[A-Z]{3}", data.original_currency) is None
    ):
        raise ValueError("original_currency must be an ISO code")
    if data.date is not None:
        date.fromisoformat(data.date)


def _check_user_facing_text(text: str, label: str) -> None:
    lowered = text.lower()
    for term in _INTERNAL_TERMS:
        if term in lowered:
            raise ValueError(f"{label} exposed an internal term")


class CreateEventResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["create_event"]
    event_type: EventType
    data: EventData

    @model_validator(mode="after")
    def data_matches_contract(self) -> CreateEventResult:
        _validate_event_contract(self.event_type, self.data)
        return self


class UpdateEventResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["update_event"]
    event_id: str = Field(min_length=1)
    event_type: EventType
    data: EventData
    changes: dict[str, dict[Literal["from", "to"], ChangeValue]]
    message: str = Field(min_length=1)

    @model_validator(mode="after")
    def update_matches_contract(self) -> UpdateEventResult:
        if not self.event_id.strip():
            raise ValueError("event_id must not be blank")
        _validate_event_contract(self.event_type, self.data)
        if not self.changes:
            raise ValueError("update_event changes must not be empty")
        allowed = _ALLOWED[self.event_type]
        for field_name, delta in self.changes.items():
            if field_name not in allowed:
                raise ValueError(
                    f"change field {field_name!r} is not allowed for {self.event_type}"
                )
            if set(delta.keys()) != {"from", "to"}:
                raise ValueError("each change entry must have exactly 'from' and 'to' keys")
        _check_user_facing_text(self.message, "update_event message")
        return self


class QueryResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["query"]
    query: str = Field(min_length=1)


class ClarificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["clarification"]
    question: str = Field(min_length=1)
    missing_fields: list[str]
    options: list[str] | None = None
    reply_kind: Literal["info", "busy"] | None = None
    retry_after_seconds: int | None = Field(default=None, ge=5, le=300)

    @model_validator(mode="after")
    def question_is_user_facing(self) -> ClarificationResult:
        _check_user_facing_text(self.question, "clarification")
        if self.reply_kind != "busy" and len(self.missing_fields) == 0:
            raise ValueError("clarification missing_fields must not be empty")
        if self.options is not None and len(self.options) == 0:
            raise ValueError("clarification options must not be empty")
        if "amount_scope" in self.missing_fields and not self.options:
            raise ValueError("scope clarification must include non-empty options")
        return self


class BulkDeleteResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["bulk_delete"] = "bulk_delete"
    scope: Literal[
        "all",
        "sale",
        "expense",
        "purchase",
        "customer_debt",
        "inventory_adjustment",
    ] = "all"
    event_types: list[str] | None = None
    confirmed: Literal[True] = True


InterpretationResult = Annotated[
    CreateEventResult | UpdateEventResult | QueryResult | ClarificationResult | BulkDeleteResult,
    Field(discriminator="type"),
]


class TranscribeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str


def _is_finite_within(value: int | float | None, limit: Decimal) -> bool:
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, float) and not math.isfinite(value):
        return False
    parsed = Decimal(value) if isinstance(value, int) else Decimal(str(value))
    return parsed.is_finite() and abs(parsed) <= limit


def _to_decimal(value: int | float) -> Decimal:
    return Decimal(value) if isinstance(value, int) else Decimal(str(value))


def _check_ranges(event_type: str, data: EventData) -> None:
    if data.quantity is not None and not _is_finite_within(data.quantity, MAX_QUANTITY):
        raise ValueError("quantity must be finite and within allowed limits")
    if data.amount is not None and not _is_finite_within(data.amount, MAX_AMOUNT):
        raise ValueError("amount must be finite and within allowed limits")
    if data.paid_amount is not None and not _is_finite_within(data.paid_amount, MAX_AMOUNT):
        raise ValueError("paid_amount must be finite and within allowed limits")
    if data.original_amount is not None and (
        not _is_finite_within(data.original_amount, MAX_AMOUNT) or data.original_amount <= 0
    ):
        raise ValueError("original_amount must be positive and within allowed limits")
    if data.exchange_rate is not None and (
        not _is_finite_within(data.exchange_rate, MAX_AMOUNT) or data.exchange_rate <= 0
    ):
        raise ValueError("exchange_rate must be positive and within allowed limits")
    if event_type in {"sale", "purchase", "sale_return"}:
        if not (data.item and data.item.strip()):
            raise ValueError(f"{event_type} item must not be empty")
        if data.quantity is None or data.quantity <= 0 or data.amount is None or data.amount <= 0:
            raise ValueError("sale, purchase, and return need a positive quantity and amount")
        if data.unit is not None and not data.unit.strip():
            raise ValueError("unit must not be blank")
        if event_type == "sale" and data.paid_amount is not None:
            paid = _to_decimal(data.paid_amount)
            total = _to_decimal(data.amount)
            if paid < 0 or paid > total:
                raise ValueError("paid_amount must satisfy 0 <= paid_amount <= amount")
            if paid < total and not (data.customer and data.customer.strip()):
                raise ValueError("credit or partial-payment sale requires a customer")
    elif event_type == "expense":
        if data.amount is None or data.amount <= 0:
            raise ValueError("expense amount must be positive")
    elif event_type == "inventory_adjustment":
        if data.quantity is None or data.quantity == 0:
            raise ValueError("inventory quantity must not be zero")
    elif event_type == "customer_debt":
        if data.amount is None or data.amount <= 0:
            raise ValueError("debt amount must be positive")
        if not (data.customer and data.customer.strip()):
            raise ValueError("debt customer must not be empty")
        if data.direction not in {"owed_to_business", "owed_by_business"}:
            raise ValueError("debt direction is not allowed")
    elif event_type == "debt_payment":
        if data.amount is None or data.amount <= 0:
            raise ValueError("debt payment amount must be positive")
        if not (data.customer and data.customer.strip()):
            raise ValueError("debt payment customer must not be empty")
