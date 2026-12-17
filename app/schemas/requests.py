"""Interpret request. business_id is not required and is ignored."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.interpreter.units import (
    MAX_KNOWN_ITEMS,
    MAX_RECENT_ITEMS,
    normalize_known_items_total,
    sanitize_context_items,
)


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


class InterpretRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str = Field(min_length=1, max_length=4000)
    language: str = Field(
        default="en",
        pattern=r"^[A-Za-z]{2,8}(?:-[A-Za-z0-9]{2,8})?$",
    )
    context: InterpretContext | None = None
