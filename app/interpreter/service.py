"""Orchestrates rules, the provider, and semantic validation."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from app.interpreter.continuation import (
    Continuation,
    _parse_frontend_continuation,
    resolve_utterance,
)
from app.interpreter.corrections import replacement_clarification
from app.interpreter.followup import try_followup_correction
from app.interpreter.multi_item import multi_item_cancel_clarification
from app.interpreter.raw import Draft
from app.interpreter.rules import analyze, bulk_delete_event_types, draft_from_evidence
from app.interpreter.validation import (
    bulk_delete_cancelled_clarification,
    bulk_delete_confirmation_clarification,
    busy_clarification,
    chitchat_clarification,
    compound_request_clarification,
    finalize,
    targeted_unknown_clarification,
    unknown_clarification,
    unsupported_profit_clarification,
)
from app.llm.errors import ProviderBadResponse, ProviderBusy, ProviderUnavailable
from app.llm.provider import LLMProvider
from app.schemas.requests import RecentEvent
from app.schemas.responses import BulkDeleteResult, InterpretationResult

logger = logging.getLogger(__name__)


class EmptyUtterance(ValueError):
    """The request text was empty after trimming."""


class InterpreterService:
    def __init__(self, provider: LLMProvider | None = None) -> None:
        self.provider = provider

    def interpret(
        self,
        text: str,
        language: str = "en",
        continuation: Continuation | None = None,
        *,
        known_items: Sequence[str] | None = None,
        recent_items: Sequence[str] | None = None,
        known_items_total: int | None = None,
        recent_event: RecentEvent | None = None,
        recent_events: Sequence[RecentEvent] | None = None,
    ) -> InterpretationResult:
        return interpret_text(
            text,
            language,
            self.provider,
            continuation,
            known_items=known_items,
            recent_items=recent_items,
            known_items_total=known_items_total,
            recent_event=recent_event,
            recent_events=recent_events,
        )


def interpret_text(
    text: str,
    language: str = "en",
    provider: LLMProvider | None = None,
    continuation: Continuation | None = None,
    *,
    known_items: Sequence[str] | None = None,
    recent_items: Sequence[str] | None = None,
    known_items_total: int | None = None,
    recent_event: RecentEvent | None = None,
    recent_events: Sequence[RecentEvent] | None = None,
) -> InterpretationResult:
    effective_known = (
        known_items
        if known_items is not None
        else (continuation.known_items if continuation is not None else ())
    )
    effective_recent = (
        recent_items
        if recent_items is not None
        else (continuation.recent_items if continuation is not None else ())
    )
    effective_known_total = (
        known_items_total
        if known_items_total is not None
        else (continuation.known_items_total if continuation is not None else None)
    )
    effective_recent_event = (
        recent_event
        if recent_event is not None
        else (continuation.recent_event if continuation is not None else None)
    )
    raw_recent_events = (
        tuple(recent_events)
        if recent_events is not None
        else (continuation.recent_events if continuation is not None else ())
    )
    effective_recent_events = raw_recent_events
    if effective_recent_event is not None and all(
        ev.id != effective_recent_event.id for ev in raw_recent_events
    ):
        effective_recent_events = (effective_recent_event, *raw_recent_events)

    raw_trimmed = text.replace("\r\n", "\n").strip()
    if not raw_trimmed:
        raise EmptyUtterance()

    has_pending_clarification = bool(
        (continuation is not None and continuation.original_text.strip())
        or _parse_frontend_continuation(raw_trimmed) is not None
    )
    if effective_recent_event is not None and not has_pending_clarification:
        followup = try_followup_correction(
            raw_trimmed,
            effective_recent_event,
            known_items=effective_known,
            recent_items=effective_recent,
        )
        if followup is not None:
            return followup

    resolved = resolve_utterance(text, continuation)
    if resolved.bulk_delete_action == "confirm":
        scope = resolved.bulk_delete_scope or "all"
        return BulkDeleteResult(
            scope=scope,
            event_types=bulk_delete_event_types(scope),
            confirmed=True,
        )
    if resolved.bulk_delete_action == "cancel":
        return bulk_delete_cancelled_clarification()
    if resolved.bulk_delete_action == "reask":
        return bulk_delete_confirmation_clarification(resolved.bulk_delete_scope or "all")
    if resolved.cancelled_multi_item:
        return multi_item_cancel_clarification(language=language)
    if resolved.unrelated_message:
        return unknown_clarification()
    if resolved.unresolved_correction:
        return replacement_clarification(resolved.text, resolved.ambiguous_number)
    cleaned = resolved.text
    if not cleaned:
        raise EmptyUtterance()
    evidence = analyze(cleaned)
    if evidence.speech == "chitchat":
        return chitchat_clarification()
    if evidence.speech == "compound_request":
        return compound_request_clarification()
    if evidence.speech == "unsupported_profit":
        return unsupported_profit_clarification()
    if evidence.speech == "bulk_delete":
        return bulk_delete_confirmation_clarification(evidence.bulk_delete_scope or "all")
    draft: Draft
    if evidence.speech == "unknown":
        if provider is None:
            return targeted_unknown_clarification(evidence)
        try:
            draft = provider.interpret(cleaned, language)
        except ProviderBusy as exc:
            logger.warning(
                "LLM provider rate-limited (%s); returning busy clarification (retry_after=%ds).",
                type(exc).__name__,
                exc.retry_after_seconds,
            )
            return busy_clarification(exc.retry_after_seconds)
        except (ProviderUnavailable, ProviderBadResponse) as exc:
            logger.warning(
                "LLM provider failed (%s); falling back to deterministic clarification.",
                type(exc).__name__,
            )
            return targeted_unknown_clarification(evidence)
    else:
        draft = draft_from_evidence(evidence)
    return finalize(
        draft,
        cleaned,
        known_items=effective_known,
        recent_items=effective_recent,
        known_items_total=effective_known_total,
        confirmed_new_item=resolved.confirmed_new_item,
        recent_event=effective_recent_event,
        recent_events=effective_recent_events,
        language=language,
    )
