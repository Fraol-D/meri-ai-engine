"""Orchestrates rules, the provider, and semantic validation."""

from __future__ import annotations

import logging

from app.interpreter.continuation import Continuation, resolve_utterance
from app.interpreter.corrections import replacement_clarification
from app.interpreter.raw import Draft
from app.interpreter.rules import analyze, draft_from_evidence
from app.interpreter.validation import (
    chitchat_clarification,
    compound_request_clarification,
    finalize,
    targeted_unknown_clarification,
    unknown_clarification,
    unsupported_profit_clarification,
)
from app.llm.errors import ProviderBadResponse, ProviderUnavailable
from app.llm.provider import LLMProvider
from app.schemas.responses import InterpretationResult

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
    ) -> InterpretationResult:
        return interpret_text(text, language, self.provider, continuation)


def interpret_text(
    text: str,
    language: str = "en",
    provider: LLMProvider | None = None,
    continuation: Continuation | None = None,
) -> InterpretationResult:
    resolved = resolve_utterance(text, continuation)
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
    draft: Draft
    if evidence.speech == "unknown":
        if provider is None:
            return targeted_unknown_clarification(evidence)
        try:
            draft = provider.interpret(cleaned, language)
        except (ProviderUnavailable, ProviderBadResponse) as exc:
            logger.warning(
                "LLM provider failed (%s); falling back to deterministic clarification.",
                type(exc).__name__,
            )
            return targeted_unknown_clarification(evidence)
    else:
        draft = draft_from_evidence(evidence)
    return finalize(draft, cleaned)
