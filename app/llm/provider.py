"""One Gemini provider. Credentials stay on the server."""

from __future__ import annotations

from typing import Protocol

from pydantic import ValidationError

from app.interpreter.prompts import SYSTEM_PROMPT, user_prompt
from app.interpreter.raw import Draft, LLMRaw, draft_from_llm
from app.llm.client import DEFAULT_TOTAL_BUDGET_SECONDS, ChatClient, GeminiChatClient
from app.llm.errors import ProviderBadResponse, ProviderBusy, ProviderUnavailable

DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"


class LLMProvider(Protocol):
    def interpret(self, text: str, language: str) -> Draft:
        """Return a structured draft. Callers still validate it."""


class GeminiProvider:
    """Gemini chat provider. The model id defaults to gemini-3.1-flash-lite."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_GEMINI_MODEL,
        timeout_seconds: float = 30.0,
        fallback_model: str | None = None,
        client: ChatClient | None = None,
        *,
        total_budget_seconds: float = DEFAULT_TOTAL_BUDGET_SECONDS,
    ) -> None:
        if not api_key.strip():
            raise ValueError("GEMINI_API_KEY is not set.")
        self._client = client or GeminiChatClient(
            api_key=api_key,
            model=model,
            timeout_seconds=timeout_seconds,
            fallback_model=fallback_model,
            total_budget_seconds=total_budget_seconds,
        )

    def interpret(self, text: str, language: str) -> Draft:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt(text, language)},
        ]
        had_bad_response = False
        for _ in range(2):
            try:
                payload = self._client.complete(messages)
            except ProviderBusy:
                if had_bad_response:
                    raise ProviderUnavailable() from None
                raise
            except ProviderUnavailable:
                raise
            except ProviderBadResponse:
                had_bad_response = True
                continue
            try:
                raw = payload if isinstance(payload, LLMRaw) else LLMRaw.model_validate(payload)
                return draft_from_llm(raw)
            except (ValidationError, ValueError):
                had_bad_response = True
                continue
        raise ProviderBadResponse()
