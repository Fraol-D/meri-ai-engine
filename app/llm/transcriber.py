"""Gemini audio transcription using the shared Gemini client."""

from __future__ import annotations

from typing import Protocol

from app.llm.client import DEFAULT_TOTAL_BUDGET_SECONDS, GeminiChatClient
from app.llm.provider import DEFAULT_GEMINI_MODEL

TRANSCRIPTION_INSTRUCTION = (
    "Transcribe the spoken audio verbatim in English. "
    "Return only the exact spoken words. "
    "Do not include commentary, explanations, timestamps, formatting, or translation notes. "
    "If there is no intelligible speech, return an empty string."
)


class AudioClient(Protocol):
    def transcribe_audio(
        self,
        audio_bytes: bytes,
        mime_type: str,
        *,
        instruction: str,
    ) -> str:
        """Return verbatim transcription text for an inline audio clip."""


class AudioTranscriber(Protocol):
    def transcribe(self, audio_bytes: bytes, mime_type: str) -> str:
        """Transcribe an audio clip into stripped text."""


class GeminiTranscriber:
    """Gemini audio transcriber backed by GeminiChatClient."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_GEMINI_MODEL,
        timeout_seconds: float = 30.0,
        fallback_model: str | None = None,
        client: AudioClient | None = None,
        *,
        total_budget_seconds: float = DEFAULT_TOTAL_BUDGET_SECONDS,
    ) -> None:
        if not api_key.strip():
            raise ValueError("GEMINI_VOICE_API_KEY is not set.")
        self._client: AudioClient = client or GeminiChatClient(
            api_key=api_key,
            model=model,
            timeout_seconds=timeout_seconds,
            fallback_model=fallback_model,
            total_budget_seconds=total_budget_seconds,
        )

    def transcribe(self, audio_bytes: bytes, mime_type: str) -> str:
        return self._client.transcribe_audio(
            audio_bytes,
            mime_type,
            instruction=TRANSCRIPTION_INSTRUCTION,
        ).strip()
