"""Gemini chat client. The SDK is imported only when a request is sent."""

from __future__ import annotations

import inspect
import logging
import math
import random
import re
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Protocol, TypeVar

import httpx
from pydantic import ValidationError

from app.interpreter.raw import LLMRaw
from app.llm.errors import ProviderBadResponse, ProviderBusy, ProviderUnavailable

logger = logging.getLogger(__name__)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_API_KEY_PARAM_RE = re.compile(r"(?i)([?&](?:api_?key|key)=)[^&\s\"']+")
_RATE_LIMIT_TEXT_RE = re.compile(
    r"\b(?:resource_exhausted|quota|rate[ _-]?limit(?:ed|ing)?|too many requests)\b",
    re.IGNORECASE,
)
_RETRY_IN_TEXT_RE = re.compile(
    r"(?:please\s+)?retry\s+(?:in|after)\s+(\d+(?:\.\d+)?)\s*"
    r"(ms|milliseconds?|s|sec|secs|seconds?|m|min|mins|minutes?)\b",
    re.IGNORECASE,
)
_DURATION_STR_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s*"
    r"(ms|milliseconds?|s|sec|secs|seconds?|m|min|mins|minutes?)?\s*$",
    re.IGNORECASE,
)

DEFAULT_MAX_RETRIES = 2
DEFAULT_BACKOFF_SECONDS: tuple[float, ...] = (0.5, 1.5)
DEFAULT_JITTER_SECONDS = 0.1
MIN_ATTEMPT_TIMEOUT_SECONDS = 10.0
DEFAULT_TOTAL_BUDGET_SECONDS = 25.0
MIN_SERVER_DEADLINE_SECONDS = 10
_MAX_LOG_MESSAGE_CHARS = 200
_T = TypeVar("_T")


class ChatClient(Protocol):
    def complete(self, messages: list[dict[str, str]]) -> LLMRaw | dict[str, object]:
        """Return structured JSON or a validated model."""


class GeminiChatClient:
    """Google Gemini structured-output client. The default model is gemini-3.1-flash-lite."""

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_seconds: float,
        *,
        fallback_model: str | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_seconds: Sequence[float] = DEFAULT_BACKOFF_SECONDS,
        jitter_seconds: float = DEFAULT_JITTER_SECONDS,
        total_budget_seconds: float = DEFAULT_TOTAL_BUDGET_SECONDS,
        sleep: Callable[[float], None] | None = None,
        monotonic: Callable[[], float] | None = None,
        client_factory: Callable[[float], Any] | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("GEMINI_API_KEY is not set.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative.")
        if total_budget_seconds <= 0:
            raise ValueError("total_budget_seconds must be positive.")
        if jitter_seconds < 0:
            raise ValueError("jitter_seconds must be non-negative.")

        self._api_key = api_key
        self._model = model
        cleaned_fallback = (fallback_model or "").strip() or None
        self._fallback_model = cleaned_fallback if cleaned_fallback != model else None
        self._timeout = float(timeout_seconds)
        self._max_retries = max_retries
        self._backoff_seconds = tuple(float(delay) for delay in backoff_seconds)
        self._jitter_seconds = float(jitter_seconds)
        self._total_budget_seconds = float(total_budget_seconds)
        self._sleep_fn = sleep
        self._monotonic_fn = monotonic
        self._client_factory = client_factory

    def complete(self, messages: list[dict[str, str]]) -> LLMRaw:
        content = self._run_with_retries(
            lambda model, timeout_seconds, client: self._invoke_generate(
                messages,
                model=model,
                timeout_seconds=timeout_seconds,
                client=client,
            ),
            manage_sdk_client=self._uses_default_generate(),
        )
        return _parse_raw(content)

    def transcribe_audio(
        self,
        audio_bytes: bytes,
        mime_type: str,
        *,
        instruction: str,
    ) -> str:
        return self._run_with_retries(
            lambda model, timeout_seconds, client: self._generate_transcription(
                audio_bytes,
                mime_type,
                instruction=instruction,
                model=model,
                timeout_seconds=timeout_seconds,
                client=client,
            ),
            manage_sdk_client=True,
        )

    def _run_with_retries(
        self,
        invoke: Callable[[str, float, Any], _T],
        *,
        manage_sdk_client: bool = True,
    ) -> _T:
        start = self._monotonic()
        deadline = start + self._total_budget_seconds
        total_primary_attempts = 1 + self._max_retries
        sdk_client: Any = None
        if manage_sdk_client:
            initial_timeout = self._attempt_timeout(self._total_budget_seconds)
            sdk_client = self._create_sdk_client(initial_timeout)

        try:
            exhausted_transient = False
            attempts_made = 0
            all_rate_limited = True
            retry_after_seconds: float | None = None
            for attempt in range(1, total_primary_attempts + 1):
                remaining = deadline - self._monotonic()
                if remaining <= 0 or (attempt > 1 and remaining < MIN_ATTEMPT_TIMEOUT_SECONDS):
                    logger.error(
                        "Gemini retry budget exhausted: model=%s attempt=%d budget=%.2fs",
                        self._model,
                        attempt,
                        self._total_budget_seconds,
                    )
                    exhausted_transient = True
                    break

                attempts_made += 1
                attempt_timeout = self._attempt_timeout(remaining)
                try:
                    result = invoke(self._model, attempt_timeout, sdk_client)
                except ProviderBadResponse:
                    logger.warning(
                        "Gemini returned an invalid response: model=%s attempt=%d",
                        self._model,
                        attempt,
                    )
                    raise
                except Exception as exc:  # noqa: BLE001
                    rate_limited = _is_rate_limit_error(exc)
                    if rate_limited:
                        extracted_delay = _extract_retry_after_seconds(exc)
                        if extracted_delay is not None:
                            retry_after_seconds = extracted_delay
                    else:
                        all_rate_limited = False
                    transient = rate_limited or _is_transient_error(exc)
                    has_more_primary = attempt < total_primary_attempts
                    delay = (
                        self._retry_delay(attempt - 1) if (transient and has_more_primary) else 0.0
                    )
                    rem_after_err = deadline - self._monotonic()
                    can_retry = (
                        transient
                        and has_more_primary
                        and (rem_after_err - delay) >= MIN_ATTEMPT_TIMEOUT_SECONDS
                    )
                    will_try_fallback = (
                        transient
                        and not can_retry
                        and self._fallback_model is not None
                        and rem_after_err >= MIN_ATTEMPT_TIMEOUT_SECONDS
                    )
                    self._log_failure(
                        exc,
                        model=self._model,
                        attempt=attempt,
                        will_continue=can_retry or will_try_fallback,
                    )
                    if not transient:
                        raise ProviderUnavailable() from None
                    if can_retry:
                        if delay > 0:
                            self._sleep(delay)
                        continue
                    exhausted_transient = True
                    break

                logger.info(
                    "Gemini request succeeded: model=%s attempt=%d fallback=false",
                    self._model,
                    attempt,
                )
                return result

            if exhausted_transient and self._fallback_model is not None:
                remaining = deadline - self._monotonic()
                if remaining >= MIN_ATTEMPT_TIMEOUT_SECONDS:
                    attempt_timeout = self._attempt_timeout(remaining)
                    attempts_made += 1
                    fallback_attempt = attempts_made
                    logger.info(
                        "Trying Gemini fallback model: primary=%s fallback=%s timeout=%.2fs",
                        self._model,
                        self._fallback_model,
                        attempt_timeout,
                    )
                    try:
                        result = invoke(self._fallback_model, attempt_timeout, sdk_client)
                    except ProviderBadResponse:
                        logger.warning(
                            "Gemini fallback returned an invalid response: model=%s attempt=%d",
                            self._fallback_model,
                            fallback_attempt,
                        )
                        raise
                    except Exception as exc:  # noqa: BLE001
                        rate_limited = _is_rate_limit_error(exc)
                        if rate_limited:
                            extracted_delay = _extract_retry_after_seconds(exc)
                            if extracted_delay is not None:
                                retry_after_seconds = extracted_delay
                        else:
                            all_rate_limited = False
                        self._log_failure(
                            exc,
                            model=self._fallback_model,
                            attempt=fallback_attempt,
                            will_continue=False,
                        )
                        if attempts_made > 0 and all_rate_limited:
                            raise ProviderBusy(retry_after_seconds) from None
                        raise ProviderUnavailable() from None

                    logger.info(
                        "Gemini request succeeded: model=%s attempt=%d fallback=true",
                        self._fallback_model,
                        fallback_attempt,
                    )
                    return result

            if attempts_made > 0 and all_rate_limited:
                raise ProviderBusy(retry_after_seconds) from None
            raise ProviderUnavailable() from None
        finally:
            if sdk_client is not None:
                close = getattr(sdk_client, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:  # noqa: BLE001
                        pass

    def _generate(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        timeout_seconds: float | None = None,
        client: Any = None,
    ) -> str:
        try:
            from google.genai import types
        except Exception as exc:  # noqa: BLE001
            logger.error("Gemini SDK import failed: %s", type(exc).__name__)
            raise ProviderUnavailable() from None

        effective_model = model or self._model
        effective_timeout = self._timeout if timeout_seconds is None else timeout_seconds
        sdk_client = client if client is not None else self._create_sdk_client(effective_timeout)

        system_text = next(
            (item["content"] for item in messages if item["role"] == "system"),
            None,
        )
        user_text = next(item["content"] for item in messages if item["role"] == "user")
        response = sdk_client.models.generate_content(
            model=effective_model,
            contents=user_text,
            config=types.GenerateContentConfig(
                system_instruction=system_text,
                temperature=0,
                response_mime_type="application/json",
                response_json_schema=LLMRaw.model_json_schema(),
                http_options=_build_http_options(types, effective_timeout),
            ),
        )
        content = response.text
        if not content or not content.strip():
            raise ProviderBadResponse()
        return content

    def _generate_transcription(
        self,
        audio_bytes: bytes,
        mime_type: str,
        *,
        instruction: str,
        model: str | None = None,
        timeout_seconds: float | None = None,
        client: Any = None,
    ) -> str:
        try:
            from google.genai import types
        except Exception as exc:  # noqa: BLE001
            logger.error("Gemini SDK import failed: %s", type(exc).__name__)
            raise ProviderUnavailable() from None

        effective_model = model or self._model
        effective_timeout = self._timeout if timeout_seconds is None else timeout_seconds
        sdk_client = client if client is not None else self._create_sdk_client(effective_timeout)

        audio_part = types.Part.from_bytes(data=audio_bytes, mime_type=mime_type)
        response = sdk_client.models.generate_content(
            model=effective_model,
            contents=[instruction, audio_part],
            config=types.GenerateContentConfig(
                temperature=0,
                http_options=_build_http_options(types, effective_timeout),
            ),
        )
        content = getattr(response, "text", None)
        if content is None:
            return ""
        return str(content).strip()

    def _create_sdk_client(self, timeout_seconds: float) -> Any:
        if self._client_factory is not None:
            return self._client_factory(timeout_seconds)
        try:
            from google import genai
            from google.genai import types
        except Exception as exc:  # noqa: BLE001
            logger.error("Gemini SDK import failed: %s", type(exc).__name__)
            raise ProviderUnavailable() from None
        return genai.Client(
            api_key=self._api_key,
            http_options=_build_http_options(types, timeout_seconds),
        )

    def _uses_default_generate(self) -> bool:
        return getattr(self._generate, "__func__", self._generate) is _DEFAULT_GENERATE

    def _invoke_generate(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        timeout_seconds: float,
        client: Any,
    ) -> str:
        if self._uses_default_generate():
            return self._generate(
                messages,
                model=model,
                timeout_seconds=timeout_seconds,
                client=client,
            )
        params = inspect.signature(self._generate).parameters
        has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs: dict[str, Any] = {}
        if has_var_kw or "model" in params:
            kwargs["model"] = model
        if has_var_kw or "timeout_seconds" in params:
            kwargs["timeout_seconds"] = timeout_seconds
        if has_var_kw or "client" in params:
            kwargs["client"] = client
        return self._generate(messages, **kwargs)

    def _attempt_timeout(self, remaining: float) -> float:
        max_timeout = max(MIN_ATTEMPT_TIMEOUT_SECONDS, self._timeout)
        return max(MIN_ATTEMPT_TIMEOUT_SECONDS, min(max_timeout, remaining))

    def _retry_delay(self, retry_index: int) -> float:
        if not self._backoff_seconds:
            return 0.0
        base = (
            self._backoff_seconds[retry_index]
            if retry_index < len(self._backoff_seconds)
            else self._backoff_seconds[-1]
        )
        if base <= 0:
            return 0.0
        jitter = random.uniform(0.0, self._jitter_seconds) if self._jitter_seconds > 0 else 0.0
        return base + jitter

    def _sleep(self, seconds: float) -> None:
        if self._sleep_fn is not None:
            self._sleep_fn(seconds)
        else:
            time.sleep(seconds)

    def _monotonic(self) -> float:
        if self._monotonic_fn is not None:
            return self._monotonic_fn()
        return time.monotonic()

    def _log_failure(
        self,
        exc: Exception,
        *,
        model: str,
        attempt: int,
        will_continue: bool,
    ) -> None:
        log_fn = logger.warning if will_continue else logger.error
        log_fn(
            "Gemini request failed: model=%s attempt=%d error=%s status=%s message=%s",
            model,
            attempt,
            type(exc).__name__,
            _format_status(exc),
            _sanitize_message(exc, self._api_key),
        )


_DEFAULT_GENERATE = GeminiChatClient._generate


def _build_http_options(types: Any, timeout_seconds: float) -> Any:
    timeout_ms = max(1, int(timeout_seconds * 1000))
    server_deadline_seconds = max(MIN_SERVER_DEADLINE_SECONDS, math.ceil(timeout_seconds))
    return types.HttpOptions(
        timeout=timeout_ms,
        headers={"X-Server-Timeout": str(server_deadline_seconds)},
    )


def _extract_status_code(exc: Exception) -> int | None:
    for attr in ("code", "status_code", "status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    response = getattr(exc, "response", None)
    if response is not None:
        value = getattr(response, "status_code", None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _format_status(exc: Exception) -> str:
    code = _extract_status_code(exc)
    status_text = getattr(exc, "status", None)
    clean_text = status_text.strip() if isinstance(status_text, str) and status_text.strip() else ""
    if code is not None and clean_text:
        return f"{code} ({clean_text})"
    if code is not None:
        return str(code)
    if clean_text:
        return clean_text
    return "none"


def _sanitize_message(exc: Exception, api_key: str) -> str:
    raw = getattr(exc, "message", None)
    text = raw if isinstance(raw, str) and raw.strip() else str(exc)
    text = " ".join(text.split())
    if api_key:
        text = text.replace(api_key, "[REDACTED]")
    text = _API_KEY_PARAM_RE.sub(r"\1[REDACTED]", text)
    if len(text) > _MAX_LOG_MESSAGE_CHARS:
        text = text[: _MAX_LOG_MESSAGE_CHARS - 3] + "..."
    return text or "(no message)"


def _extract_status_text(exc: Exception) -> str | None:
    status = getattr(exc, "status", None)
    if isinstance(status, str) and status.strip():
        return status.strip()
    details = getattr(exc, "details", None)
    if isinstance(details, dict):
        for candidate in (
            details.get("status"),
            details.get("error", {}).get("status")
            if isinstance(details.get("error"), dict)
            else None,
        ):
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
    return None


def _iter_error_texts(exc: Exception) -> list[str]:
    texts: list[str] = []
    raw_message = getattr(exc, "message", None)
    if isinstance(raw_message, str) and raw_message.strip():
        texts.append(raw_message)
    details = getattr(exc, "details", None)
    if isinstance(details, dict):
        error_obj = details.get("error")
        for container in (error_obj, details):
            if not isinstance(container, dict):
                continue
            msg = container.get("message")
            if isinstance(msg, str) and msg.strip():
                texts.append(msg)
            nested = container.get("details")
            if isinstance(nested, list):
                for entry in nested:
                    if isinstance(entry, dict):
                        for key in ("reason", "message"):
                            val = entry.get(key)
                            if isinstance(val, str) and val.strip():
                                texts.append(val)
    exc_text = str(exc)
    if exc_text.strip():
        texts.append(exc_text)
    return texts


def _is_rate_limit_error(exc: Exception) -> bool:
    if isinstance(
        exc,
        (
            ProviderBadResponse,
            ProviderUnavailable,
            ValidationError,
            ValueError,
            TimeoutError,
            ConnectionError,
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.RemoteProtocolError,
        ),
    ):
        return False

    code = _extract_status_code(exc)
    if code == 429:
        return True
    if code is not None and 500 <= code < 600:
        return False

    status_text = _extract_status_text(exc)
    if status_text and status_text.upper() == "RESOURCE_EXHAUSTED":
        return True

    if code in {400, 401, 404}:
        return False

    return any(_RATE_LIMIT_TEXT_RE.search(text) is not None for text in _iter_error_texts(exc))


def _unit_to_seconds(value: float, unit: str | None) -> float:
    if not unit:
        return value
    lowered = unit.lower()
    if lowered.startswith("ms") or lowered.startswith("millisecond"):
        return value / 1000.0
    if lowered.startswith("m"):
        return value * 60.0
    return value


def _parse_retry_delay(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return float(value) if value >= 0 else None
    if isinstance(value, dict):
        if "seconds" in value or "nanos" in value:
            sec = value.get("seconds", 0)
            nanos = value.get("nanos", 0)
            if isinstance(sec, bool) or isinstance(nanos, bool):
                return None
            try:
                total = float(sec) + float(nanos) / 1_000_000_000.0
            except (TypeError, ValueError):
                return None
            if math.isfinite(total) and total >= 0:
                return total
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        match = _DURATION_STR_RE.match(stripped)
        if match is not None:
            amount = float(match.group(1))
            if not math.isfinite(amount) or amount < 0:
                return None
            return _unit_to_seconds(amount, match.group(2))
        try:
            dt = parsedate_to_datetime(stripped)
        except (TypeError, ValueError, IndexError):
            return None
        if dt is None:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        delta = (dt - datetime.now(UTC)).total_seconds()
        return max(0.0, delta)
    return None


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    for attr in ("retry_after_seconds", "retry_after"):
        parsed = _parse_retry_delay(getattr(exc, attr, None))
        if parsed is not None:
            return parsed

    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers is not None and hasattr(headers, "items"):
        for key, value in headers.items():
            if isinstance(key, str) and key.lower() == "retry-after":
                parsed = _parse_retry_delay(value)
                if parsed is not None:
                    return parsed

    details = getattr(exc, "details", None)
    if isinstance(details, dict):
        containers: list[dict[str, Any]] = []
        error_obj = details.get("error")
        if isinstance(error_obj, dict):
            containers.append(error_obj)
        containers.append(details)
        for container in containers:
            nested = container.get("details")
            if isinstance(nested, list):
                for entry in nested:
                    if isinstance(entry, dict):
                        for key in (
                            "retryDelay",
                            "retry_delay",
                            "retry_after_seconds",
                            "retry_after",
                        ):
                            parsed = _parse_retry_delay(entry.get(key))
                            if parsed is not None:
                                return parsed
            for key in ("retryDelay", "retry_delay", "retry_after_seconds", "retry_after"):
                parsed = _parse_retry_delay(container.get(key))
                if parsed is not None:
                    return parsed

    for text in _iter_error_texts(exc):
        match = _RETRY_IN_TEXT_RE.search(text)
        if match is not None:
            amount = float(match.group(1))
            if math.isfinite(amount) and amount >= 0:
                return _unit_to_seconds(amount, match.group(2))
    return None


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, (ProviderBadResponse, ProviderUnavailable, ValidationError, ValueError)):
        return False
    if _is_rate_limit_error(exc):
        return True
    if isinstance(
        exc,
        (
            TimeoutError,
            ConnectionError,
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.RemoteProtocolError,
        ),
    ):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return code == 429 or 500 <= code < 600

    try:
        from google.genai import errors as genai_errors
    except Exception:  # noqa: BLE001
        genai_errors = None

    if genai_errors is not None:
        if isinstance(exc, genai_errors.ServerError):
            return True
        if isinstance(exc, genai_errors.ClientError):
            return _extract_status_code(exc) == 429
        if isinstance(exc, genai_errors.APIError):
            code = _extract_status_code(exc)
            return code == 429 or (code is not None and 500 <= code < 600)

    code = _extract_status_code(exc)
    if code is not None:
        return code == 429 or 500 <= code < 600
    return False


def _parse_raw(content: str) -> LLMRaw:
    text = content.strip()
    if text.startswith("```"):
        text = _FENCE_RE.sub("", text).strip()
    try:
        return LLMRaw.model_validate_json(text)
    except (ValidationError, ValueError):
        raise ProviderBadResponse() from None
