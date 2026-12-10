"""Unit tests for GeminiChatClient retries, budget, fallback model, and logging."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from google import genai
from google.genai import errors as genai_errors
from google.genai._api_client import populate_server_timeout_header
from pydantic import ValidationError

from app.config import DEFAULT_GEMINI_FALLBACK_MODEL, Settings, load_settings
from app.llm.client import (
    DEFAULT_TOTAL_BUDGET_SECONDS,
    MIN_ATTEMPT_TIMEOUT_SECONDS,
    MIN_SERVER_DEADLINE_SECONDS,
    GeminiChatClient,
)
from app.llm.errors import ProviderBadResponse, ProviderUnavailable
from app.main import build_provider, build_transcriber

MESSAGES = [
    {"role": "system", "content": "Extract structured bookkeeping JSON."},
    {"role": "user", "content": "Client took coffees home."},
]
VALID_JSON = '{"kind":"clarification","query":null}'


def _server_error(code: int = 503, message: str = "The model is overloaded.") -> Exception:
    return genai_errors.ServerError(
        code,
        {"error": {"code": code, "message": message, "status": "UNAVAILABLE"}},
    )


def _client_error(
    code: int,
    message: str = "Request rejected.",
    status: str = "INVALID_ARGUMENT",
) -> Exception:
    return genai_errors.ClientError(
        code,
        {"error": {"code": code, "message": message, "status": status}},
    )


class _FakeModels:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        outcome = self._outcomes.pop(0)
        if callable(outcome):
            outcome = outcome(model=model, contents=contents, config=config)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(text=outcome)


class _FakeSDKClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self.models = _FakeModels(outcomes)
        self.closed = False

    def close(self) -> None:
        self.closed = True


def _make_client(
    outcomes: list[Any],
    *,
    api_key: str = "sk-test-secret-key-999",
    model: str = "gemini-3.1-flash-lite",
    fallback_model: str | None = None,
    timeout_seconds: float = 30.0,
    max_retries: int = 2,
    backoff_seconds: tuple[float, ...] = (0.0, 0.0),
    jitter_seconds: float = 0.0,
    total_budget_seconds: float = DEFAULT_TOTAL_BUDGET_SECONDS,
    sleep: Any = None,
    monotonic: Any = None,
) -> tuple[GeminiChatClient, _FakeSDKClient, list[float]]:
    fake_sdk = _FakeSDKClient(outcomes)
    created_timeouts: list[float] = []

    def factory(timeout: float) -> _FakeSDKClient:
        created_timeouts.append(timeout)
        return fake_sdk

    client = GeminiChatClient(
        api_key=api_key,
        model=model,
        timeout_seconds=timeout_seconds,
        fallback_model=fallback_model,
        max_retries=max_retries,
        backoff_seconds=backoff_seconds,
        jitter_seconds=jitter_seconds,
        total_budget_seconds=total_budget_seconds,
        sleep=sleep,
        monotonic=monotonic,
        client_factory=factory,
    )
    return client, fake_sdk, created_timeouts


def test_success_on_first_try() -> None:
    client, fake_sdk, created = _make_client([VALID_JSON])
    result = client.complete(MESSAGES)

    assert result.kind == "clarification"
    assert len(fake_sdk.models.calls) == 1
    assert fake_sdk.models.calls[0]["model"] == "gemini-3.1-flash-lite"
    assert len(created) == 1
    assert fake_sdk.closed is True


def test_server_error_then_success_retries_and_reuses_client() -> None:
    sleeps: list[float] = []
    client, fake_sdk, created = _make_client(
        [_server_error(503), VALID_JSON],
        backoff_seconds=(0.5, 1.5),
        jitter_seconds=0.0,
        sleep=sleeps.append,
    )

    result = client.complete(MESSAGES)

    assert result.kind == "clarification"
    assert len(fake_sdk.models.calls) == 2
    assert len(created) == 1
    assert sleeps == [0.5]


def test_rate_limit_429_then_success() -> None:
    client, fake_sdk, created = _make_client(
        [_client_error(429, "Quota exceeded", status="RESOURCE_EXHAUSTED"), VALID_JSON],
    )

    result = client.complete(MESSAGES)

    assert result.kind == "clarification"
    assert len(fake_sdk.models.calls) == 2
    assert len(created) == 1


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ReadTimeout("read timed out"),
        httpx.ConnectError("connection refused"),
    ],
)
def test_httpx_transient_errors_are_retried(exc: Exception) -> None:
    client, fake_sdk, _ = _make_client([exc, VALID_JSON])

    result = client.complete(MESSAGES)

    assert result.kind == "clarification"
    assert len(fake_sdk.models.calls) == 2


def test_three_server_errors_raise_provider_unavailable_with_exact_three_attempts() -> None:
    sleeps: list[float] = []
    client, fake_sdk, created = _make_client(
        [_server_error(503), _server_error(500), _server_error(504)],
        backoff_seconds=(0.5, 1.5),
        jitter_seconds=0.0,
        sleep=sleeps.append,
    )

    with pytest.raises(ProviderUnavailable):
        client.complete(MESSAGES)

    assert len(fake_sdk.models.calls) == 3
    assert len(created) == 1
    assert sleeps == [0.5, 1.5]
    assert fake_sdk.closed is True


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
def test_non_transient_client_errors_do_not_retry_or_fallback(status_code: int) -> None:
    client, fake_sdk, _ = _make_client(
        [_client_error(status_code, f"Client error {status_code}"), VALID_JSON],
        fallback_model="gemini-2.5-flash-lite",
    )

    with pytest.raises(ProviderUnavailable):
        client.complete(MESSAGES)

    assert len(fake_sdk.models.calls) == 1
    assert fake_sdk.models.calls[0]["model"] == "gemini-3.1-flash-lite"


def test_bad_response_and_json_parse_error_do_not_retry() -> None:
    empty_client, empty_sdk, _ = _make_client(["   ", VALID_JSON], fallback_model="fallback-m")
    with pytest.raises(ProviderBadResponse):
        empty_client.complete(MESSAGES)
    assert len(empty_sdk.models.calls) == 1

    bad_json_client, bad_json_sdk, _ = _make_client(
        ["{not valid json", VALID_JSON],
        fallback_model="fallback-m",
    )
    with pytest.raises(ProviderBadResponse):
        bad_json_client.complete(MESSAGES)
    assert len(bad_json_sdk.models.calls) == 1


def test_fallback_model_used_after_primary_exhausts_retries(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="app.llm.client")
    client, fake_sdk, created = _make_client(
        [_server_error(503), _server_error(503), _server_error(503), VALID_JSON],
        model="gemini-3.1-flash-lite",
        fallback_model="gemini-2.5-flash-lite",
    )

    result = client.complete(MESSAGES)

    assert result.kind == "clarification"
    assert [call["model"] for call in fake_sdk.models.calls] == [
        "gemini-3.1-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash-lite",
    ]
    assert len(created) == 1
    assert any(
        "gemini-2.5-flash-lite" in record.getMessage() and "fallback=true" in record.getMessage()
        for record in caplog.records
    )


def test_fallback_model_not_used_when_unset() -> None:
    client, fake_sdk, _ = _make_client(
        [_server_error(503), _server_error(503), _server_error(503), VALID_JSON],
        model="gemini-3.1-flash-lite",
        fallback_model=None,
    )

    with pytest.raises(ProviderUnavailable):
        client.complete(MESSAGES)

    assert [call["model"] for call in fake_sdk.models.calls] == [
        "gemini-3.1-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.1-flash-lite",
    ]


def test_budget_exhausted_prevents_retry_and_fallback() -> None:
    now = [0.0]

    def fake_monotonic() -> float:
        return now[0]

    def slow_failure(**_: Any) -> Exception:
        now[0] += 25.0
        return _server_error(503, "Slow upstream timeout")

    sleeps: list[float] = []
    client, fake_sdk, _ = _make_client(
        [slow_failure, VALID_JSON],
        fallback_model="gemini-2.5-flash",
        timeout_seconds=30.0,
        total_budget_seconds=25.0,
        backoff_seconds=(0.5, 1.5),
        sleep=sleeps.append,
        monotonic=fake_monotonic,
    )

    with pytest.raises(ProviderUnavailable):
        client.complete(MESSAGES)

    assert len(fake_sdk.models.calls) == 1
    assert fake_sdk.models.calls[0]["config"].http_options.timeout == 25000
    assert sleeps == []


def test_per_attempt_timeout_shrinks_to_remaining_budget() -> None:
    now = [100.0]
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    def first_call(**_: Any) -> Exception:
        now[0] += 5.0
        return _server_error(503)

    def second_call(**_: Any) -> Exception:
        now[0] += 6.0
        return _server_error(503)

    def third_call(**_: Any) -> str:
        return VALID_JSON

    client, fake_sdk, _ = _make_client(
        [first_call, second_call, third_call],
        timeout_seconds=30.0,
        total_budget_seconds=25.0,
        backoff_seconds=(0.5, 1.5),
        jitter_seconds=0.0,
        sleep=fake_sleep,
        monotonic=fake_monotonic,
    )

    result = client.complete(MESSAGES)

    assert result.kind == "clarification"
    assert sleeps == [0.5, 1.5]
    timeouts_ms = [call["config"].http_options.timeout for call in fake_sdk.models.calls]
    assert timeouts_ms == [25000, 19500, 12000]


def test_failure_logs_status_code_truncated_message_and_redacts_api_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="app.llm.client")
    api_key = "AIzaSySecretKey1234567890"
    long_detail = f"Backend unavailable for key={api_key} " + ("x" * 400)
    client, _, _ = _make_client(
        [_server_error(503, long_detail)],
        api_key=api_key,
        max_retries=0,
    )

    with pytest.raises(ProviderUnavailable):
        client.complete(MESSAGES)

    failure_logs = [
        record.getMessage()
        for record in caplog.records
        if "Gemini request failed" in record.getMessage()
    ]
    assert len(failure_logs) == 1
    entry = failure_logs[0]
    assert "ServerError" in entry
    assert "503" in entry
    assert "attempt=1" in entry
    assert "model=gemini-3.1-flash-lite" in entry
    assert "Backend unavailable" in entry
    assert api_key not in entry
    assert "[REDACTED]" in entry
    assert entry.endswith("...")
    message_part = entry.split("message=", 1)[1]
    assert len(message_part) <= 200


def test_monkeypatched_generate_works_with_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str | None] = []

    def fake_generate(
        self: GeminiChatClient,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
    ) -> str:
        calls.append(model)
        if len(calls) == 1:
            raise _server_error(503)
        return VALID_JSON

    monkeypatch.setattr(GeminiChatClient, "_generate", fake_generate)
    client = GeminiChatClient(
        api_key="test-key",
        model="gemini-3.1-flash-lite",
        timeout_seconds=10.0,
        backoff_seconds=(0.0, 0.0),
    )

    result = client.complete(MESSAGES)

    assert result.kind == "clarification"
    assert calls == ["gemini-3.1-flash-lite", "gemini-3.1-flash-lite"]


def test_config_loads_optional_fallback_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.config.load_dotenv", lambda _path: None)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_FALLBACK_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_TOTAL_BUDGET_SECONDS", raising=False)

    settings_default = load_settings()
    assert settings_default.gemini_fallback_model == DEFAULT_GEMINI_FALLBACK_MODEL
    assert settings_default.gemini_fallback_model == "gemini-2.5-flash"

    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "  gemini-2.5-flash-lite  ")
    settings_with_fallback = load_settings()
    assert settings_with_fallback.gemini_fallback_model == "gemini-2.5-flash-lite"

    provider = build_provider(settings_with_fallback)
    assert provider is not None
    assert provider._client._fallback_model == "gemini-2.5-flash-lite"  # type: ignore[attr-defined]


@pytest.mark.parametrize("raw_value", ["", "   "])
def test_config_blank_fallback_uses_default(
    monkeypatch: pytest.MonkeyPatch,
    raw_value: str,
) -> None:
    monkeypatch.setattr("app.config.load_dotenv", lambda _path: None)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", raw_value)

    settings = load_settings()
    assert settings.gemini_fallback_model == "gemini-2.5-flash"


@pytest.mark.parametrize("raw_value", ["none", "NONE", "off", "Off", "disabled", "  DiSaBlEd  "])
def test_config_fallback_disable_tokens_turn_off_fallback(
    monkeypatch: pytest.MonkeyPatch,
    raw_value: str,
) -> None:
    monkeypatch.setattr("app.config.load_dotenv", lambda _path: None)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", raw_value)

    settings = load_settings()
    assert settings.gemini_fallback_model is None
    provider = build_provider(settings)
    assert provider is not None
    assert provider._client._fallback_model is None  # type: ignore[attr-defined]


def test_fallback_equal_to_primary_is_ignored_in_config_and_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.config.load_dotenv", lambda _path: None)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    monkeypatch.delenv("GEMINI_FALLBACK_MODEL", raising=False)
    assert load_settings().gemini_fallback_model is None

    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite")
    assert load_settings().gemini_fallback_model is None

    direct_client = GeminiChatClient(
        api_key="test-key",
        model="gemini-3.1-flash-lite",
        timeout_seconds=30.0,
        fallback_model="gemini-3.1-flash-lite",
    )
    assert direct_client._fallback_model is None


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        (None, DEFAULT_TOTAL_BUDGET_SECONDS),
        ("", DEFAULT_TOTAL_BUDGET_SECONDS),
        ("   ", DEFAULT_TOTAL_BUDGET_SECONDS),
        ("not-a-number", DEFAULT_TOTAL_BUDGET_SECONDS),
        ("0", DEFAULT_TOTAL_BUDGET_SECONDS),
        ("-5", DEFAULT_TOTAL_BUDGET_SECONDS),
        ("nan", DEFAULT_TOTAL_BUDGET_SECONDS),
        ("inf", DEFAULT_TOTAL_BUDGET_SECONDS),
        ("20", 20.0),
        (" 32.5 ", 32.5),
    ],
)
def test_config_total_budget_env_parsing_and_wiring(
    monkeypatch: pytest.MonkeyPatch,
    raw_value: str | None,
    expected: float,
) -> None:
    monkeypatch.setattr("app.config.load_dotenv", lambda _path: None)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_VOICE_API_KEY", raising=False)
    if raw_value is None:
        monkeypatch.delenv("GEMINI_TOTAL_BUDGET_SECONDS", raising=False)
    else:
        monkeypatch.setenv("GEMINI_TOTAL_BUDGET_SECONDS", raw_value)

    settings = load_settings()
    assert settings.gemini_total_budget_seconds == expected

    provider = build_provider(settings)
    assert provider is not None
    assert provider._client._total_budget_seconds == expected  # type: ignore[attr-defined]

    transcriber = build_transcriber(settings)
    assert transcriber is not None
    assert transcriber._client._total_budget_seconds == expected  # type: ignore[attr-defined]


def test_settings_forbids_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        Settings(unknown_field="nope")  # type: ignore[call-arg]


def test_each_attempt_and_fallback_get_at_least_10s_even_when_timeout_is_3s() -> None:
    sleeps: list[float] = []
    fallback_answer = '{"kind":"query","query":"How much did I sell today?"}'
    client, fake_sdk, created = _make_client(
        [_server_error(503), _server_error(503), _server_error(503), fallback_answer],
        model="gemini-3.1-flash-lite",
        fallback_model="gemini-2.5-flash",
        timeout_seconds=3.0,
        total_budget_seconds=DEFAULT_TOTAL_BUDGET_SECONDS,
        backoff_seconds=(0.5, 1.5),
        jitter_seconds=0.0,
        sleep=sleeps.append,
        monotonic=lambda: 100.0,
    )

    result = client.complete(MESSAGES)

    assert result.kind == "query"
    assert result.query == "How much did I sell today?"
    assert created == [MIN_ATTEMPT_TIMEOUT_SECONDS]
    assert [call["model"] for call in fake_sdk.models.calls] == [
        "gemini-3.1-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash",
    ]
    for call in fake_sdk.models.calls:
        http_opts = call["config"].http_options
        assert http_opts.timeout >= int(MIN_ATTEMPT_TIMEOUT_SECONDS * 1000)
        assert http_opts.timeout == 10000
        assert int(http_opts.headers["X-Server-Timeout"]) >= MIN_SERVER_DEADLINE_SECONDS


def test_primary_503_overloaded_retries_then_falls_back_to_default_gemini_25_flash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.config.load_dotenv", lambda _path: None)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_FALLBACK_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_TOTAL_BUDGET_SECONDS", raising=False)
    settings = load_settings()

    sleeps: list[float] = []
    fallback_json = '{"kind":"query","query":"What are my sales today?"}'
    client, fake_sdk, _ = _make_client(
        [
            _server_error(503, "The model is overloaded."),
            _server_error(503, "The model is overloaded."),
            _server_error(503, "The model is overloaded."),
            fallback_json,
        ],
        model=settings.gemini_model,
        fallback_model=settings.gemini_fallback_model,
        timeout_seconds=settings.gemini_timeout_seconds,
        total_budget_seconds=settings.gemini_total_budget_seconds,
        backoff_seconds=(0.5, 1.5),
        jitter_seconds=0.0,
        sleep=sleeps.append,
        monotonic=lambda: 0.0,
    )

    result = client.complete(MESSAGES)

    assert result.kind == "query"
    assert result.query == "What are my sales today?"
    assert sleeps == [0.5, 1.5]
    assert [call["model"] for call in fake_sdk.models.calls] == [
        "gemini-3.1-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash",
    ]


def test_remaining_budget_under_10s_for_primary_retry_goes_straight_to_fallback() -> None:
    now = [100.0]
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return now[0]

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    def slow_primary(**_: Any) -> Exception:
        # Leaves 10.5s total: after 1.5s backoff only 9.0s (< 10s) would remain for primary retry,
        # while 10.5s (>= 10s) still remains for an immediate fallback attempt.
        now[0] += 14.5
        return _server_error(503, "The model is overloaded.")

    fallback_json = '{"kind":"query","query":"Total expenses today?"}'
    client, fake_sdk, _ = _make_client(
        [slow_primary, fallback_json],
        model="gemini-3.1-flash-lite",
        fallback_model="gemini-2.5-flash",
        timeout_seconds=30.0,
        total_budget_seconds=25.0,
        backoff_seconds=(1.5, 1.5),
        jitter_seconds=0.0,
        sleep=fake_sleep,
        monotonic=fake_monotonic,
    )

    result = client.complete(MESSAGES)

    assert result.kind == "query"
    assert result.query == "Total expenses today?"
    assert sleeps == []
    assert [call["model"] for call in fake_sdk.models.calls] == [
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash",
    ]
    assert fake_sdk.models.calls[1]["config"].http_options.timeout == 10500
    assert fake_sdk.models.calls[1]["config"].http_options.timeout >= 10000


def test_remaining_budget_under_10s_skips_both_primary_retry_and_fallback() -> None:
    now = [100.0]
    sleeps: list[float] = []

    def fake_monotonic() -> float:
        return now[0]

    def very_slow_primary(**_: Any) -> Exception:
        now[0] += 16.0
        return _server_error(503, "Slow overloaded primary")

    client, fake_sdk, _ = _make_client(
        [very_slow_primary, VALID_JSON],
        model="gemini-3.1-flash-lite",
        fallback_model="gemini-2.5-flash",
        timeout_seconds=30.0,
        total_budget_seconds=25.0,
        backoff_seconds=(0.5, 1.5),
        jitter_seconds=0.0,
        sleep=sleeps.append,
        monotonic=fake_monotonic,
    )

    with pytest.raises(ProviderUnavailable):
        client.complete(MESSAGES)

    assert sleeps == []
    assert [call["model"] for call in fake_sdk.models.calls] == ["gemini-3.1-flash-lite"]


@pytest.mark.parametrize(
    ("timeout_seconds", "total_budget_seconds", "expected_timeout_ms", "expected_server_deadline"),
    [
        (3.0, 25.0, 10000, MIN_SERVER_DEADLINE_SECONDS),
        (3.0, 8.0, 10000, MIN_SERVER_DEADLINE_SECONDS),
        (10.0, 25.0, 10000, MIN_SERVER_DEADLINE_SECONDS),
        (15.0, 25.0, 15000, 15),
        (30.0, 25.0, 25000, 25),
    ],
)
def test_server_deadline_header_is_at_least_10s_while_client_timeout_has_10s_floor(
    monkeypatch: pytest.MonkeyPatch,
    timeout_seconds: float,
    total_budget_seconds: float,
    expected_timeout_ms: int,
    expected_server_deadline: int,
) -> None:
    created_clients: list[Any] = []

    class _CapturingGenAIClient:
        def __init__(self, *, api_key: str, http_options: Any) -> None:
            self.api_key = api_key
            self.http_options = http_options
            self.models = _FakeModels([VALID_JSON])
            self.closed = False
            created_clients.append(self)

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(genai, "Client", _CapturingGenAIClient)

    client = GeminiChatClient(
        api_key="test-key",
        model="gemini-3.1-flash-lite",
        timeout_seconds=timeout_seconds,
        total_budget_seconds=total_budget_seconds,
        monotonic=lambda: 100.0,
    )

    result = client.complete(MESSAGES)

    assert result.kind == "clarification"
    assert len(created_clients) == 1
    captured_client = created_clients[0]
    assert captured_client.closed is True

    client_http_options = captured_client.http_options
    assert client_http_options.timeout == expected_timeout_ms
    assert int(client_http_options.headers["X-Server-Timeout"]) == expected_server_deadline
    assert int(client_http_options.headers["X-Server-Timeout"]) >= MIN_SERVER_DEADLINE_SECONDS

    assert len(captured_client.models.calls) == 1
    request_http_options = captured_client.models.calls[0]["config"].http_options
    assert request_http_options.timeout == expected_timeout_ms
    assert int(request_http_options.headers["X-Server-Timeout"]) == expected_server_deadline
    assert int(request_http_options.headers["X-Server-Timeout"]) >= MIN_SERVER_DEADLINE_SECONDS


def test_populate_server_timeout_header_does_not_overwrite_explicit_header() -> None:
    headers = {"X-Server-Timeout": str(MIN_SERVER_DEADLINE_SECONDS)}

    populate_server_timeout_header(headers, 3)

    assert headers["X-Server-Timeout"] == "10"
