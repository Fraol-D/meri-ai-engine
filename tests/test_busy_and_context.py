"""Tests for Task A (ProviderBusy rate-limit handling) and Task B (known_items_total)."""

from __future__ import annotations

from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from google import genai
from google.genai import errors as genai_errors

from app.interpreter.raw import Draft
from app.interpreter.service import interpret_text
from app.llm.client import GeminiChatClient
from app.llm.errors import (
    BUSY_MESSAGE,
    ProviderBadResponse,
    ProviderBusy,
    ProviderUnavailable,
    clamp_retry_after,
)
from app.llm.provider import GeminiProvider
from app.llm.transcriber import GeminiTranscriber
from app.main import create_app
from app.schemas.requests import InterpretContext

MESSAGES = [
    {"role": "system", "content": "Extract structured bookkeeping JSON."},
    {"role": "user", "content": "Client took coffees home."},
]
VALID_QUERY_JSON = '{"kind":"query","query":"What did I sell today?"}'


def _rate_limit_error(
    *,
    code: int = 429,
    message: str = "Quota exceeded for quota metric.",
    status: str = "RESOURCE_EXHAUSTED",
    details: list[dict[str, Any]] | None = None,
    retry_after_header: str | None = None,
) -> Exception:
    error_body: dict[str, Any] = {"code": code, "message": message, "status": status}
    if details is not None:
        error_body["details"] = details
    response = None
    if retry_after_header is not None:
        response = httpx.Response(
            status_code=code,
            headers={"Retry-After": retry_after_header},
        )
    return genai_errors.ClientError(code, {"error": error_body}, response=response)


def _server_error(code: int = 500, message: str = "Internal error.") -> Exception:
    return genai_errors.ServerError(
        code,
        {"error": {"code": code, "message": message, "status": "INTERNAL"}},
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


def _make_gemini_client(
    outcomes: list[Any],
    *,
    model: str = "gemini-3.1-flash-lite",
    fallback_model: str | None = "gemini-2.5-flash",
    max_retries: int = 1,
) -> tuple[GeminiChatClient, _FakeSDKClient]:
    fake_sdk = _FakeSDKClient(outcomes)
    client = GeminiChatClient(
        api_key="test-key",
        model=model,
        timeout_seconds=30.0,
        fallback_model=fallback_model,
        max_retries=max_retries,
        backoff_seconds=(0.0, 0.0),
        jitter_seconds=0.0,
        sleep=lambda _s: None,
        client_factory=lambda _t: fake_sdk,
    )
    return client, fake_sdk


# ---------------------------------------------------------------------------
# Task A: ProviderBusy classification, retry delay clamping, /interpret, /transcribe
# ---------------------------------------------------------------------------


def test_provider_busy_is_provider_unavailable_subclass_and_clamps() -> None:
    assert issubclass(ProviderBusy, ProviderUnavailable)
    assert isinstance(ProviderBusy(), ProviderUnavailable)
    assert ProviderBusy().retry_after_seconds == 60
    assert ProviderBusy(None).retry_after_seconds == 60
    assert ProviderBusy(0).retry_after_seconds == 5
    assert ProviderBusy(2).retry_after_seconds == 5
    assert ProviderBusy(4.1).retry_after_seconds == 5
    assert ProviderBusy(37.2).retry_after_seconds == 38
    assert ProviderBusy(300).retry_after_seconds == 300
    assert ProviderBusy(900).retry_after_seconds == 300
    assert clamp_retry_after(float("nan")) == 60
    assert clamp_retry_after(float("inf")) == 60
    assert clamp_retry_after(True) == 60


def test_client_all_models_429_raises_provider_busy() -> None:
    client, fake_sdk = _make_gemini_client(
        [_rate_limit_error(), _rate_limit_error(), _rate_limit_error()],
        max_retries=1,
    )
    with pytest.raises(ProviderBusy) as exc_info:
        client.complete(MESSAGES)

    assert exc_info.value.retry_after_seconds == 60
    assert [call["model"] for call in fake_sdk.models.calls] == [
        "gemini-3.1-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash",
    ]


def test_client_primary_429_fallback_success_returns_normal_result() -> None:
    client, fake_sdk = _make_gemini_client(
        [_rate_limit_error(), _rate_limit_error(), VALID_QUERY_JSON],
        max_retries=1,
    )
    result = client.complete(MESSAGES)

    assert result.kind == "query"
    assert result.query == "What did I sell today?"
    assert [call["model"] for call in fake_sdk.models.calls] == [
        "gemini-3.1-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash",
    ]


@pytest.mark.parametrize(
    "fallback_error",
    [
        httpx.ReadTimeout("fallback timed out"),
        _server_error(500, "Backend failure"),
        _server_error(503, "Model overloaded"),
    ],
)
def test_client_primary_429_fallback_non_rate_limit_raises_plain_unavailable(
    fallback_error: Exception,
) -> None:
    client, _ = _make_gemini_client(
        [_rate_limit_error(), _rate_limit_error(), fallback_error],
        max_retries=1,
    )
    with pytest.raises(ProviderUnavailable) as exc_info:
        client.complete(MESSAGES)

    assert type(exc_info.value) is ProviderUnavailable
    assert not isinstance(exc_info.value, ProviderBusy)


def test_client_primary_500_then_429_fallback_429_raises_plain_unavailable() -> None:
    client, _ = _make_gemini_client(
        [_server_error(500), _rate_limit_error(), _rate_limit_error()],
        max_retries=1,
    )
    with pytest.raises(ProviderUnavailable) as exc_info:
        client.complete(MESSAGES)

    assert type(exc_info.value) is ProviderUnavailable


def test_client_primary_429_fallback_bad_response_keeps_bad_response() -> None:
    client, _ = _make_gemini_client(
        [_rate_limit_error(), _rate_limit_error(), "not valid json"],
        max_retries=1,
    )
    with pytest.raises(ProviderBadResponse):
        client.complete(MESSAGES)


@pytest.mark.parametrize(
    ("error", "expected_retry_after"),
    [
        (
            _rate_limit_error(retry_after_header="2"),
            5,
        ),
        (
            _rate_limit_error(retry_after_header="45"),
            45,
        ),
        (
            _rate_limit_error(retry_after_header="900"),
            300,
        ),
        (
            _rate_limit_error(
                details=[
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "3s",
                    }
                ]
            ),
            5,
        ),
        (
            _rate_limit_error(
                details=[
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "42.2s",
                    }
                ]
            ),
            43,
        ),
        (
            _rate_limit_error(
                details=[
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "600s",
                    }
                ]
            ),
            300,
        ),
        (
            _rate_limit_error(message="Quota exceeded. Please retry in 25s."),
            25,
        ),
        (
            _rate_limit_error(message="Quota exceeded. Please retry in 10 minutes."),
            300,
        ),
        (
            _rate_limit_error(),
            60,
        ),
    ],
)
def test_client_extracts_and_clamps_retry_delay(
    error: Exception,
    expected_retry_after: int,
) -> None:
    client, _ = _make_gemini_client([error, error], max_retries=0)
    with pytest.raises(ProviderBusy) as exc_info:
        client.complete(MESSAGES)

    assert exc_info.value.retry_after_seconds == expected_retry_after


def test_interpret_both_models_429_returns_busy_clarification_and_header() -> None:
    gemini_client, _ = _make_gemini_client(
        [
            _rate_limit_error(retry_after_header="90"),
            _rate_limit_error(retry_after_header="90"),
        ],
        max_retries=0,
    )
    provider = GeminiProvider(api_key="test-key", client=gemini_client)
    http = TestClient(create_app(provider=provider, transcriber=None))

    response = http.post("/interpret", json={"text": "Client took coffees home."})

    assert response.status_code == 200
    assert response.headers["retry-after"] == "90"
    assert response.json() == {
        "type": "clarification",
        "question": BUSY_MESSAGE,
        "missing_fields": [],
        "reply_kind": "busy",
        "retry_after_seconds": 90,
    }


def test_interpret_primary_429_fallback_success_returns_normal_result() -> None:
    fallback_sale_json = (
        '{"kind":"create_event","event_type":"sale","item":"shirts",'
        '"quantity":5,"unit_price":900,"amount_scope":"unit","currency":"ETB"}'
    )
    gemini_client, fake_sdk = _make_gemini_client(
        [_rate_limit_error(), fallback_sale_json],
        max_retries=0,
    )
    provider = GeminiProvider(api_key="test-key", client=gemini_client)
    http = TestClient(create_app(provider=provider, transcriber=None))

    response = http.post(
        "/interpret",
        json={"text": "Dispatched 5 shirts for 900 birr each."},
    )

    assert response.status_code == 200
    assert "retry-after" not in response.headers
    assert response.json() == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "shirts", "quantity": 5, "amount": 4500, "currency": "ETB"},
    }
    assert [call["model"] for call in fake_sdk.models.calls] == [
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash",
    ]


@pytest.mark.parametrize(
    "fallback_error",
    [httpx.ReadTimeout("timeout"), _server_error(500)],
)
def test_interpret_primary_429_fallback_non_rate_limit_keeps_old_behavior(
    fallback_error: Exception,
) -> None:
    gemini_client, _ = _make_gemini_client(
        [_rate_limit_error(), fallback_error],
        max_retries=0,
    )
    provider = GeminiProvider(api_key="test-key", client=gemini_client)
    http = TestClient(create_app(provider=provider, transcriber=None))

    response = http.post("/interpret", json={"text": "Client took coffees home."})

    assert response.status_code == 200
    assert "retry-after" not in response.headers
    body = response.json()
    assert body["type"] == "clarification"
    assert body["missing_fields"] == ["intent"]
    assert body.get("reply_kind") != "busy"
    assert "retry_after_seconds" not in body


def test_interpret_rules_still_succeed_when_provider_is_busy() -> None:
    class AlwaysBusyProvider:
        def interpret(self, text: str, language: str) -> Draft:
            raise AssertionError("rules should not call the provider")

    http = TestClient(create_app(provider=AlwaysBusyProvider(), transcriber=None))
    response = http.post(
        "/interpret",
        json={"text": "I sold 5 shirts for 900 birr each."},
    )

    assert response.status_code == 200
    assert "retry-after" not in response.headers
    assert response.json() == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "shirts", "quantity": 5, "amount": 4500, "currency": "ETB"},
    }


def test_transcribe_both_models_429_returns_503_provider_busy_and_header() -> None:
    gemini_client, _ = _make_gemini_client(
        [
            _rate_limit_error(
                details=[
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "2s",
                    }
                ]
            ),
            _rate_limit_error(
                details=[
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "2s",
                    }
                ]
            ),
        ],
        max_retries=0,
    )
    transcriber = GeminiTranscriber(api_key="test-key", client=gemini_client)
    http = TestClient(create_app(provider=None, transcriber=transcriber))

    response = http.post(
        "/transcribe",
        files={"audio": ("clip.webm", b"fake-audio-bytes", "audio/webm")},
    )

    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"
    assert response.json() == {
        "error": "provider_busy",
        "message": BUSY_MESSAGE,
        "retry_after_seconds": 5,
    }


def test_transcribe_primary_429_fallback_success_returns_200(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.config.load_dotenv", lambda _path: None)
    monkeypatch.setenv("GEMINI_VOICE_API_KEY", "voice-key")
    monkeypatch.delenv("GEMINI_FALLBACK_MODEL", raising=False)
    monkeypatch.setattr("app.llm.client.time.sleep", lambda _s: None)

    outcomes: list[Any] = [
        _rate_limit_error(),
        _rate_limit_error(),
        _rate_limit_error(),
        "I sold 2 shirts for 500 birr total",
    ]
    fake_sdk = _FakeSDKClient(outcomes)
    monkeypatch.setattr(genai, "Client", lambda **_kwargs: fake_sdk)

    http = TestClient(create_app(provider=None))
    response = http.post(
        "/transcribe",
        files={"audio": ("clip.webm", b"fake-audio-bytes", "audio/webm")},
    )

    assert response.status_code == 200
    assert "retry-after" not in response.headers
    assert response.json() == {"text": "I sold 2 shirts for 500 birr total"}


@pytest.mark.parametrize(
    "fallback_error",
    [httpx.ReadTimeout("timeout"), _server_error(500)],
)
def test_transcribe_primary_429_fallback_non_rate_limit_keeps_old_503(
    fallback_error: Exception,
) -> None:
    gemini_client, _ = _make_gemini_client(
        [_rate_limit_error(), fallback_error],
        max_retries=0,
    )
    transcriber = GeminiTranscriber(api_key="test-key", client=gemini_client)
    http = TestClient(create_app(provider=None, transcriber=transcriber))

    response = http.post(
        "/transcribe",
        files={"audio": ("clip.webm", b"fake-audio-bytes", "audio/webm")},
    )

    assert response.status_code == 503
    assert "retry-after" not in response.headers
    assert response.json() == {"error": "transcription_unavailable"}


# ---------------------------------------------------------------------------
# Task B: optional known_items_total in InterpretContext
# ---------------------------------------------------------------------------


def _post_interpret(
    client: TestClient,
    text: str,
    context: dict[str, object] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {"text": text, "language": "en"}
    if context is not None:
        payload["context"] = context
    response = client.post("/interpret", json=payload)
    assert response.status_code == 200
    return response.json()


def test_known_items_total_1_autofills_single_candidate() -> None:
    http = TestClient(create_app(provider=None, transcriber=None))
    result = _post_interpret(
        http,
        "I sold 5 pair each 6,000 birr",
        context={"known_items": ["Shoes"], "known_items_total": 1},
    )
    assert result == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "Shoes", "quantity": 5, "amount": 30000, "currency": "ETB"},
    }


def test_known_items_total_0_autofills_single_candidate() -> None:
    http = TestClient(create_app(provider=None, transcriber=None))
    result = _post_interpret(
        http,
        "I sold 5 pair each 6,000 birr",
        context={"recent_items": ["Shoes"], "known_items_total": 0},
    )
    assert result == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "Shoes", "quantity": 5, "amount": 30000, "currency": "ETB"},
    }


def test_known_items_total_2_prevents_autofill_for_unmentioned_recent_item() -> None:
    http = TestClient(create_app(provider=None, transcriber=None))
    # Change C: recent_items defaults to recent_items[0] even when known_items_total > 1
    with_recent = _post_interpret(
        http,
        "I sold 5 pair each 6,000 birr",
        context={"recent_items": ["Shoes"], "known_items_total": 2},
    )
    assert with_recent == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "Shoes", "quantity": 5, "amount": 30000, "currency": "ETB"},
    }

    # Without recent_items, known_items_total > 1 still prevents autofill
    without_recent = _post_interpret(
        http,
        "I sold 5 pair each 6,000 birr",
        context={"known_items": ["Shoes"], "known_items_total": 2},
    )
    assert without_recent == {
        "type": "clarification",
        "question": "Which item did you sell?",
        "missing_fields": ["item"],
        "options": ["Shoes"],
    }


def test_known_items_total_2_with_no_candidates_returns_clarification_without_options() -> None:
    http = TestClient(create_app(provider=None, transcriber=None))
    result = _post_interpret(
        http,
        "I sold 5 pair each 6,000 birr",
        context={"known_items": [], "recent_items": [], "known_items_total": 2},
    )
    assert result == {
        "type": "clarification",
        "question": "Which item did you sell?",
        "missing_fields": ["item"],
    }


def test_known_items_total_absent_keeps_todays_autofill_behavior() -> None:
    http = TestClient(create_app(provider=None, transcriber=None))
    result = _post_interpret(
        http,
        "I sold 5 pair each 6,000 birr",
        context={"recent_items": ["Shoes"]},
    )
    assert result == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "Shoes", "quantity": 5, "amount": 30000, "currency": "ETB"},
    }


@pytest.mark.parametrize("total", [None, 0, 1, 2, 50, 500])
def test_explicit_pairs_of_shoes_works_with_any_known_items_total(total: int | None) -> None:
    http = TestClient(create_app(provider=None, transcriber=None))
    ctx: dict[str, object] = {"known_items": ["Shoes"]}
    if total is not None:
        ctx["known_items_total"] = total
    result = _post_interpret(
        http,
        "I sold 5 pairs of shoes for 6,000 birr each",
        context=ctx,
    )
    assert result == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "shoes", "quantity": 5, "amount": 30000, "currency": "ETB"},
    }


def test_known_items_total_gt_1_autofills_when_candidate_fuzzily_matched_in_text() -> None:
    class UnitReturningLLM:
        def interpret(self, text: str, language: str) -> Draft:
            return Draft(
                kind="create_event",
                event_type="sale",
                item="pair",
                quantity=Decimal(5),
                unit_price=Decimal(6000),
                amount_scope="unit",
                currency="ETB",
            )

    matched = interpret_text(
        "Dispatched 5 pair of shos for 6000 birr each.",
        "en",
        UnitReturningLLM(),
        known_items=["Shoes"],
        known_items_total=25,
    ).model_dump(mode="json", exclude_none=True)
    assert matched == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "Shoes", "quantity": 5, "amount": 30000, "currency": "ETB"},
    }

    unmatched_known = interpret_text(
        "Dispatched 5 pair for 6000 birr each.",
        "en",
        UnitReturningLLM(),
        known_items=["Shoes"],
        known_items_total=25,
    ).model_dump(mode="json", exclude_none=True)
    assert unmatched_known == {
        "type": "clarification",
        "question": "Which item did you sell?",
        "missing_fields": ["item"],
        "options": ["Shoes"],
    }

    with_recent = interpret_text(
        "Dispatched 5 pair for 6000 birr each.",
        "en",
        UnitReturningLLM(),
        recent_items=["Shoes"],
        known_items_total=25,
    ).model_dump(mode="json", exclude_none=True)
    assert with_recent == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "Shoes", "quantity": 5, "amount": 30000, "currency": "ETB"},
    }


@pytest.mark.parametrize("bad_total", [-1, -100, "2", "invalid", 1.5, True, False, [], {}])
def test_invalid_known_items_total_is_ignored(bad_total: object) -> None:
    ctx = InterpretContext.model_validate(
        {"recent_items": ["Shoes"], "known_items_total": bad_total}
    )
    assert ctx.known_items_total is None

    http = TestClient(create_app(provider=None, transcriber=None))
    result = _post_interpret(
        http,
        "I sold 5 pair each 6,000 birr",
        context={"recent_items": ["Shoes"], "known_items_total": bad_total},
    )
    assert result == {
        "type": "create_event",
        "event_type": "sale",
        "data": {"item": "Shoes", "quantity": 5, "amount": 30000, "currency": "ETB"},
    }


def test_known_items_total_2_clarifies_purchase_and_inventory_adjustment() -> None:
    http = TestClient(create_app(provider=None, transcriber=None))

    # Without recent_items, known_items_total > 1 clarifies
    buy = _post_interpret(
        http,
        "I bought 4 cartons for 2,000 birr each",
        context={"known_items": ["Cooking Oil"], "known_items_total": 3},
    )
    assert buy == {
        "type": "clarification",
        "question": "Which item did you buy?",
        "missing_fields": ["item"],
        "options": ["Cooking Oil"],
    }

    adj = _post_interpret(
        http,
        "I damaged 2 pairs.",
        context={"known_items": ["Shoes"], "known_items_total": 4},
    )
    assert adj == {
        "type": "clarification",
        "question": "Which item changed?",
        "missing_fields": ["item"],
        "options": ["Shoes"],
    }

    # With recent_items, Change C defaults to recent_items[0]
    buy_recent = _post_interpret(
        http,
        "I bought 4 cartons for 2,000 birr each",
        context={"recent_items": ["Cooking Oil"], "known_items_total": 3},
    )
    assert buy_recent == {
        "type": "create_event",
        "event_type": "purchase",
        "data": {"item": "Cooking Oil", "quantity": 4, "amount": 8000, "currency": "ETB"},
    }

    adj_recent = _post_interpret(
        http,
        "I damaged 2 pairs.",
        context={"recent_items": ["Shoes"], "known_items_total": 4},
    )
    assert adj_recent == {
        "type": "create_event",
        "event_type": "inventory_adjustment",
        "data": {"item": "Shoes", "quantity": -2, "reason": "damaged"},
    }
