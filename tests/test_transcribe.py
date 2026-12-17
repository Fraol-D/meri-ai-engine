"""HTTP and client tests for POST /transcribe (no real network calls)."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.api.routes import MAX_AUDIO_BYTES
from app.config import load_settings
from app.llm.client import MIN_SERVER_DEADLINE_SECONDS
from app.main import create_app


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent tests from reading local .env files or real environment variables."""
    monkeypatch.setattr("app.config.load_dotenv", lambda _path: None)
    for var in (
        "GEMINI_API_KEY",
        "GEMINI_VOICE_API_KEY",
        "GEMINI_MODEL",
        "GEMINI_VOICE_MODEL",
        "GEMINI_FALLBACK_MODEL",
        "GEMINI_TIMEOUT_SECONDS",
        "GEMINI_TOTAL_BUDGET_SECONDS",
        "CORS_ORIGINS",
    ):
        monkeypatch.delenv(var, raising=False)


def _server_error(code: int = 503, message: str = "Service temporarily unavailable.") -> Exception:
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


class _CapturingGenAIClient:
    def __init__(self, *, api_key: str, http_options: Any, outcomes: list[Any]) -> None:
        self.api_key = api_key
        self.http_options = http_options
        self.models = _FakeModels(outcomes)
        self.closed = False

    def close(self) -> None:
        self.closed = True


def _install_fake_genai(
    monkeypatch: pytest.MonkeyPatch,
    outcomes: list[Any],
) -> tuple[list[_CapturingGenAIClient], list[float]]:
    created: list[_CapturingGenAIClient] = []
    sleeps: list[float] = []
    shared_outcomes = list(outcomes)

    def fake_client(*, api_key: str, http_options: Any) -> _CapturingGenAIClient:
        instance = _CapturingGenAIClient(
            api_key=api_key,
            http_options=http_options,
            outcomes=shared_outcomes,
        )
        created.append(instance)
        return instance

    monkeypatch.setattr(genai, "Client", fake_client)
    monkeypatch.setattr("app.llm.client.time.sleep", sleeps.append)
    return created, sleeps


def test_transcribe_success_returns_stripped_text_and_passes_inline_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_VOICE_API_KEY", "voice-test-key")
    created, _ = _install_fake_genai(monkeypatch, ["  I sold five shirts for 900 birr. \n"])

    client = TestClient(create_app(provider=None))
    audio_bytes = b"\x1a\x45\xdf\xa3fake-webm-audio-bytes"
    response = client.post(
        "/transcribe",
        files={"audio": ("clip.webm", audio_bytes, "audio/webm")},
    )

    assert response.status_code == 200
    assert response.json() == {"text": "I sold five shirts for 900 birr."}
    assert len(created) == 1
    sdk = created[0]
    assert sdk.api_key == "voice-test-key"
    assert sdk.closed is True
    assert len(sdk.models.calls) == 1

    call = sdk.models.calls[0]
    assert call["model"] == "gemini-3.1-flash-lite"
    contents = call["contents"]
    assert isinstance(contents, list)
    instruction_parts = [item for item in contents if isinstance(item, str)]
    audio_parts = [item for item in contents if isinstance(item, types.Part)]
    assert len(instruction_parts) == 1
    assert "verbatim" in instruction_parts[0].lower()
    assert "english" in instruction_parts[0].lower()
    assert "empty string" in instruction_parts[0].lower()
    assert len(audio_parts) == 1
    assert audio_parts[0].inline_data is not None
    assert audio_parts[0].inline_data.data == audio_bytes
    assert audio_parts[0].inline_data.mime_type == "audio/webm"

    assert int(sdk.http_options.headers["X-Server-Timeout"]) >= MIN_SERVER_DEADLINE_SECONDS
    assert (
        int(call["config"].http_options.headers["X-Server-Timeout"]) >= MIN_SERVER_DEADLINE_SECONDS
    )


def test_transcribe_empty_speech_returns_empty_string(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_VOICE_API_KEY", "voice-test-key")
    _install_fake_genai(monkeypatch, [None])

    client = TestClient(create_app(provider=None))
    response = client.post(
        "/transcribe",
        files={"audio": ("silence.wav", b"RIFF0000WAVE", "audio/wav")},
    )

    assert response.status_code == 200
    assert response.json() == {"text": ""}


def test_key_fallback_order_voice_preferred_then_main_then_blank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Both set -> GEMINI_VOICE_API_KEY preferred.
    monkeypatch.setenv("GEMINI_API_KEY", "main-api-key")
    monkeypatch.setenv("GEMINI_VOICE_API_KEY", "voice-api-key")
    settings_both = load_settings()
    assert settings_both.gemini_voice_api_key == "voice-api-key"
    created_both, _ = _install_fake_genai(monkeypatch, ["hello"])
    resp_both = TestClient(create_app(provider=None)).post(
        "/transcribe",
        files={"audio": ("clip.webm", b"abc", "audio/webm")},
    )
    assert resp_both.status_code == 200
    assert created_both[0].api_key == "voice-api-key"

    # 2. Voice key unset -> falls back to GEMINI_API_KEY.
    monkeypatch.delenv("GEMINI_VOICE_API_KEY", raising=False)
    settings_fallback = load_settings()
    assert settings_fallback.gemini_voice_api_key == "main-api-key"
    created_fallback, _ = _install_fake_genai(monkeypatch, ["hello"])
    resp_fallback = TestClient(create_app(provider=None)).post(
        "/transcribe",
        files={"audio": ("clip.webm", b"abc", "audio/webm")},
    )
    assert resp_fallback.status_code == 200
    assert created_fallback[0].api_key == "main-api-key"

    # 3. Blank voice key -> falls back to GEMINI_API_KEY.
    monkeypatch.setenv("GEMINI_VOICE_API_KEY", "   ")
    settings_blank = load_settings()
    assert settings_blank.gemini_voice_api_key == "main-api-key"
    created_blank, _ = _install_fake_genai(monkeypatch, ["hello"])
    resp_blank = TestClient(create_app(provider=None)).post(
        "/transcribe",
        files={"audio": ("clip.webm", b"abc", "audio/webm")},
    )
    assert resp_blank.status_code == 200
    assert created_blank[0].api_key == "main-api-key"


def test_missing_key_returns_503() -> None:
    client = TestClient(create_app(provider=None))
    response = client.post(
        "/transcribe",
        files={"audio": ("clip.webm", b"audio-bytes", "audio/webm")},
    )
    assert response.status_code == 503
    assert response.json() == {"error": "transcription_unavailable"}


def test_provider_transient_error_retried_then_returns_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_VOICE_API_KEY", "voice-test-key")
    created, sleeps = _install_fake_genai(
        monkeypatch,
        [_server_error(503), _server_error(500), _server_error(504), _server_error(503)],
    )

    client = TestClient(create_app(provider=None))
    response = client.post(
        "/transcribe",
        files={"audio": ("clip.webm", b"audio-bytes", "audio/webm")},
    )

    assert response.status_code == 503
    assert response.json() == {"error": "transcription_unavailable"}
    assert len(created) == 1
    assert [call["model"] for call in created[0].models.calls] == [
        "gemini-3.1-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash",
    ]
    assert len(sleeps) == 2
    assert created[0].closed is True


def test_provider_non_transient_error_does_not_retry_and_returns_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_VOICE_API_KEY", "voice-test-key")
    created, sleeps = _install_fake_genai(
        monkeypatch,
        [_client_error(401, "Invalid API key"), "should not be reached"],
    )

    client = TestClient(create_app(provider=None))
    response = client.post(
        "/transcribe",
        files={"audio": ("clip.webm", b"audio-bytes", "audio/webm")},
    )

    assert response.status_code == 503
    assert response.json() == {"error": "transcription_unavailable"}
    assert len(created[0].models.calls) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    "first_error",
    [
        _server_error(503),
        _client_error(429, "Quota exceeded", status="RESOURCE_EXHAUSTED"),
        httpx.ReadTimeout("read timed out"),
    ],
)
def test_transient_error_then_success(
    monkeypatch: pytest.MonkeyPatch,
    first_error: Exception,
) -> None:
    monkeypatch.setenv("GEMINI_VOICE_API_KEY", "voice-test-key")
    created, sleeps = _install_fake_genai(monkeypatch, [first_error, "Paid rent 2000 birr"])

    client = TestClient(create_app(provider=None))
    response = client.post(
        "/transcribe",
        files={"audio": ("clip.ogg", b"OggS-audio", "audio/ogg")},
    )

    assert response.status_code == 200
    assert response.json() == {"text": "Paid rent 2000 birr"}
    assert len(created) == 1
    assert len(created[0].models.calls) == 2
    assert len(sleeps) == 1
    assert created[0].closed is True


def test_oversize_audio_returns_413(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_VOICE_API_KEY", "voice-test-key")
    created, _ = _install_fake_genai(monkeypatch, ["should not run"])

    client = TestClient(create_app(provider=None))
    oversized = b"x" * (MAX_AUDIO_BYTES + 1)
    response = client.post(
        "/transcribe",
        files={"audio": ("big.webm", oversized, "audio/webm")},
    )

    assert response.status_code == 413
    assert response.json() == {"error": "audio_too_large"}
    assert created == []


def test_exact_max_size_audio_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_VOICE_API_KEY", "voice-test-key")
    created, _ = _install_fake_genai(monkeypatch, ["exact limit ok"])

    client = TestClient(create_app(provider=None))
    exact = b"a" * MAX_AUDIO_BYTES
    response = client.post(
        "/transcribe",
        files={"audio": ("exact.webm", exact, "audio/webm")},
    )

    assert response.status_code == 200
    assert response.json() == {"text": "exact limit ok"}
    assert len(created) == 1


@pytest.mark.parametrize(
    "bad_type",
    [
        "text/plain",
        "application/octet-stream",
        "audio/flac",
        "video/webm",
    ],
)
def test_bad_content_type_returns_400(bad_type: str) -> None:
    client = TestClient(create_app(provider=None))
    response = client.post(
        "/transcribe",
        files={"audio": ("file.bin", b"some-data", bad_type)},
    )
    assert response.status_code == 400
    assert response.json() == {"error": "invalid_audio"}


def test_empty_file_returns_400() -> None:
    client = TestClient(create_app(provider=None))
    response = client.post(
        "/transcribe",
        files={"audio": ("empty.webm", b"", "audio/webm")},
    )
    assert response.status_code == 400
    assert response.json() == {"error": "invalid_audio"}


@pytest.mark.parametrize(
    ("uploaded_type", "expected_mime"),
    [
        ("audio/webm;codecs=opus", "audio/webm"),
        ("audio/ogg; codecs=opus", "audio/ogg"),
        ("audio/mp4; codecs=mp4a.40.2", "audio/mp4"),
        ("audio/mpeg", "audio/mpeg"),
        ("audio/wav", "audio/wav"),
        ("audio/x-wav", "audio/x-wav"),
        ("AUDIO/WEBM;CODECS=OPUS", "audio/webm"),
    ],
)
def test_allowed_and_codec_parameter_content_types_accepted(
    monkeypatch: pytest.MonkeyPatch,
    uploaded_type: str,
    expected_mime: str,
) -> None:
    monkeypatch.setenv("GEMINI_VOICE_API_KEY", "voice-test-key")
    created, _ = _install_fake_genai(monkeypatch, ["bought sugar"])

    client = TestClient(create_app(provider=None))
    payload = b"sample-audio-bytes"
    response = client.post(
        "/transcribe",
        files={"audio": ("clip", payload, uploaded_type)},
    )

    assert response.status_code == 200
    assert response.json() == {"text": "bought sugar"}
    contents = created[0].models.calls[0]["contents"]
    audio_part = next(item for item in contents if isinstance(item, types.Part))
    assert audio_part.inline_data is not None
    assert audio_part.inline_data.data == payload
    assert audio_part.inline_data.mime_type == expected_mime


def test_voice_model_override_and_default_from_gemini_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_VOICE_API_KEY", "voice-test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-custom-main")

    # Unset GEMINI_VOICE_MODEL -> inherits GEMINI_MODEL.
    created_default, _ = _install_fake_genai(monkeypatch, ["inherited model"])
    resp_default = TestClient(create_app(provider=None)).post(
        "/transcribe",
        files={"audio": ("clip.webm", b"abc", "audio/webm")},
    )
    assert resp_default.status_code == 200
    assert created_default[0].models.calls[0]["model"] == "gemini-custom-main"

    # Explicit GEMINI_VOICE_MODEL -> overrides GEMINI_MODEL.
    monkeypatch.setenv("GEMINI_VOICE_MODEL", "gemini-2.5-flash-voice")
    created_override, _ = _install_fake_genai(monkeypatch, ["override model"])
    resp_override = TestClient(create_app(provider=None)).post(
        "/transcribe",
        files={"audio": ("clip.webm", b"abc", "audio/webm")},
    )
    assert resp_override.status_code == 200
    assert created_override[0].models.calls[0]["model"] == "gemini-2.5-flash-voice"


@pytest.mark.parametrize(
    "bad_duration",
    [
        "-0",
        "-1",
        "-500",
        "60001",
        "999999",
        "not-a-number",
        "nan",
        "NaN",
        "inf",
        "-inf",
        "Infinity",
        "-Infinity",
        "1e999",
    ],
)
def test_invalid_duration_ms_returns_400(bad_duration: str) -> None:
    client = TestClient(create_app(provider=None))
    response = client.post(
        "/transcribe",
        files={"audio": ("clip.webm", b"audio-bytes", "audio/webm")},
        data={"duration_ms": bad_duration},
    )
    assert response.status_code == 400
    assert response.json() == {"error": "invalid_audio"}


@pytest.mark.parametrize("valid_duration", ["0", "0.0", "  0  ", "1", "4500", "60000", "", "   "])
def test_valid_duration_ms_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
    valid_duration: str,
) -> None:
    monkeypatch.setenv("GEMINI_VOICE_API_KEY", "voice-test-key")
    _install_fake_genai(monkeypatch, ["ok"])

    client = TestClient(create_app(provider=None))
    response = client.post(
        "/transcribe",
        files={"audio": ("clip.webm", b"audio-bytes", "audio/webm")},
        data={"duration_ms": valid_duration},
    )
    assert response.status_code == 200
    assert response.json() == {"text": "ok"}


def test_transcribe_cors_preflight_and_multipart_post(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_VOICE_API_KEY", "voice-test-key")
    _install_fake_genai(monkeypatch, ["sold three coffees"])

    client = TestClient(create_app(provider=None))
    origin = "https://voice-first-business-assistant.vercel.app"

    preflight = client.options(
        "/transcribe",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type, accept",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == origin
    assert "POST" in preflight.headers.get("access-control-allow-methods", "").upper()

    post_resp = client.post(
        "/transcribe",
        headers={"Origin": origin},
        files={"audio": ("clip.webm", b"audio-bytes", "audio/webm;codecs=opus")},
    )
    assert post_resp.status_code == 200
    assert post_resp.headers["access-control-allow-origin"] == origin
    assert post_resp.json() == {"text": "sold three coffees"}


def test_failure_never_logs_api_key_or_audio_bytes(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    secret_key = "AIzaSyVoiceSecretKey987654321"
    audio_sentinel = b"UNIQUE-RAW-AUDIO-SENTINEL-BYTES"
    monkeypatch.setenv("GEMINI_VOICE_API_KEY", secret_key)
    _install_fake_genai(
        monkeypatch,
        [_client_error(403, f"Denied for key={secret_key}")],
    )

    client = TestClient(create_app(provider=None))
    response = client.post(
        "/transcribe",
        files={"audio": ("clip.webm", audio_sentinel, "audio/webm")},
    )

    assert response.status_code == 503
    assert response.json() == {"error": "transcription_unavailable"}
    assert secret_key not in response.text
    assert audio_sentinel.decode() not in response.text

    all_logs = "\n".join(record.getMessage() for record in caplog.records)
    assert secret_key not in all_logs
    assert audio_sentinel.decode() not in all_logs
