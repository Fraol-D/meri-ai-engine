"""Runtime settings. Provider credentials stay in the server environment."""

from __future__ import annotations

import math
import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from app.llm.client import DEFAULT_TOTAL_BUDGET_SECONDS

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"
DEFAULT_GEMINI_FALLBACK_MODEL = "gemini-2.5-flash"
DEFAULT_GEMINI_TIMEOUT_SECONDS = 30.0
_DISABLED_FALLBACK_VALUES = frozenset({"none", "off", "disabled"})


def _parse_positive_float(raw: str | None, default: float) -> float:
    text = (raw or "").strip()
    if not text:
        return default
    try:
        value = float(text)
    except ValueError:
        return default
    if not math.isfinite(value) or value <= 0:
        return default
    return value


def parse_fallback_model(raw: str | None, *, primary_model: str | None = None) -> str | None:
    """Resolve GEMINI_FALLBACK_MODEL with default and explicit disable values."""
    cleaned = (raw or "").strip()
    if not cleaned:
        resolved: str | None = DEFAULT_GEMINI_FALLBACK_MODEL
    elif cleaned.lower() in _DISABLED_FALLBACK_VALUES:
        resolved = None
    else:
        resolved = cleaned
    if primary_model is not None and resolved == primary_model:
        return None
    return resolved


def load_dotenv(path: Path) -> None:
    """Load a local env file without overriding variables that are already set."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_settings() -> Settings:
    load_dotenv(ROOT / ".env")
    key = os.getenv("GEMINI_API_KEY", "").strip()
    timeout = _parse_positive_float(
        os.getenv("GEMINI_TIMEOUT_SECONDS"),
        DEFAULT_GEMINI_TIMEOUT_SECONDS,
    )
    total_budget = _parse_positive_float(
        os.getenv("GEMINI_TOTAL_BUDGET_SECONDS"),
        DEFAULT_TOTAL_BUDGET_SECONDS,
    )
    model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    fallback_model = parse_fallback_model(
        os.getenv("GEMINI_FALLBACK_MODEL"),
        primary_model=model,
    )
    voice_key = os.getenv("GEMINI_VOICE_API_KEY", "").strip() or key
    voice_model = os.getenv("GEMINI_VOICE_MODEL", "").strip() or model
    cors_raw = os.getenv("CORS_ORIGINS", DEFAULT_CORS_ORIGINS).strip() or DEFAULT_CORS_ORIGINS
    return Settings(
        gemini_api_key=key or None,
        gemini_model=model,
        gemini_fallback_model=fallback_model,
        gemini_voice_api_key=voice_key or None,
        gemini_voice_model=voice_model,
        gemini_timeout_seconds=timeout,
        gemini_total_budget_seconds=total_budget,
        cors_origins=parse_cors_origins(cors_raw),
    )


DEFAULT_CORS_ORIGINS = (
    "http://localhost:3000,"
    "https://voice-first-business-assistant.vercel.app"
)


def parse_cors_origins(raw: str) -> list[str]:
    """Split a comma-separated CORS origin list. Empty entries are dropped."""
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gemini_api_key: str | None = None
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_fallback_model: str | None = DEFAULT_GEMINI_FALLBACK_MODEL
    gemini_voice_api_key: str | None = None
    gemini_voice_model: str = DEFAULT_GEMINI_MODEL
    gemini_timeout_seconds: float = Field(default=DEFAULT_GEMINI_TIMEOUT_SECONDS, gt=0)
    gemini_total_budget_seconds: float = Field(default=DEFAULT_TOTAL_BUDGET_SECONDS, gt=0)
    cors_origins: list[str] = Field(
        default_factory=lambda: parse_cors_origins(DEFAULT_CORS_ORIGINS),
    )
