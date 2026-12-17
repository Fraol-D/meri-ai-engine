"""Health, interpret, and transcribe routes. Health never calls the provider."""

from __future__ import annotations

import logging
import math

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from app.interpreter.continuation import Continuation
from app.interpreter.service import EmptyUtterance, InterpreterService
from app.interpreter.validation import busy_clarification, unknown_clarification
from app.llm.errors import (
    BUSY_MESSAGE,
    ProviderBadResponse,
    ProviderBusy,
    ProviderUnavailable,
    clamp_retry_after,
)
from app.llm.transcriber import AudioTranscriber
from app.schemas.requests import InterpretRequest
from app.schemas.responses import ClarificationResult, InterpretationResult, TranscribeResponse

logger = logging.getLogger(__name__)
router = APIRouter()

ALLOWED_AUDIO_MIME_TYPES = frozenset(
    {
        "audio/webm",
        "audio/ogg",
        "audio/mp4",
        "audio/mpeg",
        "audio/wav",
        "audio/x-wav",
    }
)
MAX_AUDIO_BYTES = 5 * 1024 * 1024
MAX_AUDIO_DURATION_MS = 60_000
_UPLOAD_CHUNK_BYTES = 64 * 1024


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/interpret", response_model=InterpretationResult, response_model_exclude_none=True)
def interpret(body: InterpretRequest, request: Request) -> JSONResponse:
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="text must not be empty")
    service: InterpreterService = request.app.state.interpreter
    try:
        result = service.interpret(text, body.language, _continuation(body))
    except EmptyUtterance:
        raise HTTPException(status_code=422, detail="text must not be empty") from None
    except ProviderBusy as exc:
        retry_after = clamp_retry_after(exc.retry_after_seconds)
        logger.warning(
            "Provider rate-limited at route (%s); returning busy clarification (retry_after=%ds).",
            type(exc).__name__,
            retry_after,
        )
        busy = busy_clarification(retry_after)
        return JSONResponse(
            status_code=200,
            content=busy.model_dump(mode="json", exclude_none=True),
            headers={"Retry-After": str(busy.retry_after_seconds)},
        )
    except (ProviderUnavailable, ProviderBadResponse) as exc:
        logger.warning(
            "Provider error reached route (%s); returning deterministic clarification.",
            type(exc).__name__,
        )
        fallback = unknown_clarification()
        return JSONResponse(
            status_code=200,
            content=fallback.model_dump(mode="json", exclude_none=True),
        )
    except Exception as exc:
        logger.error("Unexpected interpretation failure: %s", type(exc).__name__)
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})
    headers: dict[str, str] | None = None
    if (
        isinstance(result, ClarificationResult)
        and result.reply_kind == "busy"
        and result.retry_after_seconds is not None
    ):
        headers = {"Retry-After": str(result.retry_after_seconds)}
    return JSONResponse(
        status_code=200,
        content=result.model_dump(mode="json", exclude_none=True),
        headers=headers,
    )


@router.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(
    request: Request,
    audio: UploadFile = File(...),
    duration_ms: str | None = Form(default=None),
) -> JSONResponse:
    try:
        if not _is_valid_duration_ms(duration_ms):
            return JSONResponse(status_code=400, content={"error": "invalid_audio"})

        mime_type = _normalize_mime_type(audio.content_type)
        if mime_type not in ALLOWED_AUDIO_MIME_TYPES:
            return JSONResponse(status_code=400, content={"error": "invalid_audio"})

        audio_bytes = await _read_audio_bytes(audio, MAX_AUDIO_BYTES)
        if audio_bytes is None:
            return JSONResponse(status_code=413, content={"error": "audio_too_large"})
        if not audio_bytes:
            return JSONResponse(status_code=400, content={"error": "invalid_audio"})
    finally:
        await audio.close()

    transcriber: AudioTranscriber | None = getattr(request.app.state, "transcriber", None)
    if transcriber is None:
        return JSONResponse(status_code=503, content={"error": "transcription_unavailable"})

    try:
        text = await run_in_threadpool(transcriber.transcribe, audio_bytes, mime_type)
    except ProviderBusy as exc:
        retry_after = clamp_retry_after(exc.retry_after_seconds)
        logger.warning(
            "Transcription provider rate-limited (%s; retry_after=%ds).",
            type(exc).__name__,
            retry_after,
        )
        return JSONResponse(
            status_code=503,
            content={
                "error": "provider_busy",
                "message": BUSY_MESSAGE,
                "retry_after_seconds": retry_after,
            },
            headers={"Retry-After": str(retry_after)},
        )
    except (ProviderUnavailable, ProviderBadResponse) as exc:
        logger.warning("Transcription provider unavailable (%s).", type(exc).__name__)
        return JSONResponse(status_code=503, content={"error": "transcription_unavailable"})
    except Exception as exc:
        logger.error("Unexpected transcription failure: %s", type(exc).__name__)
        return JSONResponse(status_code=503, content={"error": "transcription_unavailable"})

    payload = TranscribeResponse(text=text.strip())
    return JSONResponse(status_code=200, content=payload.model_dump(mode="json"))


def _normalize_mime_type(content_type: str | None) -> str:
    if not content_type:
        return ""
    return content_type.split(";", 1)[0].strip().lower()


def _is_valid_duration_ms(raw: str | None) -> bool:
    if raw is None:
        return True
    cleaned = raw.strip()
    if not cleaned:
        return True
    try:
        value = float(cleaned)
    except ValueError:
        return False
    if not math.isfinite(value):
        return False
    if value == 0:
        return not cleaned.startswith("-")
    return 0 < value <= MAX_AUDIO_DURATION_MS


async def _read_audio_bytes(upload: UploadFile, max_bytes: int) -> bytes | None:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


def _continuation(body: InterpretRequest) -> Continuation | None:
    context = body.context
    if context is None:
        return None
    original_text = (context.original_text or "").strip()
    known_items = tuple(context.known_items)
    recent_items = tuple(context.recent_items)
    known_items_total = context.known_items_total
    recent_event = context.recent_event
    recent_events = tuple(context.recent_events)
    if (
        not original_text
        and not known_items
        and not recent_items
        and known_items_total is None
        and recent_event is None
        and not recent_events
    ):
        return None
    previous = context.previous_result
    missing = tuple(previous.missing_fields) if previous is not None else ()
    question = (
        previous.question.strip()
        if previous is not None and previous.question and previous.question.strip()
        else None
    )
    return Continuation(
        original_text=original_text,
        missing_fields=missing,
        question=question,
        known_items=known_items,
        recent_items=recent_items,
        known_items_total=known_items_total,
        recent_event=recent_event,
        recent_events=recent_events,
    )
