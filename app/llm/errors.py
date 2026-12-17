"""Provider failures. Messages are fixed so client responses cannot leak secrets."""

from __future__ import annotations

import math

DEFAULT_RETRY_AFTER_SECONDS = 60
MIN_RETRY_AFTER_SECONDS = 5
MAX_RETRY_AFTER_SECONDS = 300
BUSY_MESSAGE = "Meri is busy right now. Please try again in a minute."


def clamp_retry_after(seconds: int | float | None) -> int:
    """Normalize a retry delay to an integer in [5, 300], defaulting to 60."""
    if seconds is None or isinstance(seconds, bool):
        return DEFAULT_RETRY_AFTER_SECONDS
    if isinstance(seconds, float) and not math.isfinite(seconds):
        return DEFAULT_RETRY_AFTER_SECONDS
    return max(MIN_RETRY_AFTER_SECONDS, min(MAX_RETRY_AFTER_SECONDS, math.ceil(seconds)))


class ProviderUnavailable(Exception):
    """The provider could not be reached or rejected the call."""

    detail = "Interpretation provider is unavailable."


class ProviderBusy(ProviderUnavailable):
    """All provider attempts failed because of rate limiting or quota exhaustion."""

    detail = BUSY_MESSAGE

    def __init__(self, retry_after_seconds: int | float | None = None) -> None:
        self.retry_after_seconds = clamp_retry_after(retry_after_seconds)
        super().__init__(self.detail)


class ProviderBadResponse(Exception):
    """The provider replied with a payload that failed structured validation."""

    detail = "Interpretation provider returned an invalid response."
