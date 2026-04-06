"""
Retry helper for Gemini API 429 RESOURCE_EXHAUSTED errors.

Distinguishes two quota types:
  - Per-minute / RPM limits  → retryable, exponential backoff
  - Daily / per-day limits   → NOT retryable, raises immediately with clear message
"""

import re
import time
import logging
from typing import Callable, TypeVar

log = logging.getLogger(__name__)

T = TypeVar("T")

_MAX_RETRIES = 2
_BASE_DELAY  = 5.0   # seconds for first retry (RPM limit)
_MAX_DELAY   = 60.0  # cap on any single wait

# Quota IDs that signal a daily limit — retrying won't help until midnight UTC
_DAILY_QUOTA_MARKERS = (
    "PerDay",
    "per_day",
    "GenerateRequestsPerDay",
)


def _is_daily_quota(msg: str) -> bool:
    return any(marker in msg for marker in _DAILY_QUOTA_MARKERS)


def _parse_retry_delay(msg: str) -> float | None:
    """Pull the server-suggested retry delay (seconds) from the error string."""
    m = re.search(r"retry.*?(\d+(?:\.\d+)?)\s*s", msg, re.IGNORECASE)
    return float(m.group(1)) if m else None


def with_retry(fn: Callable[[], T]) -> T:
    """
    Call fn(); on 429:
      - If it's a daily quota error → raise immediately (retrying wastes quota).
      - If it's an RPM/per-minute limit → wait and retry up to _MAX_RETRIES times.
    Any other exception is re-raised immediately.
    """
    for attempt in range(_MAX_RETRIES + 1):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc)
            is_quota_error = (
                "429" in msg or
                "RESOURCE_EXHAUSTED" in msg or
                "quota" in msg.lower()
            )

            if not is_quota_error:
                raise  # unrelated error — propagate immediately

            # Daily quota exhausted — retrying won't help, surface a clear message
            if _is_daily_quota(msg):
                raise RuntimeError(
                    "Gemini daily quota exhausted for this model. "
                    "The free tier resets at midnight Pacific Time. "
                    "You can switch to a different model via GENERATION_MODEL in backend/.env, "
                    "or wait for the quota to reset."
                ) from exc

            # Per-minute / RPM limit — retry with backoff
            if attempt == _MAX_RETRIES:
                raise

            suggested = _parse_retry_delay(msg)
            wait = min(suggested or (_BASE_DELAY * (2 ** attempt)), _MAX_DELAY)
            log.warning(
                "Gemini RPM limit on attempt %d/%d — retrying in %.0fs",
                attempt + 1, _MAX_RETRIES, wait,
            )
            time.sleep(wait)

    raise RuntimeError("with_retry: unreachable")  # pragma: no cover
