"""
Global rate limiter for Gemini API calls.

Enforces minimum 12-second spacing between consecutive API calls to respect
the free-tier 5 RPM (requests per minute) limit. Prevents rapid sequential
calls from HyDE → rerank → generate from violating rate limits.
"""

import time
import threading

# Gemini free-tier limit: 5 requests per minute = 1 request per 12 seconds minimum
_MIN_SPACING_SECONDS = 12.0

# Global state (protected by lock)
_lock = threading.Lock()
_last_call_time = 0.0


def wait_for_rate_limit() -> None:
    """
    Block until it's safe to make the next Gemini API call.
    Enforces minimum _MIN_SPACING_SECONDS between consecutive calls.
    """
    global _last_call_time

    with _lock:
        elapsed = time.time() - _last_call_time
        if elapsed < _MIN_SPACING_SECONDS:
            wait_time = _MIN_SPACING_SECONDS - elapsed
            time.sleep(wait_time)
        _last_call_time = time.time()


def reset() -> None:
    """Reset rate limiter state (for testing)."""
    global _last_call_time
    with _lock:
        _last_call_time = 0.0
