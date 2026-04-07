"""
Tests for pipeline/rate_limiter.py — global rate limiting between Gemini API calls.

Run: cd backend && PYTHONPATH=. python -m pytest tests/test_rate_limiter.py -v
"""
import time
import threading
import pytest
from pipeline.rate_limiter import wait_for_rate_limit, reset, _MIN_SPACING_SECONDS


@pytest.fixture(autouse=True)
def clean_state():
    """Reset the global rate limiter state before every test."""
    reset()
    yield
    reset()


# ── First call ─────────────────────────────────────────────────────────────────

def test_first_call_does_not_wait():
    """Fresh limiter: first call should return almost instantly."""
    start = time.time()
    wait_for_rate_limit()
    elapsed = time.time() - start
    assert elapsed < 0.5, f"First call should not wait, took {elapsed:.2f}s"


# ── Subsequent calls ───────────────────────────────────────────────────────────

def test_second_call_waits_approximately_min_spacing(monkeypatch):
    """After one call, the next should wait ~_MIN_SPACING_SECONDS."""
    # Patch spacing to 0.1s so the test finishes quickly
    monkeypatch.setattr("pipeline.rate_limiter._MIN_SPACING_SECONDS", 0.1)
    reset()

    wait_for_rate_limit()      # call 1 — sets last_call_time
    start = time.time()
    wait_for_rate_limit()      # call 2 — should wait ~0.1s
    elapsed = time.time() - start

    assert 0.08 <= elapsed <= 0.5, f"Expected ~0.1s wait, got {elapsed:.3f}s"


def test_third_call_waits_again(monkeypatch):
    monkeypatch.setattr("pipeline.rate_limiter._MIN_SPACING_SECONDS", 0.1)
    reset()

    wait_for_rate_limit()
    wait_for_rate_limit()

    start = time.time()
    wait_for_rate_limit()
    elapsed = time.time() - start

    assert elapsed >= 0.08, f"Third call should also wait, got {elapsed:.3f}s"


# ── No double-wait ─────────────────────────────────────────────────────────────

def test_call_after_full_spacing_does_not_wait(monkeypatch):
    """If enough time has already passed, wait_for_rate_limit should not sleep."""
    monkeypatch.setattr("pipeline.rate_limiter._MIN_SPACING_SECONDS", 0.05)
    reset()

    wait_for_rate_limit()        # sets last_call_time
    time.sleep(0.1)              # wait more than spacing

    start = time.time()
    wait_for_rate_limit()        # should return immediately
    elapsed = time.time() - start

    assert elapsed < 0.05, f"Should not have waited, elapsed={elapsed:.3f}s"


# ── Thread safety ──────────────────────────────────────────────────────────────

def test_concurrent_calls_are_serialized(monkeypatch):
    """Multiple threads calling wait_for_rate_limit should not overlap API calls."""
    monkeypatch.setattr("pipeline.rate_limiter._MIN_SPACING_SECONDS", 0.05)
    reset()

    call_times = []

    def _call():
        wait_for_rate_limit()
        call_times.append(time.time())

    threads = [threading.Thread(target=_call) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    call_times.sort()
    # Each consecutive call must be at least 0.04s apart
    for i in range(1, len(call_times)):
        gap = call_times[i] - call_times[i - 1]
        assert gap >= 0.04, f"Calls {i-1} and {i} too close: {gap:.3f}s"


# ── Reset ──────────────────────────────────────────────────────────────────────

def test_reset_allows_immediate_next_call(monkeypatch):
    monkeypatch.setattr("pipeline.rate_limiter._MIN_SPACING_SECONDS", 2.0)

    wait_for_rate_limit()    # sets last_call_time
    reset()                  # clears last_call_time

    start = time.time()
    wait_for_rate_limit()    # should not wait after reset
    elapsed = time.time() - start
    assert elapsed < 0.5
