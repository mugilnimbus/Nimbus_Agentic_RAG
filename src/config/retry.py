"""Retry for a model server that cancels a model load while it swaps models, and for short outages.

This lives in config, the layer both `llm` and `connections` already import, so those two layers stay
independent of each other. Two kinds of error are retried, each with its own budget:

- a cancelled or aborted model load (HTTP 400 or 5xx, or a connection reset): 6 attempts, waits of about
  1, 2, 4, 8, 16 s with jitter, so about 31 s in the worst case, longer than a model load.
- a transient error (HTTP 408, 429, 502, 503, 504, or a timeout): 3 attempts, waits of about 1 and 2 s.

A permanent failure, such as "failed to load model" because of insufficient resources, is never retried.
The model clients are built with max_retries=0, so this is the only retry policy.
"""

from __future__ import annotations

import random
import re
import threading
import time
from typing import Callable, TypeVar

T = TypeVar("T")

LOAD_ATTEMPTS = 6
TRANSIENT_ATTEMPTS = 3
BASE_DELAY_SECONDS = 1.0
LOAD_MARKERS = ("failed to load model", "operation canceled", "operation cancelled", "model was unloaded",
                "startup was aborted", "engine protocol")
CANCELLATION_WORDS = ("aborted", "canceled", "cancelled", "unloaded")  # A load marker alone can be permanent.
RESET_MARKERS = ("connection reset", "connection aborted", "remote end closed")
TRANSIENT_STATUSES = frozenset({408, 429, 502, 503, 504})
STATUS_IN_TEXT = re.compile(r"error code:\s*(\d{3})", re.IGNORECASE)


class RetryBudget:
    """Seconds of retry waits that several calls share, such as all model calls of one chat turn."""

    def __init__(self, seconds: float) -> None:
        self._remaining = float(seconds)
        self._lock = threading.Lock()

    def spend(self, seconds: float) -> bool:
        """Takes the wait from the budget. False when too little is left, so the failure is raised instead."""
        with self._lock:
            if seconds > self._remaining:
                return False
            self._remaining -= seconds
            return True


def _causes(error: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: BaseException | None = error
    while seen is not None and len(chain) < 6:
        chain.append(seen)
        seen = seen.__cause__
    return chain


def _statuses(chain: list[BaseException], text: str) -> list[int]:
    codes = [code for code in (getattr(item, "status_code", None) for item in chain) if isinstance(code, int)]
    return codes + [int(code) for code in STATUS_IN_TEXT.findall(text)]


def is_model_load_cancellation(error: BaseException) -> bool:
    """True for a 400 or 5xx whose message names a cancelled or aborted model load, or a connection reset."""
    chain = _causes(error)
    text = " ".join(str(item) for item in chain).lower()
    if any(status != 400 and status < 500 for status in _statuses(chain, text)):
        return False
    if any(isinstance(item, ConnectionResetError) for item in chain):
        return True
    if any(marker in text for marker in RESET_MARKERS):
        return True
    return any(marker in text for marker in LOAD_MARKERS) and any(word in text for word in CANCELLATION_WORDS)


def is_transient_failure(error: BaseException) -> bool:
    """True for HTTP 408, 429, 502, 503, 504, or a timeout."""
    chain = _causes(error)
    text = " ".join(str(item) for item in chain).lower()
    if any(status in TRANSIENT_STATUSES for status in _statuses(chain, text)):
        return True
    return any(isinstance(item, TimeoutError) or "timeout" in type(item).__name__.lower() for item in chain)


def retry_model_load(
    call: Callable[[], T],
    on_retry: Callable[[int, float, BaseException], None] | None = None,
    sleep: Callable[[float], None] | None = None,
    budget: RetryBudget | None = None,
) -> T:
    """Runs call again after a cancelled load (up to 6 attempts) or a transient error (up to 3).

    The last original error is raised. With a budget, a wait the budget cannot pay raises the error at once.
    """
    load_failures = transient_failures = 0
    while True:
        try:
            return call()
        except Exception as exc:
            if is_model_load_cancellation(exc):
                load_failures += 1
                if load_failures >= LOAD_ATTEMPTS:
                    raise
                failures = load_failures
            elif is_transient_failure(exc):
                transient_failures += 1
                if transient_failures >= TRANSIENT_ATTEMPTS:
                    raise
                failures = transient_failures
            else:
                raise
            delay = BASE_DELAY_SECONDS * 2 ** (failures - 1) * random.uniform(0.75, 1.25)
            if budget is not None and not budget.spend(delay):
                raise
            if on_retry:
                try:
                    on_retry(failures, delay, exc)
                except Exception:
                    pass
            (sleep or time.sleep)(delay)
