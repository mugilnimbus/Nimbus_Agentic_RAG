"""Token usage, cost, and prompt versions of model calls. Pure functions and one small thread-local tap."""

from __future__ import annotations

import contextvars
import hashlib
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Iterator

PROMPT_VERSION_CHARS = 12


def prompt_version(text: str) -> str:
    """The first 12 hex characters of the SHA-256 of the exact prompt text. Any edit changes it."""
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:PROMPT_VERSION_CHARS]


@dataclass(frozen=True)
class Usage:
    """Tokens of one or more model calls. known is false when any call reported nothing."""

    input_tokens: int = 0
    output_tokens: int = 0
    known: bool = True

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.input_tokens + other.input_tokens, self.output_tokens + other.output_tokens, self.known and other.known)

    def public(self) -> dict:
        return {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens, "known": self.known}


UNKNOWN = Usage(0, 0, False)


def _count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def usage_from(value: Any) -> Usage:
    """Reads a LangChain message (usage_metadata) or an OpenAI response (usage). Never raises."""
    try:
        meta = getattr(value, "usage_metadata", None)
        source: Any = meta if isinstance(meta, dict) else getattr(value, "usage", None)
        names = ("input_tokens", "output_tokens") if isinstance(meta, dict) else ("prompt_tokens", "completion_tokens")
        if source is None:
            return UNKNOWN
        read = source.get if isinstance(source, dict) else lambda key: getattr(source, key, None)
        tokens = _count(read(names[0])), _count(read(names[1]))
    except Exception:  # noqa: BLE001 - usage is a report; it must never break a model call
        return UNKNOWN
    return Usage(tokens[0], tokens[1]) if None not in tokens else UNKNOWN  # type: ignore[arg-type]


def cost(usage: Usage, connection: Any) -> float | None:
    """USD for the tokens at the connection's prices. None when a price is missing or the tokens are unknown."""
    price_in = getattr(connection, "price_input_per_million", None)
    price_out = getattr(connection, "price_output_per_million", None)
    if price_in is None or price_out is None or not usage.known:
        return None
    return (usage.input_tokens * price_in + usage.output_tokens * price_out) / 1_000_000


# -- the tap: an adapter reports the usage of a call; the caller that wrapped the call collects it ----------
# A ContextVar, not a thread-local, so work submitted to a pool with bind_context() keeps the same tap.

_captures: ContextVar[list[Usage] | None] = ContextVar("nimbus_usage_capture", default=None)


def report_usage(usage: Usage) -> None:
    """Called by a model adapter after a call. It reaches the innermost capture of this context, if any."""
    found = _captures.get()
    if found is not None:
        found.append(usage)


@contextmanager
def capture_usage() -> Iterator[list[Usage]]:
    found: list[Usage] = []
    token = _captures.set(found)
    try:
        yield found
    finally:
        _captures.reset(token)


def bind_context(function: Callable[..., Any]) -> Callable[..., Any]:
    """Wraps a function so that, run on a pool thread, it sees the context of the thread that bound it."""
    context = contextvars.copy_context()
    return lambda *args, **kwargs: context.copy().run(function, *args, **kwargs)


def total_of(usages: list[Usage]) -> Usage:
    """The sum of reported usages. A call that reported nothing makes the sum unknown."""
    if not usages:
        return UNKNOWN
    total = Usage()
    for item in usages:
        total += item
    return total
