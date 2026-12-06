"""Facts that both services share: the version, the request size limit, and the stable error codes."""

from __future__ import annotations

from functools import cache
from http import HTTPStatus
from importlib import metadata

from config.environment import env_int

DEFAULT_MAX_REQUEST_BYTES = 200 * 1024 * 1024
ERROR_CODES = {
    HTTPStatus.BAD_REQUEST: "bad_request",
    HTTPStatus.FORBIDDEN: "forbidden",
    HTTPStatus.NOT_FOUND: "not_found",
    HTTPStatus.METHOD_NOT_ALLOWED: "method_not_allowed",
    HTTPStatus.CONFLICT: "conflict",
    HTTPStatus.REQUEST_ENTITY_TOO_LARGE: "too_large",
    HTTPStatus.UNPROCESSABLE_ENTITY: "invalid",
    HTTPStatus.SERVICE_UNAVAILABLE: "unavailable",
}


@cache
def app_version() -> str:
    """The installed package version, as `GET /api/health` reports it."""
    try:
        return metadata.version("nimbus-agentic-rag")
    except metadata.PackageNotFoundError:
        return "unknown"


def max_request_bytes() -> int:
    return env_int("MAX_REQUEST_BYTES", DEFAULT_MAX_REQUEST_BYTES)


def error_code(status: int) -> str:
    """A stable, machine-readable code for an error status. Clients match on it, not on the message text."""
    status = HTTPStatus(status)
    if status in ERROR_CODES:
        return ERROR_CODES[status]
    return "internal" if status >= 500 else "error"


def with_error_code(payload: dict, status: int) -> dict:
    """Add `code` to an error body that has none. Success bodies stay as they are."""
    if int(status) >= 400 and "error" in payload and "code" not in payload:
        return {**payload, "code": error_code(status)}
    return payload
