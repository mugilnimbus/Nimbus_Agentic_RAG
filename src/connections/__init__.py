"""Model connections: named OpenAI-compatible endpoints, and model calls with structured output."""

from connections.application import (
    ConnectionStore,
    Endpoint,
    EndpointUnavailable,
    MethodRefused,
    ModelConnections,
    log_model_load_retry,
)
from connections.domain import (
    DEFAULT_CONNECTION,
    ConnectionNotFound,
    ConnectionRefused,
    ModelConnection,
    ModelRef,
    StructuredOutputFailed,
    StructuredOutputMethod,
    check_connection_allowed,
    price_from_env,
)
from connections.infrastructure import OpenAICompatibleEndpoint, SqliteConnectionStore, resolve_host

__all__ = [
    "DEFAULT_CONNECTION",
    "ConnectionNotFound",
    "ConnectionRefused",
    "ConnectionStore",
    "Endpoint",
    "EndpointUnavailable",
    "MethodRefused",
    "ModelConnection",
    "ModelConnections",
    "ModelRef",
    "OpenAICompatibleEndpoint",
    "SqliteConnectionStore",
    "StructuredOutputFailed",
    "StructuredOutputMethod",
    "check_connection_allowed",
    "log_model_load_retry",
    "price_from_env",
    "resolve_host",
]
