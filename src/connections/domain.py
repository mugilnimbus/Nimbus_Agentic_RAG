"""Model connection rules: names, endpoint safety, key variables, and structured output methods."""

from __future__ import annotations

import ipaddress
import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Mapping, Sequence
from urllib.parse import urlparse

DEFAULT_CONNECTION = "default"
NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{0,39}$")
KEY_VARIABLE_PATTERN = re.compile(r"^[A-Z_][A-Z0-9_]{0,63}$")
MODEL_ID_MAX_CHARS = 200


class ConnectionRefused(ValueError):
    """The connection breaks a rule of nimbus.app.connections.safe or method. The message says which."""


class ConnectionNotFound(LookupError):
    """No saved connection has this name."""


class StructuredOutputFailed(RuntimeError):
    """A structured output call gave no valid object. The message says why."""


class StructuredOutputMethod(str, Enum):
    AUTO = "auto"
    JSON_SCHEMA = "json_schema"
    JSON_MODE = "json_mode"
    FUNCTION_CALLING = "function_calling"

    @classmethod
    def parse(cls, value: object) -> "StructuredOutputMethod":
        try:
            return cls(str(value or "auto").strip().lower())
        except ValueError:
            allowed = ", ".join(method.value for method in cls)
            raise ConnectionRefused(f"structured_output must be one of: {allowed}.") from None

    def candidates(self) -> tuple["StructuredOutputMethod", ...]:
        """The methods to try, in order. auto tries JSON schema, then JSON mode, then a tool call."""
        if self is StructuredOutputMethod.AUTO:
            return CONCRETE_METHODS
        return (self,)


CONCRETE_METHODS = (
    StructuredOutputMethod.JSON_SCHEMA,
    StructuredOutputMethod.JSON_MODE,
    StructuredOutputMethod.FUNCTION_CALLING,
)


@dataclass(frozen=True)
class ModelRef:
    """A model stage's choice: a saved connection and a model id."""

    connection: str
    model: str

    @classmethod
    def parse(cls, value: object) -> "ModelRef":
        if not isinstance(value, Mapping):
            raise ConnectionRefused("A model reference is an object with connection and model.")
        connection = str(value.get("connection") or "").strip()
        model = str(value.get("model") or "").strip()
        if not NAME_PATTERN.match(connection):
            raise ConnectionRefused("A model reference needs a valid connection name.")
        if not model or len(model) > MODEL_ID_MAX_CHARS:
            raise ConnectionRefused(f"A model reference needs a model id of 1 to {MODEL_ID_MAX_CHARS} characters.")
        return cls(connection, model)


@dataclass(frozen=True)
class ModelConnection:
    """A named OpenAI-compatible endpoint. It keeps the name of its key variable, never the key."""

    name: str
    base_url: str
    api_key_env: str
    structured_output: StructuredOutputMethod
    working_method: StructuredOutputMethod | None = None
    models: tuple[str, ...] = field(default_factory=tuple)
    price_input_per_million: float | None = None  # USD per million input tokens; None when not set
    price_output_per_million: float | None = None

    def methods_to_try(self) -> tuple[StructuredOutputMethod, ...]:
        """The saved working method first, then the other candidates of the configured method."""
        candidates = self.structured_output.candidates()
        if self.working_method in candidates:
            start = candidates.index(self.working_method)
            return candidates[start:]
        return candidates

    def public(self) -> dict:
        return {
            "name": self.name,
            "base_url": self.base_url,
            "api_key_env": self.api_key_env,
            "structured_output": self.structured_output.value,
            "working_method": self.working_method.value if self.working_method else None,
            "models": list(self.models),
            "price_input_per_million": self.price_input_per_million,
            "price_output_per_million": self.price_output_per_million,
            "removable": self.name != DEFAULT_CONNECTION,
        }


Resolver = Callable[[str], Sequence[str]]


def receive_connection(payload: object) -> tuple[ModelConnection, str]:
    """nimbus.app.connections.receive: read a new connection and its test model from untrusted input."""
    if not isinstance(payload, Mapping):
        raise ConnectionRefused("Send a JSON object.")
    name = str(payload.get("name") or "").strip()
    if not NAME_PATTERN.match(name):
        raise ConnectionRefused("name must start with a lowercase letter and use 1 to 40 of a-z, 0-9, _ or -.")
    if name == DEFAULT_CONNECTION:
        raise ConnectionRefused('The connection "default" comes from .env and cannot be added.')
    api_key_env = str(payload.get("api_key_env") or "").strip()
    if api_key_env and not KEY_VARIABLE_PATTERN.match(api_key_env):
        raise ConnectionRefused("api_key_env is the name of a variable in .env, in capitals, not the key itself.")
    test_model = str(payload.get("test_model") or "").strip()
    if len(test_model) > MODEL_ID_MAX_CHARS:
        raise ConnectionRefused(f"test_model is longer than {MODEL_ID_MAX_CHARS} characters.")
    connection = ModelConnection(
        name=name,
        base_url=str(payload.get("base_url") or "").strip().rstrip("/"),
        api_key_env=api_key_env,
        structured_output=StructuredOutputMethod.parse(payload.get("structured_output")),
        price_input_per_million=_price(payload, "price_input_per_million"),
        price_output_per_million=_price(payload, "price_output_per_million"),
    )
    return connection, test_model


def price_from_env(value: str | None, name: str) -> float | None:
    """The optional price of the default connection from .env. Empty means unpriced; anything else must be a valid price."""
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        return _price({name: float(raw)}, name)
    except ValueError:
        raise ConnectionRefused(f"{name} must be a number of zero or more (USD per million tokens), or empty.") from None


def _price(payload: Mapping[str, object], key: str) -> float | None:
    """An optional price in USD per million tokens: a number of zero or more."""
    value = payload.get(key)
    if value is None or value == "":
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ConnectionRefused(f"{key} must be a number of zero or more (USD per million tokens), or empty.")
    return float(value)


def check_connection_allowed(connection: ModelConnection, environment: Mapping[str, str], resolve: Resolver) -> None:
    """nimbus.app.connections.safe: https, or http to a loopback or private address; the key variable is set."""
    parsed = urlparse(connection.base_url)
    host = parsed.hostname or ""
    if parsed.scheme not in {"http", "https"} or not host:
        raise ConnectionRefused("base_url must be an http or https URL with a host.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ConnectionRefused("base_url must not hold credentials, a query, or a fragment.")
    if parsed.scheme == "http" and not _is_local_host(host, resolve):
        raise ConnectionRefused("A public endpoint must use https. http is allowed only to a loopback or private address.")
    if connection.api_key_env and not environment.get(connection.api_key_env):
        raise ConnectionRefused(f"The key variable {connection.api_key_env} is not set in .env.")


def _is_local_host(host: str, resolve: Resolver) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return _is_local_address(host)
    except ValueError:
        pass
    try:
        addresses = list(resolve(host))
    except OSError:
        return False
    return bool(addresses) and all(_is_local_address(address) for address in addresses)


def _is_local_address(value: str) -> bool:
    address = ipaddress.ip_address(value.split("%", 1)[0])
    return address.is_loopback or address.is_private or address.is_link_local
