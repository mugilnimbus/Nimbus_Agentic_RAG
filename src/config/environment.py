import logging
import os
import re
from pathlib import Path
from typing import NamedTuple


def project_root(start: Path | None = None) -> Path:
    """Find the repository root without depending on a fixed package depth."""
    candidate = (start or Path.cwd()).resolve()
    if candidate.is_file():
        candidate = candidate.parent
    for directory in (candidate, *candidate.parents):
        if (directory / "pyproject.toml").is_file():
            return directory
    return Path.cwd().resolve()


# LangChain sends traces to LangSmith when one of these is on. Nimbus keeps every trace on this machine.
TRACING_VARIABLES = ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2")


def load_env_file(path: Path) -> None:
    """Read .env without replacing variables that are set. Tracing to LangSmith is always turned off."""
    for name in TRACING_VARIABLES:
        os.environ[name] = "false"
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() in TRACING_VARIABLES:
            continue
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def env_str(name: str, default: str | None = None) -> str:
    value = os.environ.get(name, default)
    if value in {None, ""}:
        raise RuntimeError(f"Missing required configuration value: {name}")
    return str(value)


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value not in {None, ""} else default


def env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value in {None, ""}:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


LOCAL_KEY = "local-key"  # the placeholder sent when no key is configured; local servers accept it
_LOGGER = logging.getLogger(__name__)


class EmbeddingEndpoint(NamedTuple):
    base_url: str
    api_key: str


def _env(name: str) -> str:
    return str(os.environ.get(name) or "").strip()


def embedding_endpoint() -> EmbeddingEndpoint:
    """The one place that resolves where embeddings go.

    EMBEDDING_BASE_URL empty (or equal to OPENAI_BASE_URL) means the chat endpoint and its key. When it
    differs, the key is EMBEDDING_API_KEY only; the chat key is never sent to a second server.
    """
    chat_url = _env("OPENAI_BASE_URL").rstrip("/")
    url = _env("EMBEDDING_BASE_URL").rstrip("/")
    if not url or url == chat_url:
        if url and _env("EMBEDDING_API_KEY"):
            _LOGGER.warning("EMBEDDING_API_KEY is ignored: EMBEDDING_BASE_URL equals OPENAI_BASE_URL, so OPENAI_API_KEY is used.")
        return EmbeddingEndpoint(chat_url, _env("OPENAI_API_KEY") or LOCAL_KEY)
    return EmbeddingEndpoint(url, _env("EMBEDDING_API_KEY") or LOCAL_KEY)


def endpoint_host(url: str) -> str:
    """Host and port of a URL only: no scheme, path, credentials, or query."""
    from urllib.parse import urlparse

    return urlparse(str(url or "")).netloc.rpartition("@")[2]


_URL_CREDENTIALS = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s@]*@")
_BEARER_TOKEN = re.compile(r"(?i)\b(bearer\s+)[^\s\"',}\]]+")
_SECRET_KEY = re.compile(r"\bsk-[^\s\"',}\]]+")


def redact_credentials(text: object) -> str:
    """Remove `user:pass@` from every URL, and mask bearer tokens and `sk-` keys, in a text for errors and events."""
    text = _URL_CREDENTIALS.sub(r"\1", str(text))
    return _SECRET_KEY.sub("sk-***", _BEARER_TOKEN.sub(r"\1***", text))


_BASIC_AUTH = re.compile(r"(?i)\b(basic\s+)[A-Za-z0-9+/]{8,}={0,2}")
_KEY_VALUE = re.compile(
    r"(?i)(\b(?:x-api-key|api[_-]?key|apikey|password|passwd|secret|client[_-]secret|access[_-]token|token|authorization)\b"
    r"[\"']?\s*[:=]\s*[\"']?)[^\s\"',&}\]]{4,}"
)
_AWS_KEY = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
_GITHUB_TOKEN = re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}")
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*")
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b")
_CARD_CANDIDATE = re.compile(r"(?<![\w-])\d(?:[ -]?\d){12,18}(?![\w-])")
_PHONE = re.compile(
    r"(?<![\w+])(?:"
    r"\+\d{1,3}[ .-]?(?:\(\d{1,4}\)[ .-]?)?\d{2,4}(?:[ .-]\d{2,4}){1,4}"  # international: +44 20 7946 0958
    r"|(?:\(\d{3}\) ?|\d{3}[-.])\d{3}[-.]\d{4}"  # US: (415) 555-0132, 415-555-0132, 415.555.0132
    r")(?!\w)"
)


def _luhn_valid(digits: str) -> bool:
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2:
            value = value * 2 - 9 if value > 4 else value * 2
        total += value
    return total % 10 == 0


def _mask_card(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group())
    return "[redacted:card]" if 13 <= len(digits) <= 19 and _luhn_valid(digits) else match.group()


def redact_secrets(text: object) -> str:
    """The cheap credential masking, safe for every log: redact_credentials, then `key: value` secrets (quoted or not),
    Basic auth, AWS access keys, GitHub tokens, and JWTs, as `[redacted:<kind>]`."""
    text = _JWT.sub("[redacted:jwt]", redact_credentials(text))
    text = _BASIC_AUTH.sub(r"\1***", text)
    text = _AWS_KEY.sub("[redacted:aws_key]", text)
    text = _GITHUB_TOKEN.sub("[redacted:github_token]", text)
    return _KEY_VALUE.sub(r"\1[redacted:secret]", text)


def redact_sensitive(text: object) -> str:
    """Mask credentials and personal data in logged model content. Masks look like `[redacted:<kind>]`.

    Builds on redact_secrets, then masks emails, IBANs, Luhn-valid 13 to 19 digit card numbers (also spaced or
    hyphenated), and phone numbers. Long numbers that fail the Luhn check stay. The phone rule is loose on purpose:
    a dotted or hyphenated number shaped like 415-555-0132 is masked even when it is not a phone number."""
    text = _EMAIL.sub("[redacted:email]", redact_secrets(text))
    text = _IBAN.sub("[redacted:iban]", text)
    text = _CARD_CANDIDATE.sub(_mask_card, text)
    return _PHONE.sub("[redacted:phone]", text)
