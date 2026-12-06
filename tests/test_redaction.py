"""Contract tests of log redaction (Issue #13).

redact_sensitive(text) -> str masks secrets and personal data in logged model content. Masks look like
[redacted:<kind>]. The runtime log store applies it to model content before the row is written.
These tests use a real local SQLite runtime store; nothing is mocked.
"""

from __future__ import annotations

import json
import re

import pytest

from storage import RuntimeStore

MASK = re.compile(r"\[redacted:[a-z_]+\]")


def redact(text: str) -> str:
    # Imported here so each test fails on its own while redact_sensitive does not exist.
    from config.environment import redact_sensitive

    return redact_sensitive(text)


# -- redact_sensitive: secrets -----------------------------------------------------------


FAKE_SK = "sk-" + "proj-Ab12Cd34Ef56Gh78"  # fake value, split so secret scanners skip it


@pytest.mark.parametrize("secret, text", [
    (FAKE_SK, f"Use the key {FAKE_SK} for the call."),
    ("eyJhbGciOiJIUzI1NiJ9.e30.Zm9vYmFy", "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.e30.Zm9vYmFy"),
    ("q9W8e7R6t5Y4u3I2", "GET /v1/models?api_key=q9W8e7R6t5Y4u3I2&page=2"),
])
def test_redact_sensitive_removes_api_keys_from_model_content(secret, text):
    out = redact(text)
    assert secret not in out
    assert MASK.search(out) or "***" in out


def test_redact_sensitive_strips_url_credentials_but_keeps_the_host():
    out = redact("Connect to postgres://admin:hunter2@db.internal:5432/nimbus now.")
    assert "hunter2" not in out and "admin:hunter2@" not in out
    assert "db.internal:5432/nimbus" in out


# -- redact_sensitive: personal data -------------------------------------------------------


def test_redact_sensitive_masks_email_addresses_with_the_email_mask():
    out = redact("Contact jane.doe+ops@example.co.uk about the outage.")
    assert out == "Contact [redacted:email] about the outage."


@pytest.mark.parametrize("phone", [
    "+44 20 7946 0958",
    "+1 (415) 555-0132",
    "(415) 555-0132",
    "415-555-0132",
    "415.555.0132",
])
def test_redact_sensitive_masks_international_and_us_phone_numbers(phone):
    out = redact(f"Call {phone} after 18:00.")
    assert phone not in out and "0958" not in out and "0132" not in out
    assert MASK.search(out)
    assert out.startswith("Call ") and out.endswith(" after 18:00.")


@pytest.mark.parametrize("iban", ["GB82 WEST 1234 5698 7654 32", "DE89370400440532013000"])
def test_redact_sensitive_masks_iban_like_account_numbers(iban):
    out = redact(f"Pay to {iban} by Friday.")
    assert iban not in out and "5698" not in out and "0532013000" not in out
    assert MASK.search(out)


@pytest.mark.parametrize("card", [
    "4111111111111111",      # 16 digits, Luhn valid
    "378282246310005",       # 15 digits, Luhn valid
    "4222222222222",         # 13 digits, Luhn valid
    "4111 1111 1111 1111",   # grouped with spaces
    "5500-0055-5555-5559",   # grouped with hyphens
])
def test_redact_sensitive_masks_luhn_valid_card_numbers(card):
    out = redact(f"Card {card} was declined.")
    digits = card.replace(" ", "").replace("-", "")
    assert card not in out and digits not in out.replace(" ", "").replace("-", "")
    assert MASK.search(out)


@pytest.mark.parametrize("number", [
    "1234567890123456",      # an asset id of 16 digits that fails the Luhn check
    "1733212345678",         # a millisecond timestamp of 13 digits that fails the Luhn check
    "1234567890123456789",   # 19 digits that fail the Luhn check
])
def test_redact_sensitive_keeps_long_numbers_that_are_not_cards(number):
    # A redactor that masks every long number hides asset ids and timestamps; a loose phone rule
    # can also bite 10 digits out of them.
    text = f"asset {number} indexed"
    assert redact(text) == text


def test_redact_sensitive_leaves_ordinary_text_unchanged():
    text = ("Port 7443 with the /readyz health endpoint. Released 2026-12-03 at 03:20 UTC, version 1.2.3, "
            "incident INC-482, 96 hours, see https://docs.example.com/guide#ports.")
    assert redact(text) == text


def test_redact_sensitive_accepts_non_string_values():
    assert redact(12345) == "12345"  # type: ignore[arg-type]


# -- runtime log store ----------------------------------------------------------------------

KEY = "sk-" + "live-9f8e7d6c5b4a3210"  # split so secret scanners skip this fake value
EMAIL = "mira.chen@example.org"
CARD = "4111111111111111"
HOSTILE = f"My key is {KEY}, mail me at {EMAIL}, card {CARD}."


def _stored(store: RuntimeStore, log_id: int) -> str:
    """The stored row as it sits in SQLite: message and raw context JSON."""
    with store.connect() as connection:
        row = connection.execute("SELECT message, context_json FROM logs WHERE id=?", (log_id,)).fetchone()
    return f"{row['message']}\n{row['context_json']}"


def test_log_store_redacts_key_email_and_card_in_a_model_call_event_before_writing(tmp_path):
    # The issue's done-when: a test shows a redacted key in a log.
    store = RuntimeStore(tmp_path / "runtime.sqlite")
    event = {
        "operation": "chat", "model": "gemma", "status": "success", "duration_ms": 12.0,
        "input": [{"role": "system", "content": "Answer from sources."}, {"role": "user", "content": HOSTILE}],
        "output": f"Noted: {KEY} / {EMAIL} / {CARD}",
    }
    log_id = store.log_interaction(category="llm", subcategory="chat", source_component="application",
                                   target_component="lmstudio", event="chat", message="gemma chat success",
                                   context=event, interaction_id="llm_1")
    raw = _stored(store, log_id)
    assert KEY not in raw and EMAIL not in raw and CARD not in raw
    assert "[redacted:email]" in raw
    stored = store.log_entry(log_id)["context"]
    assert stored["input"][0]["content"] == "Answer from sources."  # clean content stays the same
    assert MASK.search(stored["input"][1]["content"]) and MASK.search(stored["output"])
    assert stored["model"] == "gemma" and stored["duration_ms"] == 12.0  # structure and numbers kept


def test_log_store_redacts_model_content_written_through_log_for_the_llm_component(tmp_path):
    store = RuntimeStore(tmp_path / "runtime.sqlite")
    log_id = store.log("info", "llm", "chat", f"prompt: {HOSTILE}", context={"prompt": HOSTILE, "output": KEY})
    raw = _stored(store, log_id)
    assert KEY not in raw and EMAIL not in raw and CARD not in raw
    assert "[redacted:email]" in raw


def test_log_store_redacts_secrets_in_a_log_read_back_through_logs_search(tmp_path):
    # The log viewer reads through logs(); the secret must not be findable there either.
    store = RuntimeStore(tmp_path / "runtime.sqlite")
    store.log_interaction(category="llm", subcategory="chat", source_component="testbench",
                          target_component="model", event="chat", message="gemma chat success",
                          context={"input": HOSTILE, "output": "ok"})
    assert store.logs(search=KEY) == [] and store.logs(search=EMAIL) == []
    rows = store.logs(category="llm")
    assert rows and KEY not in json.dumps(rows)


def test_log_store_keeps_a_normal_log_without_secrets_unchanged(tmp_path):
    store = RuntimeStore(tmp_path / "runtime.sqlite")
    message = "GET /api/health 200 in 3.10 ms"
    context = {"asset_id": "1234567890123456", "timestamp_ms": "1733212345678", "path": "/api/health", "rows": 3}
    assert redact(message) == message
    log_id = store.log("info", "http", "request", message, context=context)
    entry = store.log_entry(log_id)
    assert entry["message"] == message and entry["context"] == context
