import pytest

from marginpilot import gemini as gemini_mod
from marginpilot.gemini import GeminiServiceError
from marginpilot.gemini_session import (
    ACTIVE_KEY,
    CHECK_ERROR_KEY,
    EXPIRES_AT_KEY,
    KEY_INPUT_KEY,
    MANUAL_USED_KEY,
    SESSION_KEY_TTL_SECONDS,
    STATUS_KEY,
    activate_gemini_key,
    clear_gemini_key,
    get_active_gemini_key,
)


class FakeClock:
    def __init__(self, start=1_000_000.0):
        self.current = float(start)

    def __call__(self):
        return self.current

    def advance(self, seconds):
        self.current += seconds


@pytest.fixture(autouse=True)
def block_real_google_calls(monkeypatch):
    def forbid_client(*args, **kwargs):
        raise AssertionError("Real Google API client must not be instantiated in session tests.")

    monkeypatch.setattr(gemini_mod.genai, "Client", forbid_client)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


@pytest.fixture
def session_state():
    return {}


@pytest.fixture
def clock():
    return FakeClock()


def _fail_if_resolve_called(_api_key=None):
    raise AssertionError("resolve_key must not be called after a manual key attempt.")


def _fail_if_validate_called(_api_key):
    raise AssertionError("validate_key must not be called for an empty or whitespace-only key.")


def test_ttl_constant_is_two_hours():
    assert SESSION_KEY_TTL_SECONDS == 7200


def test_successful_activation_stores_key_and_expiry(session_state, clock):
    validated = []

    def validate(key):
        validated.append(key)
        return True

    outcome = activate_gemini_key(session_state, "VALID-KEY", validate, clock)

    assert outcome == "active"
    assert validated == ["VALID-KEY"]
    assert session_state[ACTIVE_KEY] == "VALID-KEY"
    assert session_state[EXPIRES_AT_KEY] == clock() + SESSION_KEY_TTL_SECONDS
    assert session_state[STATUS_KEY] == "active"
    assert session_state[CHECK_ERROR_KEY] is None
    assert session_state[MANUAL_USED_KEY] is True


def test_activation_trims_whitespace_before_validation_and_storage(session_state, clock):
    validated = []

    def validate(key):
        validated.append(key)
        return True

    outcome = activate_gemini_key(session_state, "  \tVALID-KEY\n  ", validate, clock)

    assert outcome == "active"
    assert validated == ["VALID-KEY"]
    assert session_state[ACTIVE_KEY] == "VALID-KEY"


@pytest.mark.parametrize("raw_key", ["", None])
def test_initial_empty_submission_rejected_and_blocks_env_fallback(
    session_state, clock, monkeypatch, raw_key
):
    monkeypatch.setenv("GEMINI_API_KEY", "ENV-KEY")

    outcome = activate_gemini_key(session_state, raw_key, _fail_if_validate_called, clock)

    assert outcome == "empty"
    assert session_state[STATUS_KEY] == "empty"
    assert session_state[CHECK_ERROR_KEY] is None
    assert session_state[MANUAL_USED_KEY] is True
    assert ACTIVE_KEY not in session_state
    assert EXPIRES_AT_KEY not in session_state
    assert get_active_gemini_key(session_state, _fail_if_resolve_called, clock) is None


def test_initial_whitespace_only_submission_rejected_and_blocks_env_fallback(
    session_state, clock, monkeypatch
):
    monkeypatch.setenv("GEMINI_API_KEY", "ENV-KEY")

    outcome = activate_gemini_key(session_state, "   \t\n  ", _fail_if_validate_called, clock)

    assert outcome == "empty"
    assert session_state[STATUS_KEY] == "empty"
    assert session_state[CHECK_ERROR_KEY] is None
    assert session_state[MANUAL_USED_KEY] is True
    assert ACTIVE_KEY not in session_state
    assert EXPIRES_AT_KEY not in session_state
    assert get_active_gemini_key(session_state, _fail_if_resolve_called, clock) is None


@pytest.mark.parametrize(
    "error_code",
    [
        "auth",
        "rate_limit",
        "timeout",
        "connection",
        "service",
        "bad_request",
        "model_unavailable",
        "no_api_key",
        "empty_response",
        "unexpected",
    ],
)
def test_validation_gemini_service_error_does_not_activate_key(session_state, clock, error_code):
    secret = "BAD-SECRET-KEY-001"

    def validate(_key):
        raise GeminiServiceError(error_code)

    outcome = activate_gemini_key(session_state, secret, validate, clock)

    assert outcome == "invalid"
    assert session_state[STATUS_KEY] == "invalid"
    assert session_state[CHECK_ERROR_KEY] == error_code
    assert session_state[MANUAL_USED_KEY] is True
    assert ACTIVE_KEY not in session_state
    assert EXPIRES_AT_KEY not in session_state
    assert secret not in repr(session_state)


def test_unknown_gemini_service_error_code_sanitized_to_unexpected(session_state, clock):
    secret = "LEAKED-KEY-VALUE"

    def validate(_key):
        raise GeminiServiceError(secret)

    outcome = activate_gemini_key(session_state, secret, validate, clock)

    assert outcome == "invalid"
    assert session_state[CHECK_ERROR_KEY] == "unexpected"
    assert secret not in repr(session_state)


def test_validator_returning_false_rejects_key(session_state, clock):
    secret = "FALSE-REJECTED-KEY"

    outcome = activate_gemini_key(session_state, secret, lambda _key: False, clock)

    assert outcome == "invalid"
    assert session_state[STATUS_KEY] == "invalid"
    assert session_state[CHECK_ERROR_KEY] == "auth"
    assert session_state[MANUAL_USED_KEY] is True
    assert ACTIVE_KEY not in session_state
    assert secret not in repr(session_state)


def test_unexpected_validation_exception_does_not_activate_or_leak(session_state, clock):
    secret = "RAW-SECRET-BOOM-KEY"

    def validate(_key):
        raise RuntimeError(f"boom with {secret}")

    outcome = activate_gemini_key(session_state, secret, validate, clock)

    assert outcome == "invalid"
    assert session_state[STATUS_KEY] == "invalid"
    assert session_state[CHECK_ERROR_KEY] == "unexpected"
    assert session_state[MANUAL_USED_KEY] is True
    assert ACTIVE_KEY not in session_state
    assert EXPIRES_AT_KEY not in session_state
    assert secret not in repr(session_state)


def test_failed_reactivation_removes_previous_active_key(session_state, clock):
    assert activate_gemini_key(session_state, "OLD-KEY", lambda _k: True, clock) == "active"

    def fail(_key):
        raise GeminiServiceError("auth")

    assert activate_gemini_key(session_state, "NEW-BAD", fail, clock) == "invalid"
    assert ACTIVE_KEY not in session_state
    assert EXPIRES_AT_KEY not in session_state
    assert get_active_gemini_key(session_state, _fail_if_resolve_called, clock) is None


def test_key_available_before_expiration(session_state, clock):
    activate_gemini_key(session_state, "MANUAL-OK", lambda _k: True, clock)

    assert get_active_gemini_key(session_state, _fail_if_resolve_called, clock) == "MANUAL-OK"

    clock.advance(SESSION_KEY_TTL_SECONDS - 1)
    assert get_active_gemini_key(session_state, _fail_if_resolve_called, clock) == "MANUAL-OK"
    assert session_state[STATUS_KEY] == "active"


def test_key_expires_exactly_at_expiration_timestamp_and_is_removed(session_state, clock):
    activate_gemini_key(session_state, "MANUAL-OK", lambda _k: True, clock)

    clock.advance(SESSION_KEY_TTL_SECONDS)
    result = get_active_gemini_key(session_state, _fail_if_resolve_called, clock)

    assert result is None
    assert session_state[STATUS_KEY] == "expired"
    assert session_state[MANUAL_USED_KEY] is True
    assert ACTIVE_KEY not in session_state
    assert EXPIRES_AT_KEY not in session_state


def test_expiration_prevents_environment_fallback(session_state, clock, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "ENV-KEY")
    activate_gemini_key(session_state, "MANUAL-OK", lambda _k: True, clock)

    clock.advance(SESSION_KEY_TTL_SECONDS + 5)

    assert get_active_gemini_key(session_state, lambda _k=None: "ENV-KEY", clock) is None
    assert get_active_gemini_key(session_state, _fail_if_resolve_called, clock) is None
    assert session_state[STATUS_KEY] == "expired"
    assert session_state[MANUAL_USED_KEY] is True


def test_clearing_active_key_removes_key_expiry_and_input_text(session_state, clock):
    activate_gemini_key(session_state, "MANUAL-OK", lambda _k: True, clock)
    session_state[KEY_INPUT_KEY] = "unsubmitted-text"
    session_state[CHECK_ERROR_KEY] = "auth"

    clear_gemini_key(session_state)

    assert ACTIVE_KEY not in session_state
    assert EXPIRES_AT_KEY not in session_state
    assert session_state[KEY_INPUT_KEY] == ""
    assert session_state[CHECK_ERROR_KEY] is None
    assert session_state[STATUS_KEY] == "cleared"
    assert session_state[MANUAL_USED_KEY] is True


def test_clearing_prevents_environment_fallback(session_state, clock):
    activate_gemini_key(session_state, "MANUAL-OK", lambda _k: True, clock)
    clear_gemini_key(session_state)

    assert get_active_gemini_key(session_state, _fail_if_resolve_called, clock) is None

    # Even a subsequent blank submission must not re-enable environment fallback.
    assert activate_gemini_key(session_state, "   ", _fail_if_validate_called, clock) == "empty"
    assert session_state[MANUAL_USED_KEY] is True
    assert get_active_gemini_key(session_state, _fail_if_resolve_called, clock) is None


def test_clearing_without_prior_activation_blocks_environment_fallback(session_state, clock):
    clear_gemini_key(session_state)

    assert session_state[STATUS_KEY] == "cleared"
    assert session_state[MANUAL_USED_KEY] is True
    assert get_active_gemini_key(session_state, _fail_if_resolve_called, clock) is None


def test_failed_manual_activation_prevents_environment_fallback(session_state, clock):
    def fail(_key):
        raise GeminiServiceError("rate_limit")

    activate_gemini_key(session_state, "MANUAL-FAIL", fail, clock)

    assert get_active_gemini_key(session_state, _fail_if_resolve_called, clock) is None


@pytest.mark.parametrize("raw_key", ["", "   \t\n  "])
def test_empty_submission_after_active_key_clears_key_and_blocks_env_fallback(
    session_state, clock, raw_key
):
    activate_gemini_key(session_state, "MANUAL-OK", lambda _k: True, clock)

    outcome = activate_gemini_key(session_state, raw_key, _fail_if_validate_called, clock)

    assert outcome == "empty"
    assert session_state[STATUS_KEY] == "empty"
    assert session_state[CHECK_ERROR_KEY] is None
    assert session_state[MANUAL_USED_KEY] is True
    assert ACTIVE_KEY not in session_state
    assert EXPIRES_AT_KEY not in session_state
    assert get_active_gemini_key(session_state, _fail_if_resolve_called, clock) is None


def test_environment_fallback_works_before_any_manual_attempt(session_state, clock):
    resolve_calls = []

    def resolve(api_key=None):
        resolve_calls.append(api_key)
        return "ENV-KEY"

    assert get_active_gemini_key(session_state, resolve, clock) == "ENV-KEY"
    assert resolve_calls == [None]

    session_state[STATUS_KEY] = "not_added"
    assert get_active_gemini_key(session_state, resolve, clock) == "ENV-KEY"
    assert resolve_calls == [None, None]


def test_active_status_with_missing_key_expires_safely(session_state, clock):
    session_state[STATUS_KEY] = "active"
    session_state[EXPIRES_AT_KEY] = clock() + SESSION_KEY_TTL_SECONDS

    result = get_active_gemini_key(session_state, _fail_if_resolve_called, clock)

    assert result is None
    assert ACTIVE_KEY not in session_state
    assert EXPIRES_AT_KEY not in session_state
    assert session_state[STATUS_KEY] == "expired"
    assert session_state[MANUAL_USED_KEY] is True


@pytest.mark.parametrize("stored_key", [None, "", "   "])
def test_active_status_with_blank_key_expires_safely(session_state, clock, stored_key):
    session_state[STATUS_KEY] = "active"
    session_state[ACTIVE_KEY] = stored_key
    session_state[EXPIRES_AT_KEY] = clock() + SESSION_KEY_TTL_SECONDS

    result = get_active_gemini_key(session_state, _fail_if_resolve_called, clock)

    assert result is None
    assert ACTIVE_KEY not in session_state
    assert EXPIRES_AT_KEY not in session_state
    assert session_state[STATUS_KEY] == "expired"
    assert session_state[MANUAL_USED_KEY] is True


def test_active_status_with_missing_expiration_expires_safely(session_state, clock):
    session_state[STATUS_KEY] = "active"
    session_state[ACTIVE_KEY] = "ORPHAN-KEY"

    result = get_active_gemini_key(session_state, _fail_if_resolve_called, clock)

    assert result is None
    assert ACTIVE_KEY not in session_state
    assert EXPIRES_AT_KEY not in session_state
    assert session_state[STATUS_KEY] == "expired"
    assert session_state[MANUAL_USED_KEY] is True


def test_no_real_google_api_requests_possible_in_tests():
    with pytest.raises(AssertionError, match="Real Google API"):
        gemini_mod.genai.Client(api_key="FAKE", http_options=None)
