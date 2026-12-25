
from marginpilot.gemini_session import (
    SESSION_KEY_TTL_SECONDS,
    activate_gemini_key,
    clear_gemini_key,
    get_active_gemini_key,
)


def test_valid_key_is_stored_for_two_hours():
    state = {}
    current_time = 1000.0
    validated = []

    def validate_key(key):
        validated.append(key)

    result = activate_gemini_key(
        state,
        "  valid-key  ",
        validate_key,
        lambda: current_time,
    )

    assert result == "active"
    assert validated == ["valid-key"]
    assert state["gemini_active_api_key"] == "valid-key"
    assert state["gemini_key_expires_at"] == (
        current_time + SESSION_KEY_TTL_SECONDS
    )
    assert state["gemini_key_status"] == "active"


def test_invalid_key_is_not_stored_and_blocks_environment_fallback():
    state = {}

    class InvalidKeyError(Exception):
        code = "unauthorized"

    def validate_key(key):
        raise InvalidKeyError()

    result = activate_gemini_key(
        state, "bad-key", validate_key, lambda: 1000.0
    )

    fallback_calls = []

    active_key = get_active_gemini_key(
        state,
        lambda key: fallback_calls.append(key) or "environment-key",
        lambda: 1000.0,
    )

    assert result == "invalid"
    assert state["gemini_key_status"] == "invalid"
    assert state["gemini_key_check_error"] == "unauthorized"
    assert "gemini_active_api_key" not in state
    assert active_key is None
    assert fallback_calls == []


def test_unexpected_validation_error_is_safely_classified():
    state = {}

    def validate_key(key):
        raise RuntimeError("internal details")

    result = activate_gemini_key(
        state, "bad-key", validate_key, lambda: 1000.0
    )

    assert result == "invalid"
    assert state["gemini_key_status"] == "invalid"
    assert state["gemini_key_check_error"] == "unexpected"
    assert "gemini_active_api_key" not in state


def test_key_is_available_before_expiration():
    state = {}
    current_time = 1000.0

    activate_gemini_key(
        state, "valid-key", lambda key: None, lambda: current_time
    )

    current_time += SESSION_KEY_TTL_SECONDS - 1

    assert get_active_gemini_key(
        state, lambda key: "environment-key", lambda: current_time
    ) == "valid-key"


def test_key_expires_at_exact_expiration_time():
    state = {}
    current_time = 1000.0

    activate_gemini_key(
        state, "valid-key", lambda key: None, lambda: current_time
    )

    current_time += SESSION_KEY_TTL_SECONDS

    result = get_active_gemini_key(
        state, lambda key: "environment-key", lambda: current_time
    )

    assert result is None
    assert state["gemini_key_status"] == "expired"
    assert "gemini_active_api_key" not in state
    assert "gemini_key_expires_at" not in state


def test_clear_removes_key_and_blocks_environment_fallback():
    state = {
        "gemini_active_api_key": "valid-key",
        "gemini_key_expires_at": 5000.0,
        "gemini_key_input": "valid-key",
        "gemini_key_check_error": "old-error",
        "gemini_manual_key_used": True,
        "gemini_key_status": "active",
    }

    clear_gemini_key(state)

    fallback_calls = []

    result = get_active_gemini_key(
        state,
        lambda key: fallback_calls.append(key) or "environment-key",
        lambda: 1000.0,
    )

    assert result is None
    assert state["gemini_key_status"] == "cleared"
    assert state["gemini_key_input"] == ""
    assert state["gemini_key_check_error"] is None
    assert "gemini_active_api_key" not in state
    assert "gemini_key_expires_at" not in state
    assert fallback_calls == []


def test_environment_fallback_is_allowed_before_manual_attempt():
    state = {}
    fallback_calls = []

    result = get_active_gemini_key(
        state,
        lambda key: fallback_calls.append(key) or "environment-key",
        lambda: 1000.0,
    )

    assert result == "environment-key"
    assert fallback_calls == [None]


def test_empty_manual_key_does_not_activate_or_store_a_key():
    state = {}

    result = activate_gemini_key(
        state, "   ", lambda key: None, lambda: 1000.0
    )

    assert result == "empty"
    assert state["gemini_key_status"] == "empty"
    assert "gemini_active_api_key" not in state
    assert "gemini_key_expires_at" not in state
