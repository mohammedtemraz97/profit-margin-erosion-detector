"""Testable session-state lifecycle for MarginPilot's Gemini API key."""

from marginpilot.gemini import GeminiServiceError

SESSION_KEY_TTL_SECONDS = 2 * 60 * 60

ACTIVE_KEY = "gemini_active_api_key"
EXPIRES_AT_KEY = "gemini_key_expires_at"
STATUS_KEY = "gemini_key_status"
CHECK_ERROR_KEY = "gemini_key_check_error"
MANUAL_USED_KEY = "gemini_manual_key_used"
KEY_INPUT_KEY = "gemini_key_input"

# Fixed safe error codes shared with marginpilot/gemini.py and app.py TEXT keys.
_SAFE_ERROR_CODES = frozenset({
    "auth",
    "rate_limit",
    "timeout",
    "connection",
    "service",
    "empty_response",
    "no_api_key",
    "unexpected",
    "bad_request",
    "model_unavailable",
})


def _forget_manual_key(session_state):
    """Remove any stored manual API key and its expiration timestamp."""
    session_state.pop(ACTIVE_KEY, None)
    session_state.pop(EXPIRES_AT_KEY, None)


def activate_gemini_key(session_state, raw_key, validate_key, now):
    """Validate a manually entered key and keep it in session_state for two hours.

    Returns one of: 'active', 'empty', or 'invalid'.
    """
    _forget_manual_key(session_state)
    session_state[CHECK_ERROR_KEY] = None
    # Once any manual activation attempt begins (including empty/whitespace),
    # never fall back to GEMINI_API_KEY automatically in this session.
    session_state[MANUAL_USED_KEY] = True

    entered_key = raw_key.strip() if isinstance(raw_key, str) else ""
    if not entered_key:
        session_state[STATUS_KEY] = "empty"
        return "empty"

    try:
        validation_result = validate_key(entered_key)
    except GeminiServiceError as exc:
        session_state[STATUS_KEY] = "invalid"
        session_state[CHECK_ERROR_KEY] = (
            exc.code if exc.code in _SAFE_ERROR_CODES else "unexpected"
        )
        return "invalid"
    except Exception:
        session_state[STATUS_KEY] = "invalid"
        session_state[CHECK_ERROR_KEY] = "unexpected"
        return "invalid"

    if validation_result is False:
        session_state[STATUS_KEY] = "invalid"
        session_state[CHECK_ERROR_KEY] = "auth"
        return "invalid"

    session_state[ACTIVE_KEY] = entered_key
    session_state[EXPIRES_AT_KEY] = now() + SESSION_KEY_TTL_SECONDS
    session_state[STATUS_KEY] = "active"
    return "active"


def clear_gemini_key(session_state):
    """Clear the manual key, expiry time, and input text while blocking env fallback."""
    _forget_manual_key(session_state)
    session_state[KEY_INPUT_KEY] = ""
    session_state[CHECK_ERROR_KEY] = None
    session_state[STATUS_KEY] = "cleared"
    session_state[MANUAL_USED_KEY] = True


def get_active_gemini_key(session_state, resolve_key, now):
    """Return the valid manual key, or the env key only if no manual attempt occurred."""
    status = session_state.get(STATUS_KEY)

    if status == "active":
        active_key = session_state.get(ACTIVE_KEY)
        expires_at = session_state.get(EXPIRES_AT_KEY)
        if (
            not isinstance(active_key, str)
            or not active_key.strip()
            or expires_at is None
            or now() >= expires_at
        ):
            _forget_manual_key(session_state)
            session_state[STATUS_KEY] = "expired"
            session_state[MANUAL_USED_KEY] = True
            return None
        return active_key

    if session_state.get(MANUAL_USED_KEY) or status in ("expired", "cleared"):
        return None

    return resolve_key(None)
