
"""Session-scoped Gemini API key management."""

SESSION_KEY_TTL_SECONDS = 2 * 60 * 60


def _forget_manual_key(session_state):
    """Remove the manually activated key and its expiry."""
    session_state.pop("gemini_active_api_key", None)
    session_state.pop("gemini_key_expires_at", None)


def activate_gemini_key(session_state, raw_key, validate_key, now):
    """Validate a manual key and store it for two hours after success."""
    _forget_manual_key(session_state)
    session_state["gemini_key_check_error"] = None

    entered_key = (raw_key or "").strip()

    if not entered_key:
        session_state["gemini_key_status"] = "empty"
        return "empty"

    # A manual attempt disables automatic environment fallback.
    session_state["gemini_manual_key_used"] = True

    try:
        validate_key(entered_key)
    except Exception as exc:
        error_code = getattr(exc, "code", "unexpected")
        session_state["gemini_key_status"] = "invalid"
        session_state["gemini_key_check_error"] = error_code
        return "invalid"

    session_state["gemini_active_api_key"] = entered_key
    session_state["gemini_key_expires_at"] = (
        now() + SESSION_KEY_TTL_SECONDS
    )
    session_state["gemini_key_status"] = "active"
    return "active"


def clear_gemini_key(session_state):
    """Clear the manual key without enabling environment fallback."""
    _forget_manual_key(session_state)
    session_state["gemini_key_input"] = ""
    session_state["gemini_key_check_error"] = None
    session_state["gemini_key_status"] = "cleared"


def get_active_gemini_key(session_state, resolve_key, now):
    """Return the active manual key or the environment fallback when allowed."""
    status = session_state.get("gemini_key_status")
    expires_at = session_state.get("gemini_key_expires_at")

    if status == "active" and expires_at is not None:
        if now() >= expires_at:
            _forget_manual_key(session_state)
            session_state["gemini_key_status"] = "expired"
            return None

        return session_state.get("gemini_active_api_key")

    # Never silently switch to the environment key after a manual attempt.
    if (
        session_state.get("gemini_manual_key_used")
        or status in ("expired", "cleared")
    ):
        return None

    return resolve_key(None)
