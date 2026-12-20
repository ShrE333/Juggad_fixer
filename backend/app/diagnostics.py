"""In-memory ring buffer of recent errors, shown by /api/diag so the owner can see WHY things fail.

Privacy: only the error type and a scrubbed message are kept - never message text or phone numbers
(long digit runs are masked, in case an exception message embeds a chat id).
"""

from __future__ import annotations

import re
from collections import deque
from datetime import datetime, timezone

MAX_ERRORS = 30
_errors: deque[dict] = deque(maxlen=MAX_ERRORS)
_DIGITS = re.compile(r"\d{8,}")


def scrub(text: str) -> str:
    return _DIGITS.sub("***", text)


def record(where: str, exc: BaseException) -> None:
    """Remember one failure. Never raises."""
    try:
        _errors.append({
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "where": where,
            "type": type(exc).__name__,
            "message": scrub(str(exc))[:300],
        })
    except Exception:
        pass


def recent() -> list[dict]:
    """Newest first."""
    return list(reversed(_errors))


def clear() -> None:
    _errors.clear()
