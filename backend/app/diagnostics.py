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


# Optional components report their own status in /api/diag, imported lazily ("module:function").
STATUS_PROVIDERS = {"strands": "app.agent.strands_agent:status"}


def collect_status() -> dict:
    """{name: status dict} from STATUS_PROVIDERS; a failing provider shows its error, never breaks /api/diag."""
    import importlib

    out: dict = {}
    for name, path in STATUS_PROVIDERS.items():
        try:
            mod, fn = path.split(":")
            out[name] = getattr(importlib.import_module(mod), fn)()
        except Exception as e:
            out[name] = {"error": scrub(f"{type(e).__name__}: {e}")[:200]}
    return out
