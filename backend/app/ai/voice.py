"""Voice notes: speech-to-text and text-to-speech, each a ladder of providers (see settings.stt_ladder / tts_ladder).

STT: aws (Amazon Transcribe, needs S3_BUCKET) | groq (Whisper, free tier) | sarvam.
TTS: aws (Amazon Polly) | sarvam.
Unconfigured entries are skipped. An AWS access error (AccessDenied / not subscribed / "Operation not allowed" /
OptInRequired - typical of the AWS Free plan) switches AWS voice off for 10 minutes so every voice note
doesn't wait on it.
"""

from __future__ import annotations

import asyncio
import logging
import time

from app import diagnostics
from app.ai import aws_voice, groq, sarvam
from app.config import get_settings

log = logging.getLogger(__name__)

NAMES = {"stt": ("aws", "groq", "sarvam"), "tts": ("aws", "sarvam")}
AWS_COOLDOWN_S = 600.0
_AWS_ACCESS_HINTS = ("accessdenied", "access denied", "not subscribed", "subscriptionrequired", "operation not allowed",
                     "optinrequired", "not authorized", "unrecognizedclient", "invalidclienttokenid",
                     "no credentials", "unable to locate credentials")
_aws_cooldown: tuple[float, str] = (0.0, "")     # (monotonic until, reason), shared by STT and TTS


def aws_cooling() -> float:
    return max(_aws_cooldown[0] - time.monotonic(), 0.0)


def reset_cooldowns() -> None:
    global _aws_cooldown
    _aws_cooldown = (0.0, "")


def _note_failure(name: str, e: BaseException) -> None:
    global _aws_cooldown
    if name == "aws" and any(h in str(e).lower() for h in _AWS_ACCESS_HINTS):
        _aws_cooldown = (time.monotonic() + AWS_COOLDOWN_S, f"{type(e).__name__}: {str(e)[:120]}")
        log.warning("aws voice (Transcribe/Polly) not available, off for %.0fs: %s", AWS_COOLDOWN_S, e)


def ladder(kind: str) -> list[str]:
    """Configured ladder for kind 'stt' or 'tts' (voice_provider=sarvam, the legacy switch, puts Sarvam first)."""
    s = get_settings()
    names: list[str] = []
    for n in (s.stt_ladder if kind == "stt" else s.tts_ladder).split(","):
        n = n.strip().lower()
        if n in NAMES[kind] and n not in names:
            names.append(n)
    if s.voice_provider.strip().lower() == "sarvam" and "sarvam" in names:
        names.remove("sarvam")
        names.insert(0, "sarvam")
    return names


def _configured(name: str, kind: str) -> bool:
    s = get_settings()
    if name == "aws":
        return bool(s.s3_bucket) if kind == "stt" else True
    if name == "groq":
        return bool(s.groq_api_key and s.groq_stt_model.strip())
    return bool(s.sarvam_api_key)


def _usable(kind: str) -> list[str]:
    return [n for n in ladder(kind) if _configured(n, kind) and not (n == "aws" and aws_cooling() > 0)]


def _order(stt: bool) -> list[str]:
    return _usable("stt" if stt else "tts")


def _mod(name: str):
    return {"aws": aws_voice, "groq": groq, "sarvam": sarvam}[name]


def ladders_state() -> dict:
    return {"stt": {"ladder": ladder("stt"), "usable": _usable("stt")},
            "tts": {"ladder": ladder("tts"), "usable": _usable("tts")},
            "aws_voice_cooling": aws_cooling() > 0}


async def transcribe(audio: bytes, mime: str) -> tuple[str, str | None]:
    """(transcript, BCP-47 language like 'hi-IN' or None)."""
    last: Exception | None = None
    for name in _order(stt=True):
        try:
            out = await _mod(name).speech_to_text(audio, mime)
            log.info("stt served by %s", name)
            return out
        except Exception as e:
            log.warning("%s speech-to-text failed, trying next provider: %s", name, e)
            diagnostics.record(f"stt:{name}", e)
            _note_failure(name, e)
            last = e
    raise last or RuntimeError("no speech-to-text provider configured")


async def synthesize(text: str, language: str) -> bytes | None:
    """OGG/Opus voice-note bytes for WhatsApp, or None if unsupported/failed (never raises)."""
    for name in _order(stt=False):
        try:
            out = await _mod(name).text_to_speech(text, language)
            if out:
                log.info("tts served by %s", name)
                return out
            log.info("%s has no voice for %s, trying next provider", name, language)
        except Exception as e:
            log.warning("%s text-to-speech failed, trying next provider: %s", name, e)
            diagnostics.record(f"tts:{name}", e)
            _note_failure(name, e)
    return None


# ------------------------------------------------------------------ self-test (/api/diag/ai)
async def selftest(timeout: float = 20.0) -> list[dict]:
    """One cheap check per configured STT / TTS entry. Never starts the AWS cooldown."""
    s = get_settings()

    async def check(role: str, name: str, model: str, call) -> dict:
        t0 = time.perf_counter()
        row: dict = {"provider": name, "role": role, "model": model, "ok": False, "ms": 0, "error": ""}
        try:
            note = await asyncio.wait_for(call(), timeout)
            row["ok"] = True
            if note:
                row["note"] = note
        except Exception as e:
            row["error"] = diagnostics.scrub(f"{type(e).__name__}: {e}")[:300]
        row["ms"] = round((time.perf_counter() - t0) * 1000)
        return row

    async def groq_stt() -> str:
        if s.groq_stt_model not in await groq.list_models():
            raise RuntimeError(f"model {s.groq_stt_model!r} is not available for this Groq key")
        return ""

    async def transcribe_check() -> str:
        await asyncio.to_thread(lambda: aws_voice._client("transcribe", s.aws_region)
                                .list_transcription_jobs(MaxResults=1))
        return ""

    async def polly_check() -> str:
        await asyncio.to_thread(lambda: aws_voice._client("polly", s.aws_region).describe_voices(LanguageCode="hi-IN"))
        return ""

    async def not_pinged() -> str:
        return "key set; not pinged (no free check endpoint)"

    jobs = []
    for name in [n for n in ladder("stt") if _configured(n, "stt")]:
        call, model = {"aws": (transcribe_check, "transcribe"), "groq": (groq_stt, s.groq_stt_model),
                       "sarvam": (not_pinged, s.sarvam_stt_model)}[name]
        jobs.append(check(f"stt:{name}", name, model, call))
    for name in [n for n in ladder("tts") if _configured(n, "tts")]:
        call, model = {"aws": (polly_check, f"polly:{s.polly_voice_hi}"),
                       "sarvam": (not_pinged, s.sarvam_tts_model)}[name]
        jobs.append(check(f"tts:{name}", name, model, call))
    return list(await asyncio.gather(*jobs))
