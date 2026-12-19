"""Amazon Transcribe (speech-to-text, auto language ID) and Amazon Polly (text-to-speech)."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from functools import lru_cache

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from app.ai.sarvam import _to_ogg_opus
from app.config import get_settings

log = logging.getLogger(__name__)

LANGS = ["en-IN", "hi-IN", "ta-IN", "te-IN", "mr-IN", "bn-IN", "gu-IN", "kn-IN", "ml-IN", "pa-IN"]
_FORMATS = {"ogg": "ogg", "opus": "ogg", "mpeg": "mp3", "mp3": "mp3", "mp4": "mp4", "m4a": "mp4", "x-m4a": "mp4",
            "aac": "mp4", "wav": "wav", "x-wav": "wav", "webm": "webm", "amr": "amr", "flac": "flac"}
POLLY_LANGS = {"hi-IN", "en-IN"}
_POLL_SECONDS, _TIMEOUT_SECONDS = 0.8, 60


@lru_cache
def _client(service: str, region: str):
    cfg = Config(retries={"mode": "adaptive", "max_attempts": 3}, read_timeout=60, connect_timeout=5)
    return boto3.client(service, region_name=region, config=cfg)


def _media_format(mime: str) -> str:
    sub = (mime or "").split(";")[0].strip().lower().split("/")[-1]
    if sub not in _FORMATS:
        raise RuntimeError(f"unsupported audio type for Transcribe: {mime}")
    return _FORMATS[sub]


def _transcribe_sync(audio: bytes, mime: str) -> tuple[str, str | None]:
    s = get_settings()
    if not s.s3_bucket:
        raise RuntimeError("S3_BUCKET not set; Transcribe needs it")
    fmt = _media_format(mime)
    uid = uuid.uuid4().hex
    bucket, in_key, out_key, job = s.s3_bucket, f"transcribe/{uid}.{fmt}", f"transcribe/{uid}.json", f"jf-{uid}"
    s3, tr = _client("s3", s.aws_region), _client("transcribe", s.aws_region)
    try:
        s3.put_object(Bucket=bucket, Key=in_key, Body=audio)
        args = dict(TranscriptionJobName=job, Media={"MediaFileUri": f"s3://{bucket}/{in_key}"}, MediaFormat=fmt,
                    IdentifyLanguage=True, OutputBucketName=bucket, OutputKey=out_key)
        try:
            tr.start_transcription_job(LanguageOptions=LANGS, **args)
        except ClientError as e:
            if "LanguageOptions" not in str(e):
                raise
            tr.start_transcription_job(LanguageOptions=LANGS[:5], **args)
        deadline = time.monotonic() + _TIMEOUT_SECONDS
        while True:
            j = tr.get_transcription_job(TranscriptionJobName=job)["TranscriptionJob"]
            status = j["TranscriptionJobStatus"]
            if status == "COMPLETED":
                break
            if status == "FAILED":
                raise RuntimeError(f"transcription failed: {j.get('FailureReason', '')}")
            if time.monotonic() > deadline:
                raise TimeoutError("transcription timed out")
            time.sleep(_POLL_SECONDS)
        doc = json.loads(s3.get_object(Bucket=bucket, Key=out_key)["Body"].read())
        text = doc["results"]["transcripts"][0]["transcript"].strip()
        return text, j.get("LanguageCode")
    finally:
        for fn in (lambda: tr.delete_transcription_job(TranscriptionJobName=job),
                   lambda: s3.delete_object(Bucket=bucket, Key=in_key),
                   lambda: s3.delete_object(Bucket=bucket, Key=out_key)):
            try:
                fn()
            except Exception:
                pass


async def speech_to_text(audio: bytes, mime: str) -> tuple[str, str | None]:
    return await asyncio.to_thread(_transcribe_sync, audio, mime)


def _clean(text: str) -> str:
    """Drop WhatsApp formatting markers and emoji so Polly doesn't read them out."""
    text = re.sub(r"[*_~`]", "", text)
    text = re.sub(r"[\U00010000-\U0010ffff☀-➿️‍]", "", text)
    return re.sub(r"\s+", " ", text).strip()[:2900]


def _polly_sync(text: str, language: str) -> bytes:
    s = get_settings()
    voice = s.polly_voice_hi if language == "hi-IN" else s.polly_voice_en
    resp = _client("polly", s.aws_region).synthesize_speech(
        Engine="neural", VoiceId=voice, LanguageCode=language, OutputFormat="mp3", Text=text)
    return resp["AudioStream"].read()


async def text_to_speech(text: str, language: str) -> bytes | None:
    """OGG/Opus bytes, or None when Polly has no neural Indian voice for the language."""
    if language not in POLLY_LANGS:
        return None
    text = _clean(text)
    if not text:
        return None
    mp3 = await asyncio.to_thread(_polly_sync, text, language)
    return await _to_ogg_opus(mp3)
