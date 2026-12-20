"""ffmpeg helpers for video messages: normalise for the LLM, grab a keyframe, split out the soundtrack.

Input goes through a temp file (mp4 keeps its index at the end and often can't be read from a pipe).
Every helper raises RuntimeError when ffmpeg/ffprobe fails; callers decide how to degrade.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from contextlib import contextmanager

from app.config import get_settings

MAX_INLINE_BYTES = 20_000_000          # Gemini's inline limit; Bedrock allows ~25 MB
_KEEP = {"video/mp4": "mp4", "video/quicktime": "mov", "video/webm": "webm",
         "video/x-matroska": "mkv", "video/3gpp": "3gp"}


@contextmanager
def _tmp(data: bytes, suffix: str = ".mp4"):
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        yield path
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


async def _run(*args: str, stdout: bool = True) -> bytes:
    try:
        proc = await asyncio.create_subprocess_exec(
            *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await asyncio.wait_for(proc.communicate(), 120)
    except (OSError, asyncio.TimeoutError) as e:
        raise RuntimeError(f"{args[0]} failed: {e}") from e
    if proc.returncode != 0:
        raise RuntimeError(f"{args[0]} failed: {err.decode(errors='ignore')[:200]}")
    return out


async def _duration(path: str) -> float:
    out = await _run("ffprobe", "-v", "error", "-show_entries", "format=duration",
                     "-of", "default=nw=1:nk=1", path)
    return float(out.decode().strip())


async def normalize_video(data: bytes, mime: str) -> tuple[bytes, str]:
    """Keep small, short clips in a Bedrock-friendly container; otherwise re-encode to 720p H.264 MP4."""
    max_s = get_settings().video_max_seconds
    mime = (mime or "").split(";")[0].strip().lower()
    with _tmp(data, "." + _KEEP.get(mime, "bin")) as src:
        if mime in _KEEP and len(data) <= MAX_INLINE_BYTES:
            try:
                if await _duration(src) <= max_s + 0.5:
                    return data, mime
            except (RuntimeError, ValueError):
                pass  # can't probe -> re-encode
        with _tmp(b"", ".mp4") as dst:
            await _run(
                "ffmpeg", "-y", "-loglevel", "error", "-i", src, "-t", str(max_s),
                "-vf", "scale='min(1280,iw)':'min(720,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "30", "-pix_fmt", "yuv420p",
                "-an", "-movflags", "+faststart", "-f", "mp4", dst)
            with open(dst, "rb") as f:
                return f.read(), "video/mp4"


async def extract_frame(data: bytes) -> bytes:
    """One JPEG keyframe from the middle of the clip (~1 s in for very short ones)."""
    with _tmp(data) as src:
        try:
            dur = await _duration(src)
            at = 1.0 if dur < 2 else dur / 2
        except (RuntimeError, ValueError):
            at = 1.0
        out = await _frame_at(src, at)
        if not out and at:  # seek past the end -> first frame
            out = await _frame_at(src, 0.0)
    if not out:
        raise RuntimeError("ffmpeg produced no frame")
    return out


async def extract_frames(data: bytes, n: int = 4) -> list[bytes]:
    """n JPEG frames evenly spaced through the clip (centres of n equal slices), in time order."""
    with _tmp(data) as src:
        try:
            dur = await _duration(src)
        except (RuntimeError, ValueError):
            dur = 0.0
        frames: list[bytes] = []
        for i in range(n):
            at = dur * (i + 0.5) / n if dur > 0 else float(i)
            out = await _frame_at(src, at)
            if out:
                frames.append(out)
    if not frames:
        raise RuntimeError("ffmpeg produced no frames")
    return frames


async def _frame_at(path: str, at: float) -> bytes:
    return await _run("ffmpeg", "-loglevel", "error", "-ss", f"{at:.2f}", "-i", path, "-frames:v", "1",
                      "-vf", "scale='min(1280,iw)':-2", "-q:v", "3", "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1")


async def extract_audio(data: bytes) -> bytes | None:
    """OGG/Opus of the soundtrack, or None when the clip is silent / has no audio stream."""
    with _tmp(data) as src:
        try:
            out = await _run("ffmpeg", "-loglevel", "error", "-i", src, "-vn", "-map", "0:a:0?",
                             "-c:a", "libopus", "-b:a", "24k", "-f", "ogg", "pipe:1")
        except RuntimeError as e:
            if "does not contain any stream" in str(e):  # no audio track: ffmpeg refuses an empty output
                return None
            raise
    return out if len(out) > 200 else None
