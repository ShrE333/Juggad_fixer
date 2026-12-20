"""Strict-gate state: live chat sessions, webhook de-dup, flood guard, translation cache.

Everything goes through the small subset of the redis-py asyncio API in `MemoryRedis`, so the real
Redis (settings.redis_url) and the in-memory fallback run the exact same code. If Redis is
configured but unreachable we warn, use memory, and retry the connection every RETRY_S.

Redis keys:
  jf:sess:{chat}            session alive (EX = session timeout)
  jf:sess:z                 sorted set chat -> last activity (the sweeper's index)
  jf:seen:{message id}      webhook de-dup (SET NX EX 86400)
  jf:flood:{chat}:{minute}  per-minute message counter (INCR + EXPIRE)
  jf:l10n:{lang}:{sha1}     cached translation (30 days)
  jf:poll:{poll id}         poll we sent -> {chat, options} (7 days; see channels.waha)
  jf:vote:{poll}:{voter}:{label hash}  poll vote de-dup
"""

from __future__ import annotations

import json
import logging
import time

from app.config import get_settings

log = logging.getLogger(__name__)

RETRY_S = 60
SEEN_TTL_S = 86400
L10N_TTL_S = 30 * 86400
ZKEY = "jf:sess:z"


def _now() -> float:
    return time.time()


class MemoryRedis:
    """The few async redis commands we use, in process memory (with TTLs). Also the test fake."""

    def __init__(self) -> None:
        self._kv: dict[str, tuple[str, float | None]] = {}   # key -> (value, expires_at)
        self._z: dict[str, dict[str, float]] = {}

    def _live(self, key: str) -> str | None:
        item = self._kv.get(key)
        if item is None:
            return None
        if item[1] is not None and item[1] <= _now():
            del self._kv[key]
            return None
        return item[0]

    def keys(self) -> list[str]:
        return [k for k in list(self._kv) if self._live(k) is not None] + [k for k, v in self._z.items() if v]

    async def ping(self) -> bool:
        return True

    async def get(self, key: str) -> str | None:
        return self._live(key)

    async def set(self, key: str, value, ex: int | None = None, nx: bool = False) -> bool | None:
        if nx and self._live(key) is not None:
            return None
        self._kv[key] = (str(value), _now() + ex if ex else None)
        if len(self._kv) > 20000:   # keep memory bounded: drop expired entries
            for k in list(self._kv):
                self._live(k)
        return True

    async def exists(self, key: str) -> int:
        return int(self._live(key) is not None)

    async def delete(self, *keys: str) -> int:
        n = 0
        for k in keys:
            n += int(self._live(k) is not None)
            self._kv.pop(k, None)
        return n

    async def incr(self, key: str) -> int:
        n = int(self._live(key) or 0) + 1
        exp = self._kv[key][1] if key in self._kv else None
        self._kv[key] = (str(n), exp)
        return n

    async def expire(self, key: str, seconds: int) -> bool:
        if self._live(key) is None:
            return False
        self._kv[key] = (self._kv[key][0], _now() + seconds)
        return True

    async def zadd(self, key: str, mapping: dict[str, float]) -> int:
        z = self._z.setdefault(key, {})
        added = sum(1 for m in mapping if m not in z)
        z.update({m: float(s) for m, s in mapping.items()})
        return added

    async def zrem(self, key: str, *members: str) -> int:
        z = self._z.get(key, {})
        return sum(1 for m in members if z.pop(m, None) is not None)

    async def zscore(self, key: str, member: str) -> float | None:
        return self._z.get(key, {}).get(member)

    async def zrangebyscore(self, key: str, lo, hi) -> list[str]:
        lo_f, hi_f = float(lo), float(hi)   # "-inf" / "+inf" parse as floats
        return [m for m, s in sorted(self._z.get(key, {}).items(), key=lambda kv: kv[1]) if lo_f <= s <= hi_f]


class Sessions:
    def __init__(self, redis_url: str | None = None, client=None) -> None:
        self._url = redis_url            # None = read settings.redis_url on use
        self._real = client              # an injected / connected redis client
        self._mem = MemoryRedis()
        self._retry_at = 0.0

    # ------------------------------------------------------------ backend
    @property
    def configured(self) -> bool:
        return bool(self._real is not None or (get_settings().redis_url if self._url is None else self._url))

    @property
    def connected(self) -> bool:
        return self._real is not None

    async def _client(self):
        if self._real is not None:
            return self._real
        url = get_settings().redis_url if self._url is None else self._url
        if not url or _now() < self._retry_at:
            return self._mem
        try:
            import redis.asyncio as aioredis

            c = aioredis.from_url(url, decode_responses=True, socket_connect_timeout=2, socket_timeout=3)
            await c.ping()
            self._real = c
            log.info("Redis connected")
            return c
        except Exception as e:
            self._fail(e)
            return self._mem

    def _fail(self, e: Exception) -> None:
        log.warning("Redis unavailable (%s) - using in-memory state, retrying in %ss", type(e).__name__, RETRY_S)
        self._real, self._retry_at = None, _now() + RETRY_S

    async def _do(self, op: str, *a, **kw):
        c = await self._client()
        try:
            return await getattr(c, op)(*a, **kw)
        except Exception as e:
            if c is self._mem:
                raise
            self._fail(e)
            return await getattr(self._mem, op)(*a, **kw)

    @staticmethod
    def timeout_s() -> int:
        return max(int(get_settings().session_timeout_minutes * 60), 1)

    # ------------------------------------------------------------ sessions
    async def start(self, chat: str, now: float | None = None) -> None:
        now = now or _now()
        await self._do("set", f"jf:sess:{chat}", now, ex=self.timeout_s())
        await self._do("zadd", ZKEY, {chat: now})

    async def is_active(self, chat: str) -> bool:
        return bool(await self._do("exists", f"jf:sess:{chat}"))

    async def touch(self, chat: str, now: float | None = None) -> bool:
        """Refresh an existing session (never revives an ended one)."""
        if not await self.is_active(chat):
            return False
        await self.start(chat, now)
        return True

    async def end(self, chat: str, reason: str = "") -> bool:
        """End a session. True only for the caller that actually removed it (so a notice is sent once)."""
        d = await self._do("delete", f"jf:sess:{chat}")
        z = await self._do("zrem", ZKEY, chat)
        if d or z:
            log.info("session ended (%s)", reason or "-")
        return bool(d or z)

    async def expired(self, now: float | None = None) -> list[str]:
        return list(await self._do("zrangebyscore", ZKEY, "-inf", (now or _now()) - self.timeout_s()))

    async def is_expired(self, chat: str, now: float | None = None) -> bool:
        score = await self._do("zscore", ZKEY, chat)
        return score is not None and score <= (now or _now()) - self.timeout_s()

    async def active_count(self) -> int:
        return len(await self._do("zrangebyscore", ZKEY, _now() - self.timeout_s(), "+inf"))

    # ------------------------------------------------------------ webhook guards
    async def first_time(self, msg_id: str) -> bool:
        """False when this webhook message id was already seen (WAHA redelivers)."""
        return bool(await self._do("set", f"jf:seen:{msg_id}", "1", nx=True, ex=SEEN_TTL_S))

    async def flooding(self, chat: str, limit: int) -> bool:
        key = f"jf:flood:{chat}:{int(_now() // 60)}"
        n = await self._do("incr", key)
        if n == 1:
            await self._do("expire", key, 120)
        return n > limit

    # ------------------------------------------------------------ cache
    async def cache_get(self, key: str) -> str | None:
        try:
            return await self._do("get", key)
        except Exception:
            return None

    async def cache_set(self, key: str, value: str, ttl_s: int = L10N_TTL_S) -> None:
        try:
            await self._do("set", key, value, ex=ttl_s)
        except Exception:
            log.warning("cache write failed")

    async def put_json(self, key: str, value, ttl_s: int = L10N_TTL_S) -> None:
        try:
            await self._do("set", key, json.dumps(value), ex=ttl_s)
        except Exception:
            log.warning("state write failed")

    async def get_json(self, key: str):
        raw = await self.cache_get(key)
        try:
            return json.loads(raw) if raw else None
        except ValueError:
            return None

    async def once(self, key: str, ttl_s: int = SEEN_TTL_S) -> bool:
        """True the first time `key` is seen (SET NX), False afterwards."""
        return bool(await self._do("set", key, "1", nx=True, ex=ttl_s))

    # ------------------------------------------------------------ diagnostics
    async def diag(self) -> dict:
        if self.configured:
            await self._client()   # gives a down Redis its periodic retry
        return {"configured": self.configured, "connected": self.connected, "active_sessions": await self.active_count()}
