"""Case + live-link storage. DynamoDB/S3 on AWS, in-memory locally."""

from __future__ import annotations

import asyncio
import secrets
import time
import uuid
from functools import lru_cache

from app.agent.case import Case
from app.agent.memory import UserProfile
from app.config import get_settings


def _safe(chat_id: str) -> str:
    """S3-friendly key segment: 'wa:default:9198xxxx@c.us' -> 'wa_default_9198xxxx_c.us'."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in chat_id)


class MemoryStore:
    def __init__(self) -> None:
        self._cases: dict[str, dict] = {}
        self._tokens: dict[str, tuple[str, float]] = {}
        self._media: dict[str, bytes] = {}
        self._kv: dict[str, str] = {}
        self._profiles: dict[str, str] = {}

    async def kv_get(self, key: str) -> str | None:
        return self._kv.get(key)

    async def kv_put(self, key: str, value: str) -> None:
        self._kv[key] = value

    async def kv_delete(self, key: str) -> None:
        self._kv.pop(key, None)

    async def get_case(self, chat_id: str) -> Case:
        raw = self._cases.get(chat_id)
        return Case.model_validate(raw) if raw else Case(chat_id=chat_id)

    async def save_case(self, case: Case) -> None:
        case.updated_at = time.time()
        self._cases[case.chat_id] = case.model_dump(mode="json")

    async def delete_case(self, chat_id: str) -> None:
        self._cases.pop(chat_id, None)

    async def get_profile(self, chat_id: str) -> UserProfile:
        raw = self._profiles.get(chat_id)
        return UserProfile.model_validate_json(raw) if raw else UserProfile(chat_id=chat_id)

    async def save_profile(self, profile: UserProfile) -> None:
        self._profiles[profile.chat_id] = profile.model_dump_json()

    async def create_live_token(self, chat_id: str, ttl_s: int) -> str:
        token = secrets.token_urlsafe(16)
        self._tokens[token] = (chat_id, time.time() + ttl_s)
        return token

    async def resolve_live_token(self, token: str) -> str | None:
        item = self._tokens.get(token)
        if not item or item[1] < time.time():
            return None
        return item[0]

    async def put_media(self, chat_id: str, data: bytes, mime: str, ext: str = "") -> str:
        key = f"media/{_safe(chat_id)}/{uuid.uuid4().hex}{ext}"
        self._media[key] = data
        return key

    async def get_media(self, key: str) -> bytes | None:
        return self._media.get(key)

    async def media_url(self, key: str, ttl_s: int = 7 * 86400) -> str | None:
        """Shareable download link (S3 presigned URL). None when media isn't on S3."""
        return None


class AwsStore(MemoryStore):
    """DynamoDB single table (pk) + S3 media. boto3 is sync, so calls run in a thread."""

    def __init__(self, table: str, bucket: str, region: str) -> None:
        super().__init__()
        import boto3

        self._table = boto3.resource("dynamodb", region_name=region).Table(table)
        self._s3 = boto3.client("s3", region_name=region) if bucket else None
        self._bucket = bucket

    async def kv_get(self, key: str) -> str | None:
        res = await asyncio.to_thread(self._table.get_item, Key={"pk": f"kv#{key}"})
        item = res.get("Item")
        return item["value"] if item else None

    async def kv_put(self, key: str, value: str) -> None:
        await asyncio.to_thread(self._table.put_item, Item={"pk": f"kv#{key}", "value": value})

    async def kv_delete(self, key: str) -> None:
        await asyncio.to_thread(self._table.delete_item, Key={"pk": f"kv#{key}"})

    async def get_case(self, chat_id: str) -> Case:
        res = await asyncio.to_thread(self._table.get_item, Key={"pk": f"case#{chat_id}"})
        item = res.get("Item")
        return Case.model_validate_json(item["data"]) if item else Case(chat_id=chat_id)

    async def save_case(self, case: Case) -> None:
        case.updated_at = time.time()
        await asyncio.to_thread(
            self._table.put_item,
            Item={"pk": f"case#{case.chat_id}", "data": case.model_dump_json(), "ttl": int(time.time()) + 30 * 86400},
        )

    async def delete_case(self, chat_id: str) -> None:
        await asyncio.to_thread(self._table.delete_item, Key={"pk": f"case#{chat_id}"})

    async def get_profile(self, chat_id: str) -> UserProfile:
        res = await asyncio.to_thread(self._table.get_item, Key={"pk": f"user#{chat_id}"})
        item = res.get("Item")
        return UserProfile.model_validate_json(item["data"]) if item else UserProfile(chat_id=chat_id)

    async def save_profile(self, profile: UserProfile) -> None:
        # No TTL: the profile is the user's memory with us (cases expire after 30 days, this does not).
        await asyncio.to_thread(
            self._table.put_item, Item={"pk": f"user#{profile.chat_id}", "data": profile.model_dump_json()}
        )

    async def create_live_token(self, chat_id: str, ttl_s: int) -> str:
        token = secrets.token_urlsafe(16)
        await asyncio.to_thread(
            self._table.put_item,
            Item={"pk": f"live#{token}", "chat_id": chat_id, "ttl": int(time.time()) + ttl_s},
        )
        return token

    async def resolve_live_token(self, token: str) -> str | None:
        res = await asyncio.to_thread(self._table.get_item, Key={"pk": f"live#{token}"})
        item = res.get("Item")
        if not item or int(item["ttl"]) < time.time():
            return None
        return item["chat_id"]

    async def put_media(self, chat_id: str, data: bytes, mime: str, ext: str = "") -> str:
        if not self._s3:
            return await super().put_media(chat_id, data, mime, ext)
        key = f"media/{_safe(chat_id)}/{uuid.uuid4().hex}{ext}"
        await asyncio.to_thread(self._s3.put_object, Bucket=self._bucket, Key=key, Body=data, ContentType=mime)
        return key

    async def get_media(self, key: str) -> bytes | None:
        if not self._s3 or key in self._media:
            return await super().get_media(key)
        try:
            res = await asyncio.to_thread(self._s3.get_object, Bucket=self._bucket, Key=key)
            return await asyncio.to_thread(res["Body"].read)
        except Exception:
            return None

    async def media_url(self, key: str, ttl_s: int = 7 * 86400) -> str | None:
        if not self._s3:
            return None
        return await asyncio.to_thread(
            self._s3.generate_presigned_url, "get_object",
            Params={"Bucket": self._bucket, "Key": key}, ExpiresIn=min(ttl_s, 7 * 86400),
        )


@lru_cache
def get_store() -> MemoryStore:
    s = get_settings()
    if s.dynamodb_table:
        return AwsStore(s.dynamodb_table, s.s3_bucket, s.aws_region)
    return MemoryStore()
