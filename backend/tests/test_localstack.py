"""Integration tests against LocalStack. Skipped unless it answers /_localstack/health."""
import asyncio
import time
import urllib.request
import uuid

import pytest

pytestmark = pytest.mark.localstack

import os

ENDPOINT = os.environ.get("LOCALSTACK_ENDPOINT", "http://localhost:4566")
REGION = "ap-southeast-2"
TABLE = "jugaad_fixer"
BUCKET = "jugaad-fixer"


def _up() -> bool:
    try:
        with urllib.request.urlopen(f"{ENDPOINT}/_localstack/health", timeout=1) as r:
            return r.status == 200
    except Exception:
        return False


if not _up():
    pytest.skip(f"LocalStack not reachable at {ENDPOINT}", allow_module_level=True)

boto3 = pytest.importorskip("boto3")


@pytest.fixture
def store(monkeypatch):
    monkeypatch.setenv("AWS_ENDPOINT_URL", ENDPOINT)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_REGION", REGION)
    monkeypatch.setenv("AWS_DEFAULT_REGION", REGION)
    ddb = boto3.client("dynamodb", region_name=REGION)
    if TABLE not in ddb.list_tables()["TableNames"]:
        ddb.create_table(
            TableName=TABLE,
            AttributeDefinitions=[{"AttributeName": "pk", "AttributeType": "S"}],
            KeySchema=[{"AttributeName": "pk", "KeyType": "HASH"}],
            BillingMode="PAY_PER_REQUEST",
        )
        ddb.get_waiter("table_exists").wait(TableName=TABLE)
    s3 = boto3.client("s3", region_name=REGION)
    if BUCKET not in [b["Name"] for b in s3.list_buckets()["Buckets"]]:
        s3.create_bucket(Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": REGION})
    from app import store as store_mod

    store_mod.get_store.cache_clear()
    yield store_mod.AwsStore(TABLE, BUCKET, REGION)
    store_mod.get_store.cache_clear()


def run(coro):
    return asyncio.run(coro)


def test_case_roundtrip(store):
    from app.agent.case import Case

    cid = f"t:{uuid.uuid4().hex[:8]}"
    case = Case(chat_id=cid)
    run(store.save_case(case))
    assert run(store.get_case(cid)).chat_id == cid
    run(store.delete_case(cid))
    raw = boto3.resource("dynamodb", region_name=REGION).Table(TABLE).get_item(Key={"pk": f"case#{cid}"})
    assert "Item" not in raw


def test_profile_roundtrip(store):
    from app.agent.memory import UserProfile

    cid = f"t:{uuid.uuid4().hex[:8]}"
    run(store.save_profile(UserProfile(chat_id=cid)))
    assert run(store.get_profile(cid)).chat_id == cid


def test_kv(store):
    k = f"k{uuid.uuid4().hex[:8]}"
    assert run(store.kv_get(k)) is None
    run(store.kv_put(k, "v"))
    assert run(store.kv_get(k)) == "v"
    run(store.kv_delete(k))
    assert run(store.kv_get(k)) is None


def test_live_token(store):
    tok = run(store.create_live_token("t:live", 60))
    assert run(store.resolve_live_token(tok)) == "t:live"
    assert run(store.resolve_live_token("nope")) is None


def test_media_and_url(store):
    data = b"jugaad-bytes-" + uuid.uuid4().hex.encode()
    key = run(store.put_media("t:media", data, "image/jpeg", ".jpg"))
    assert run(store.get_media(key)) == data
    url = run(store.media_url(key, 60))
    assert url
    with urllib.request.urlopen(url, timeout=5) as r:
        assert r.read() == data


def test_ttl_attribute(store):
    ddb = boto3.client("dynamodb", region_name=REGION)
    ddb.update_time_to_live(
        TableName=TABLE, TimeToLiveSpecification={"Enabled": True, "AttributeName": "ttl"}
    )
    tok = run(store.create_live_token("t:ttl", 120))
    item = boto3.resource("dynamodb", region_name=REGION).Table(TABLE).get_item(Key={"pk": f"live#{tok}"})["Item"]
    assert time.time() < int(item["ttl"]) <= time.time() + 121
    desc = ddb.describe_time_to_live(TableName=TABLE)["TimeToLiveDescription"]
    assert desc["AttributeName"] == "ttl"
    assert desc["TimeToLiveStatus"] in ("ENABLED", "ENABLING")
