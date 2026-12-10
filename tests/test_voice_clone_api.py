import asyncio
import hashlib
from contextlib import asynccontextmanager
from uuid import uuid4

import httpx
import pytest

from dispatcher.app import create_app
from dispatcher.config import Settings
from dispatcher.voice_storage import ReferenceMismatch, ReferenceMissing
from shared.voices import CLONE_ID, PRESETS


VOICES = "/api/tts/voices"
API_KEY = "local-general-playback"
ADMIN_KEY = "local-admin"
OTHER_API_KEY = "local-other-playback"
OTHER_ADMIN_KEY = "local-other-admin"
SYNTHETIC_SHA = hashlib.sha256(b"synthetic placeholder").hexdigest()


def auth(token):
    return {"Authorization": f"Bearer {token}"}


def metadata(**changes):
    return {
        "name": "Synthetic reference", "size_bytes": 12_000, "content_type": "audio/wav",
        "sha256": SYNTHETIC_SHA, "consent_confirmed": True, "denoise": True,
        **changes,
    }


def settings_for(redis_url, **changes):
    return Settings(**{
        "redis_url": redis_url, "namespace": f"clone-test-{uuid4().hex}",
        "api_key": API_KEY, "voice_clone_enabled": True,
        "voice_clone_admin_secret": ADMIN_KEY, "bucket": "test-voice-bucket",
        **changes,
    })


async def init_voice(client, *, token=ADMIN_KEY, body=None, key=None):
    return await client.post(
        VOICES + "/clone", json=metadata() if body is None else body,
        headers={**auth(token), "Idempotency-Key": key or uuid4().hex},
    )


class MetadataStore:
    def __init__(self):
        self.objects = {}
        self.issued = {}

    async def presigned_upload(self, key, content_type, size, ttl):
        self.issued[key] = (size, content_type)
        return {"url": "http://127.0.0.1:1/test-voice-bucket", "fields": {"key": key}}

    async def head_reference(self, key, size, content_type):
        if key not in self.objects:
            raise ReferenceMissing()
        if self.objects[key] != (size, content_type):
            raise ReferenceMismatch()
        return "private-version", '"private-etag"'


@pytest.mark.asyncio
async def test_batch_voice_routes_share_registry_and_report_readiness(redis_url, monkeypatch):
    from redis.asyncio import Redis
    from universal.queue import NAMESPACE, encode

    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("UAI_AWS_ACCESS_KEY_ID", "test-batch")
    monkeypatch.setenv("UAI_AWS_SECRET_ACCESS_KEY", "test-batch-secret")
    monkeypatch.delenv("UAI_AWS_SESSION_TOKEN", raising=False)
    store = MetadataStore()
    settings = settings_for(redis_url, universal_video_enabled=True)
    async with running_clone_app(settings, store) as (_, client), Redis.from_url(redis_url) as redis:
        heartbeat = NAMESPACE + "heartbeat"
        await redis.delete(heartbeat)
        assert (await client.get("/v1/health/ready")).json()["status"] == "worker_offline"
        await redis.set(heartbeat, encode({"configured": ["ocr", "stt", "tts", "voice_clone"],
                                           "warm": ["ocr"], "loading": ["stt"]}), ex=10)
        try:
            ready = (await client.get("/v1/health/ready")).json()
            assert ready["status"] == "ok"
            assert [ready["capabilities"][kind]["state"] for kind in ("ocr", "stt", "tts", "voice_clone")] == [
                "warm", "loading", "cold", "cold",
            ]
            headers = {**auth(ADMIN_KEY), "Idempotency-Key": "batch-enrollment"}
            endpoint = "/v1/voices/clone"
            denied = await client.post(endpoint, json=metadata(), headers={**headers, **auth(API_KEY)})
            assert denied.status_code == 403
            created = await client.post(endpoint, json=metadata(), headers=headers)
            assert created.status_code == 201, created.text
            voice_id = created.json()["id"]
            assert (await init_voice(client, key="batch-enrollment")).json()["id"] == voice_id
            reference = next(iter(store.issued))
            store.objects[reference] = store.issued[reference]
            assert (await client.post(f"/v1/voices/{voice_id}/complete", headers=headers)).status_code == 202
            assert (await client.get(f"/v1/voices/{voice_id}", headers=headers)).json()["status"] == "queued"
        finally:
            await redis.delete(heartbeat)


@asynccontextmanager
async def running_clone_app(settings, voice_storage=None, signer=None):
    async def unexpected_sign(key):
        pytest.fail("The request unexpectedly reached the media signer")

    app = create_app(settings, voice_storage=voice_storage, signer=signer or unexpected_sign)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1",
        ) as client:
            yield app, client


@pytest.mark.asyncio
async def test_management_auth_metadata_validation_and_reserved_slug(redis_url):
    store = MetadataStore()
    async with running_clone_app(settings_for(redis_url), store) as (_, client):
        assert (await init_voice(client, token="")).status_code == 401
        assert (await init_voice(client, token=API_KEY)).status_code == 403
        assert (await init_voice(client, token="unknown")).status_code in {401, 403}
        assert (await client.post(VOICES + "/clone", json=metadata(), headers=auth(ADMIN_KEY))).status_code == 400
        binary = await client.post(VOICES + "/clone", content=b"audio payload", headers={
            **auth(ADMIN_KEY), "Idempotency-Key": "binary", "Content-Type": "audio/wav",
        })
        assert binary.status_code == 400
        for body, status in (
            (metadata(consent_confirmed=False), 400),
            (metadata(consent_confirmed="yes"), 400),
            (metadata(sha256="F" * 64), 400),
            (metadata(size_bytes=True), 400),
            (metadata(size_bytes=0), 400),
            (metadata(size_bytes=10 * 1024 * 1024 + 1), 413),
            (metadata(content_type="video/mp4"), 415),
            (metadata(name="   "), 400),
            (metadata(tenant="foreign"), 400),
            (metadata(reference_url="http://127.0.0.1:1/reference"), 400),
        ):
            assert (await init_voice(client, body=body)).status_code == status
        assert not store.issued

        # Display names do not create aliases or overwrite the built-in catalog.
        created = await init_voice(client, body=metadata(name=PRESETS["adam"]))
        assert created.status_code == 201
        doc = created.json()
        assert CLONE_ID.fullmatch(doc["id"])
        assert doc["id"] == doc["slug"] and doc["status"] == "upload_pending"
        assert doc["upload"]["method"] == "POST" and 0 < doc["upload"]["expires_in"] <= 300
        listing = await client.get(VOICES, headers=auth(API_KEY))
        assert {entry["slug"]: entry["name"] for entry in listing.json()["voices"]} == PRESETS

        for voice in ("clone-bad-id", f"clone-{uuid4()}"):
            reply = await client.get("/api/tts", params={"text": "cue", "v": voice}, headers=auth(API_KEY))
            assert reply.status_code == 404
        ambiguous = await client.get("/api/tts", params=[("text", "cue"), ("v", "f"), ("v", doc["id"])],
                                     headers=auth(API_KEY))
        assert ambiguous.status_code == 404
        reply = await client.get("/api/tts", params={"text": "cue", "v": doc["id"]}, headers=auth(API_KEY))
        assert reply.status_code == 503
        assert int(reply.headers["Retry-After"]) > 0


@pytest.mark.asyncio
async def test_init_is_tenant_scoped_and_complete_is_atomic(redis_url):
    store = MetadataStore()
    settings = settings_for(redis_url, voice_tenant_keys=(("other", OTHER_API_KEY, OTHER_ADMIN_KEY),))
    async with running_clone_app(settings, store) as (app, client):
        duplicates = await asyncio.gather(*(init_voice(client, key="request-a") for _ in range(8)))
        assert all(response.status_code == 201 for response in duplicates)
        created = duplicates[0].json()
        voice_id = created["id"]
        assert {response.json()["id"] for response in duplicates} == {voice_id}
        assert len(store.issued) == 1
        assert (await init_voice(client, body=metadata(denoise=False), key="request-a")).status_code == 409
        other = await init_voice(client, token=OTHER_ADMIN_KEY, key="request-a")
        assert other.status_code == 201 and other.json()["id"] != voice_id

        voice_url = f"{VOICES}/{voice_id}"
        for method, path in (("GET", voice_url), ("POST", voice_url + "/complete"), ("DELETE", voice_url)):
            reply = await client.request(method, path, headers=auth(OTHER_ADMIN_KEY))
            assert reply.status_code == 404

        owner = auth(ADMIN_KEY)
        redis = app.state.queue.redis
        key = created["upload"]["fields"]["key"]
        streams_before = {k async for k in redis.scan_iter(match=f"{settings.namespace}:*", _type="stream")}
        assert (await client.post(voice_url + "/complete", headers=owner)).status_code == 409
        store.objects[key] = (1234, "audio/wav")
        assert (await client.post(voice_url + "/complete", headers=owner)).status_code == 409
        pending = (await client.get(voice_url, headers=owner)).json()
        assert pending["status"] == "upload_pending"
        store.objects[key] = store.issued[key]
        results = await asyncio.gather(*(client.post(voice_url + "/complete", headers=owner) for _ in range(12)))
        assert all((reply.status_code, reply.json()["status"]) == (202, "queued") for reply in results)
        assert all(int(reply.headers["Retry-After"]) > 0 for reply in results)
        streams = {k async for k in redis.scan_iter(match=f"{settings.namespace}:*", _type="stream")}
        enrollment, = streams - streams_before
        _, payload = (await redis.xrange(enrollment))[0]
        assert await redis.xlen(enrollment) == 1
        assert key not in repr(payload) and SYNTHETIC_SHA not in repr(payload)
        assert await redis.xlen(app.state.queue.stream) == 0

        status = (await client.get(voice_url, headers=owner)).json()
        assert status["status"] == "queued" and status["id"] == voice_id
        assert not {"upload", "reference", "reference_key", "profile_key", "reference_sha256",
                    "version_id", "etag", "consent_confirmed", "tenant"}.intersection(status)
        assert key not in repr(status) and SYNTHETIC_SHA not in repr(status)
        assert (await client.get("/api/tts", params={"text": "cue", "v": voice_id},
                                 headers=auth(OTHER_API_KEY))).status_code == 404
        for _ in range(2):
            assert (await client.delete(voice_url, headers=owner)).status_code == 204
        assert (await client.post(voice_url + "/complete", headers=owner)).status_code == 409
        assert (await client.get("/api/tts", params={"text": "cue", "v": voice_id},
                                 headers=auth(API_KEY))).status_code == 404


@pytest.mark.asyncio
async def test_clone_disable_keeps_playback_catalog_and_reserved_id_handling(redis_url):
    async with running_clone_app(settings_for(redis_url, voice_clone_enabled=False)) as (_, client):
        assert (await init_voice(client)).status_code == 404
        catalog = (await client.get(VOICES)).json()
        assert catalog["default"] == "f"
        assert {entry["slug"]: entry["name"] for entry in catalog["voices"]} == PRESETS
        playback = await client.get("/api/tts", headers=auth(API_KEY), params={"text": "cue", "v": f"clone-{uuid4()}"})
        assert playback.status_code == 404


@pytest.mark.asyncio
async def test_upload_window_expiry_and_resource_cap(redis_url):
    store = MetadataStore()
    settings = settings_for(
        redis_url, voice_resource_per_tenant_cap=1, voice_upload_ttl_seconds=1, voice_upload_window_seconds=1,
    )
    async with running_clone_app(settings, store) as (_, client):
        first = await init_voice(client, key="first")
        assert first.status_code == 201
        replay = await init_voice(client, key="first")
        assert replay.status_code == 201 and replay.json()["id"] == first.json()["id"]
        full = await init_voice(client, key="second")
        assert full.status_code == 429 and int(full.headers["Retry-After"]) > 0
        await asyncio.sleep(1.05)
        expired = await init_voice(client, key="first")
        assert expired.status_code == 201 and expired.json()["id"] == first.json()["id"]
        assert expired.json()["status"] == "expired" and "upload" not in expired.json()
        assert (await init_voice(client, key="second")).status_code == 201
