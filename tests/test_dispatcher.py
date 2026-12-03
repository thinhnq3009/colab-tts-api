import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
import shutil
import socket
import threading
from urllib.parse import quote
from uuid import uuid4

import httpx
import numpy as np
import pytest
from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff

from dispatcher.app import create_app
from dispatcher.config import Settings
from shared.queue import Queue
from shared.voices import PRESETS
from worker.config import WorkerSettings
from worker.service import Worker


pytestmark = pytest.mark.asyncio
API_KEY = "test-local-auth"
HEADERS = {"Authorization": f"Bearer {API_KEY}"}


class TestSigner:
    __test__ = False

    def __init__(self):
        self.keys = []

    async def __call__(self, key):
        self.keys.append(key)
        return f"http://127.0.0.1:1/test-bucket/{quote(key)}?signature=test-{len(self.keys)}"


@asynccontextmanager
async def running_app(redis_url, *, settings=None):
    settings = settings or Settings(redis_url=redis_url, namespace=f"test-{uuid4().hex}", api_key=API_KEY)
    signer = TestSigner()
    app = create_app(settings, signer=signer)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1",
                                     headers=HEADERS, follow_redirects=False) as client:
            yield app, client, signer


async def wait_until(predicate, seconds=3):
    async with asyncio.timeout(seconds):
        while not predicate():
            await asyncio.sleep(0.01)


async def test_validation_auth_and_unavailable_worker(redis_url):
    settings = Settings(redis_url=redis_url, namespace=f"test-{uuid4().hex}", api_key=API_KEY,
                        max_query_bytes=64, timeout_ms=2_000)
    async with running_app(redis_url, settings=settings) as (app, client, signer):
        catalog = await client.get("/api/tts/voices", headers={"Authorization": ""})
        assert catalog.status_code == 200
        assert {v["slug"]: v["name"] for v in catalog.json()["voices"]} == PRESETS
        for authorization in ("", "Bearer wrong", "Basic dGVzdA=="):
            reply = await client.get("/api/tts", params={"text": "cue"}, headers={"Authorization": authorization})
            assert reply.status_code == 401
            assert reply.headers["www-authenticate"] == "Bearer"
        missing = await client.get("/api/tts", params={"text": "\ufeff \t"})
        assert missing.status_code == 400
        assert missing.text == "Thiếu text"
        assert missing.headers["content-type"].startswith("text/plain")
        assert (await client.get("/api/tts", params={"text": "x" * 64})).status_code == 413
        for alias in ("en", "enm"):
            disabled = await client.get("/api/tts", params={"text": "cue", "v": alias})
            assert disabled.status_code == 503
            assert disabled.json() == {"error": "Voice unavailable"}
        assert await app.state.queue.redis.xlen(app.state.queue.stream) == 0
        assert not signer.keys
        assert (await client.get("/health/live")).status_code == 200
        ready = await client.get("/health/ready")
        assert ready.status_code == 200 and ready.json()["workers_available"] is False
        offline = await client.get("/api/tts", params={"text": "cue"})
        assert offline.status_code == 503


async def test_redis_unavailable_fails_within_playback_deadline():
    with socket.socket() as unavailable:
        unavailable.bind(("127.0.0.1", 0))
        url = f"redis://127.0.0.1:{unavailable.getsockname()[1]}/0"
        settings = Settings(redis_url=url, api_key=API_KEY, timeout_ms=800, redis_socket_timeout_ms=350)
        async with running_app(url, settings=settings) as (app, client, signer):
            async with asyncio.timeout(2):
                assert (await client.get("/api/tts", params={"text": "cue"})).status_code == 503
                assert (await client.get("/health/ready")).status_code == 503
            assert app.state.waiters == 0
            assert not app.state.notifications.jobs
            assert not signer.keys


@pytest.mark.parametrize(("global_cap", "tenant_cap", "queue_cap"), [(4, 4, 1), (1, 4, 8), (4, 1, 8)])
async def test_queue_and_waiter_saturation_return_429(redis_url, global_cap, tenant_cap, queue_cap):
    settings = Settings(redis_url=redis_url, namespace=f"test-{uuid4().hex}", api_key=API_KEY,
                        max_waiters=global_cap, max_tenant_waiters=tenant_cap, queue_cap=queue_cap, timeout_ms=2_000)
    async with running_app(redis_url, settings=settings) as (app, client, signer):
        queue = app.state.queue
        await queue.setup()
        await queue.heartbeat("local", 5_000)
        admitted = asyncio.create_task(client.get("/api/tts", params={"text": "admitted"}))
        try:
            await wait_until(lambda: bool(app.state.notifications.jobs))
            rejected = await client.get("/api/tts", params={"text": "unique"})
            assert rejected.status_code == 429
            assert rejected.headers["retry-after"] == "1"
            assert await queue.redis.xlen(queue.stream) == 1
            claim = await queue.claim("local", 1_000, 2, 10)
            assert await queue.finish(claim, "local/admitted.mp3", 30_000)
            assert (await admitted).status_code == 302
            assert not app.state.notifications.jobs
            assert app.state.waiters == 0
        finally:
            admitted.cancel()
            await asyncio.gather(admitted, return_exceptions=True)


async def test_timeout_detaches_waiter_and_expired_cue_skips_inference(redis_url):
    settings = Settings(redis_url=redis_url, namespace=f"test-{uuid4().hex}", api_key=API_KEY, timeout_ms=450)
    async with running_app(redis_url, settings=settings) as (app, client, signer):
        queue = app.state.queue
        await queue.setup()
        await queue.heartbeat("local", 5_000)
        expired = await client.get("/api/tts", params={"text": "short-lived cue"})
        assert expired.status_code == 504
        assert app.state.waiters == 0
        assert not app.state.notifications.jobs
        assert not signer.keys
        (_, fields), = await queue.redis.xrange(queue.stream)
        status = await queue.status(fields["job"])
        deadline = int(status["deadline"])
        async with asyncio.timeout(1):
            while True:
                seconds, micros = await queue.redis.time()
                if seconds * 1_000 + micros // 1_000 >= deadline:
                    break
                await asyncio.sleep(0.01)
        assert await queue.claim("local", 500, 2, 10) is None
        assert await queue.redis.xlen(queue.stream) == 0


async def test_socket_abort_detaches_one_waiter_keeps_shared_job(redis_url):
    async with running_app(redis_url) as (app, client, signer):
        queue = app.state.queue
        await queue.setup()
        await queue.heartbeat("local", 5_000)
        messages = asyncio.Queue()
        await messages.put({"type": "http.request", "body": b"", "more_body": False})
        sent = []

        async def send(message):
            sent.append(message)

        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "scheme": "http",
            "method": "GET", "path": "/api/tts", "root_path": "", "query_string": b"text=shared",
            "headers": [(b"authorization", HEADERS["Authorization"].encode("ascii"))],
            "client": ("127.0.0.1", 41000), "server": ("127.0.0.1", 80),
        }
        aborted = asyncio.create_task(app(scope, messages.get, send))
        connected = asyncio.create_task(client.get("/api/tts", params={"text": "shared"}))
        notifications = app.state.notifications
        try:
            await wait_until(lambda: any(group.count == 2 for group in notifications.jobs.values()))
            job_id, = notifications.jobs
            await messages.put({"type": "http.disconnect"})
            await asyncio.wait_for(aborted, timeout=1)
            assert sent[0]["status"] == 499
            assert notifications.jobs[job_id].count == 1
            assert app.state.waiters == 1
            assert not connected.done()
            claim = await queue.claim("local", 1_000, 2, 10)
            assert claim.job_id == job_id
            assert await queue.finish(claim, "local/shared.mp3", 30_000)
            assert (await connected).status_code == 302
            assert app.state.waiters == 0
            assert not notifications.jobs
            assert signer.keys == ["local/shared.mp3"]
        finally:
            for task in (aborted, connected):
                task.cancel()
            await asyncio.gather(aborted, connected, return_exceptions=True)


async def test_dispatcher_restart_rejoins_durable_job_then_returns_offline_hit(redis_url):
    settings = Settings(redis_url=redis_url, namespace=f"test-{uuid4().hex}", api_key=API_KEY)
    async with running_app(redis_url, settings=settings) as (app, client, signer):
        await app.state.queue.setup()
        await app.state.queue.heartbeat("local", 10_000)
        interrupted = asyncio.create_task(client.get("/api/tts", params={"text": "restart cue"}))
        try:
            await wait_until(lambda: bool(app.state.notifications.jobs))
            job_id, = app.state.notifications.jobs
        finally:
            interrupted.cancel()
            async with asyncio.timeout(1.5):
                await asyncio.gather(interrupted, return_exceptions=True)
        assert not app.state.notifications.jobs

    async with running_app(redis_url, settings=settings) as (app, client, signer):
        queue = app.state.queue
        restarted = asyncio.create_task(client.get("/api/tts", params={"text": "restart cue"}))
        try:
            await wait_until(lambda: bool(app.state.notifications.jobs))
            assert set(app.state.notifications.jobs) == {job_id}
            assert await queue.redis.xlen(queue.stream) == 1
            claim = await queue.claim("local", 2_000, 2, 10)
            assert claim.job_id == job_id
            assert await queue.finish(claim, "local/restart.mp3", 30_000)
            assert (await restarted).headers["x-tts-cache"] == "MISS"
            await queue.offline("local")
            assert not await queue.available()
            hit = await client.get("/api/tts", params={"text": "restart cue"})
            assert hit.status_code == 302 and hit.headers["x-tts-cache"] == "HIT"
            assert hit.content == b""
        finally:
            restarted.cancel()
            await asyncio.gather(restarted, return_exceptions=True)


async def test_worker_failure_returns_legacy_error(redis_url):
    async with running_app(redis_url) as (app, client, signer):
        queue = app.state.queue
        await queue.setup()
        await queue.heartbeat("local", 5_000)
        response = asyncio.create_task(client.get("/api/tts", params={"text": "failed cue"}))
        try:
            await wait_until(lambda: bool(app.state.notifications.jobs))
            claim = await queue.claim("local", 1_000, 2, 10)
            assert await queue.fail(claim, retry=False, max_attempts=2)
            failed = await response
            assert failed.status_code == 500
            assert failed.json() == {"error": "TTS failed"}
            assert not signer.keys
        finally:
            response.cancel()
            await asyncio.gather(response, return_exceptions=True)


async def test_twenty_http_waiters_share_one_worker_render_and_wait_for_upload(redis_url):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Install FFmpeg and FFprobe to run the worker media integration test")

    class ToneEngine:
        sample_rate = 24_000

        def __init__(self):
            self.calls = []

        def synthesize(self, text, voice):
            self.calls.append((text, voice))
            return 0.4 * np.sin(2 * np.pi * 440 * np.arange(self.sample_rate) / self.sample_rate)

    class DelayedStore:
        def put(self, path: Path, key: str):
            upload_started.set()
            if not release_upload.wait(4):
                raise TimeoutError("test did not release upload")
            uploads[key] = path.read_bytes()

    upload_started = threading.Event()
    release_upload = threading.Event()
    uploads = {}
    engine = ToneEngine()
    async with running_app(redis_url) as (app, client, signer):
        queue = app.state.queue
        settings = WorkerSettings(redis_url=redis_url, namespace=queue.namespace, bucket="test-bucket",
                                  heartbeat_ms=150, heartbeat_ttl_ms=1_000, lease_ms=600, block_ms=30)
        async with Redis.from_url(redis_url, decode_responses=True) as worker_redis:
            stop = asyncio.Event()
            worker = Worker(Queue(worker_redis, queue.namespace), settings, engine, DelayedStore())
            worker_task = asyncio.create_task(worker.run(stop))
            requests = []
            try:
                async with asyncio.timeout(3):
                    while not await queue.available():
                        assert not worker_task.done()
                        await asyncio.sleep(0.01)
                params = {"text": "Xin chào", "rate": "1.25", "v": "thuy-dung", "hype": "1"}
                requests = [asyncio.create_task(client.get("/api/tts", params=params)) for _ in range(20)]
                await wait_until(lambda: any(group.count == 20 for group in app.state.notifications.jobs.values()))
                await wait_until(upload_started.is_set)
                assert all(not request.done() for request in requests)
                assert not signer.keys
                job_id, = app.state.notifications.jobs
                running = await queue.status(job_id)
                assert running["state"] == "running"
                assert await queue.cached(running["digest"]) is None
                release_upload.set()
                responses = await asyncio.gather(*requests)
                assert len({response.headers["x-request-id"] for response in responses}) == 20
                for response in responses:
                    assert response.status_code == 302
                    assert response.headers["x-tts-cache"] == "MISS"
                    assert response.headers["cache-control"] == "no-store"
                    assert response.content == b""
                assert engine.calls == [("Xin chào", "Thùy Dung")]
                key, = uploads
                assert uploads[key].startswith(b"ID3")
                assert signer.keys == [key] * 20
                assert {"payload", "token", "lease"}.isdisjoint(await queue.status(job_id))
                assert await queue.cached(running["digest"]) == key
                assert not app.state.notifications.jobs
                assert app.state.waiters == 0
            finally:
                release_upload.set()
                for request in requests:
                    request.cancel()
                await asyncio.gather(*requests, return_exceptions=True)
                stop.set()
                await asyncio.wait_for(worker_task, 6)
            assert not await queue.available()
            hit = await client.get("/api/tts", params=params)
            assert hit.status_code == 302 and hit.headers["x-tts-cache"] == "HIT"
            assert hit.headers["location"] not in {response.headers["location"] for response in responses}
            assert signer.keys == [key] * 21


async def test_worker_and_subscriber_reconnect_after_redis_connections_drop(redis_url, monkeypatch, caplog):
    class Engine:
        sample_rate = 24_000

        def synthesize(self, text, voice):
            calls.append(text)
            return np.ones(24, dtype=np.float32)

    class Store:
        def put(self, path, key):
            first_upload_started.set()
            if not release_upload.wait(4):
                raise TimeoutError("test did not release upload")
            if len(calls) == 3:
                raise ValueError("synthetic-private-upload-detail")

    calls = []
    first_upload_started = threading.Event()
    release_upload = threading.Event()
    monkeypatch.setattr("worker.service.encode_mp3", lambda samples, rate, path, **settings: path.write_bytes(b"local"))
    settings = Settings(redis_url=redis_url, namespace=f"test-{uuid4().hex}", api_key=API_KEY,
                        subscriber_reconnect_ms=1_200, reconcile_ms=4_000)
    async with running_app(redis_url, settings=settings) as (app, client, signer):
        queue = app.state.queue
        worker_settings = WorkerSettings(redis_url=redis_url, namespace=queue.namespace, bucket="test-bucket",
                                         heartbeat_ms=70, heartbeat_ttl_ms=200, lease_ms=1_800, block_ms=30,
                                         redis_timeout_ms=150, reconnect_min_ms=50, reconnect_max_ms=150)
        worker_client = f"{queue.namespace}-worker"
        async with (
            Redis.from_url(redis_url, decode_responses=True) as admin,
            Redis.from_url(redis_url, client_name=worker_client, decode_responses=True, socket_timeout=0.15,
                           socket_connect_timeout=0.15, retry=Retry(NoBackoff(), 0)) as replica,
        ):
            stop = asyncio.Event()
            worker = Worker(Queue(replica, queue.namespace), worker_settings, Engine(), Store())
            worker_task = asyncio.create_task(worker.run(stop))
            pending = None
            try:
                async with asyncio.timeout(2):
                    while not await queue.available() or not (await admin.pubsub_numsub(queue.channel))[0][1]:
                        await asyncio.sleep(0.01)
                pending = asyncio.create_task(client.get("/api/tts", params={"text": "recover existing cue"}))
                await wait_until(first_upload_started.is_set)
                job_id, = app.state.notifications.jobs
                workers = {entry["id"] for entry in await admin.client_list() if entry["name"] == worker_client}
                assert workers
                for connection in workers:
                    assert await admin.client_kill_filter(_id=connection) == 1
                assert await admin.client_kill_filter(_type="pubsub") == 1
                assert await admin.client_pause(300, "ALL")
                release_upload.set()

                async with asyncio.timeout(1):
                    while (await queue.status(job_id))["state"] != "succeeded":
                        await asyncio.sleep(0.01)
                assert (await admin.pubsub_numsub(queue.channel))[0][1] == 0
                assert not pending.done()
                # Re-subscription should wake the waiter before its four-second reconcile.
                first = await asyncio.wait_for(pending, 2)
                assert first.status_code == 302 and first.headers["x-tts-cache"] == "MISS"
                assert (await admin.pubsub_numsub(queue.channel))[0][1] == 1
                assert await queue.available()
                new_workers = {entry["id"] for entry in await admin.client_list() if entry["name"] == worker_client}
                assert new_workers and new_workers.isdisjoint(workers)

                later = await client.get("/api/tts", params={"text": "new cue after reconnect"})
                assert later.status_code == 302
                assert calls == ["recover existing cue", "new cue after reconnect"]
                assert len(signer.keys) == 2
                failed = await client.get("/api/tts", params={"text": "synthetic-private-request"})
                assert failed.status_code == 500
                assert failed.json() == {"error": "TTS failed"}
                assert "task_error kind=ValueError" in caplog.text
                assert "synthetic-private" not in caplog.text
                assert len(signer.keys) == 2
            finally:
                release_upload.set()
                if pending is not None:
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)
                stop.set()
                await asyncio.wait_for(worker_task, 6)


async def test_two_live_worker_replicas_process_unique_cues_in_parallel(redis_url, monkeypatch):
    class Engine:
        sample_rate = 24_000

        def __init__(self):
            self.calls = []
            self.started = threading.Event()

        def synthesize(self, text, voice):
            self.calls.append(text)
            self.started.set()
            if not release_render.wait(4):
                raise TimeoutError("test did not release inference")
            return np.ones(24, dtype=np.float32)

    class Store:
        def put(self, path, key):
            assert path.read_bytes() == b"local"

    release_render = threading.Event()
    monkeypatch.setattr("worker.service.encode_mp3", lambda samples, rate, path, **settings: path.write_bytes(b"local"))
    async with running_app(redis_url) as (app, client, signer):
        queue = app.state.queue
        settings = WorkerSettings(redis_url=redis_url, namespace=queue.namespace, bucket="test-bucket",
                                  worker_id="replica-first", heartbeat_ms=150, heartbeat_ttl_ms=1_000,
                                  lease_ms=800, block_ms=30)
        async with (
            Redis.from_url(redis_url, decode_responses=True) as first,
            Redis.from_url(redis_url, decode_responses=True) as second,
        ):
            workers = [
                Worker(Queue(first, queue.namespace), settings, Engine(), Store()),
                Worker(Queue(second, queue.namespace), replace(settings, worker_id="replica-second"), Engine(), Store()),
            ]
            stop = asyncio.Event()
            replicas = [asyncio.create_task(worker.run(stop)) for worker in workers]
            requests = []
            try:
                async with asyncio.timeout(3):
                    while await queue.redis.zcard(f"{queue.namespace}:workers") < 2:
                        assert all(not replica.done() for replica in replicas)
                        await asyncio.sleep(0.01)
                texts = ["shared cue", "different cue", "shared cue"]
                requests = [asyncio.create_task(client.get("/api/tts", params={"text": text})) for text in texts]
                await wait_until(lambda: all(worker.engine.started.is_set() for worker in workers))
                await wait_until(lambda: sorted(group.count for group in app.state.notifications.jobs.values()) == [1, 2])
                assert sorted(worker.engine.calls for worker in workers) == [["different cue"], ["shared cue"]]
                assert all(not task.done() for task in requests)
                assert not signer.keys
                release_render.set()
                responses = await asyncio.gather(*requests)
                assert all(response.status_code == 302 and response.headers["x-tts-cache"] == "MISS"
                           for response in responses)
                assert sorted(signer.keys.count(key) for key in set(signer.keys)) == [1, 2]
                assert await queue.redis.xlen(queue.stream) == 0
                assert not app.state.notifications.jobs
            finally:
                release_render.set()
                for task in requests:
                    task.cancel()
                await asyncio.gather(*requests, return_exceptions=True)
                stop.set()
                await asyncio.wait_for(asyncio.gather(*replicas), 6)
