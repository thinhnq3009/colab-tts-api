import asyncio
import base64
import hashlib
import json
import os
import shutil
import threading
import wave
from contextlib import ExitStack, asynccontextmanager
from dataclasses import replace

import boto3
import httpx
import numpy as np
import pytest
from botocore.config import Config
from redis.asyncio import Redis

from dispatcher.app import create_app
from shared.queue import Queue
from shared.voices import attempt_prefix
from test_playback_browser import launch, ports, ready
from test_voice_clone_api import API_KEY, ADMIN_KEY, VOICES, auth, init_voice, metadata, settings_for
from test_voice_clone_worker import audio_samples, reference_profile, write_reference
from worker.config import WorkerSettings
from worker.profile_cache import profile_manifest, serialize_profile
from worker.service import Worker
from worker.storage import S3Store, UploadError


BUCKET = "cloning"
REGION = "us-east-1"


@pytest.fixture
def local_s3(monkeypatch, tmp_path):
    weed = os.environ.get("WEED_BIN") or shutil.which("weed")
    if not weed:
        pytest.skip("Set WEED_BIN to a SeaweedFS binary with the mini command")
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("Install FFmpeg and ffprobe for the clone integration tests")
    for variable in tuple(os.environ):
        if variable.startswith("AWS_"):
            monkeypatch.delenv(variable)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "local-cloning-access")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "local-cloning-secret")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    s3_port, master, filer, volume, *grpc = ports(8)
    endpoint = f"http://127.0.0.1:{s3_port}"
    client = boto3.session.Session().client(
        "s3", endpoint_url=endpoint, region_name=REGION,
        config=Config(connect_timeout=1, read_timeout=1, retries={"total_max_attempts": 1},
                      signature_version="s3v4", s3={"addressing_style": "path"}),
    )
    with ExitStack() as stack:
        stack.callback(client.close)
        server = launch(stack, [
            weed, "mini", f"-dir={tmp_path / 's3'}", "-ip=127.0.0.1", "-ip.bind=127.0.0.1",
            f"-s3.port={s3_port}", f"-master.port={master}", f"-filer.port={filer}", f"-volume.port={volume}",
            f"-master.port.grpc={grpc[0]}", f"-filer.port.grpc={grpc[1]}",
            f"-volume.port.grpc={grpc[2]}", f"-s3.port.grpc={grpc[3]}", "-master.telemetry=false",
            "-admin.ui=false", "-webdav=false", "-s3.port.lance=0", "-s3.port.iceberg=0",
            "-volume.max=3", f"-bucket={BUCKET}",
        ], os.environ.copy(), tmp_path / "s3.log")
        ready(lambda: client.head_bucket(Bucket=BUCKET) is not None, [server])
        yield endpoint, client


class SyntheticEngine:
    sample_rate = 48_000

    def __init__(self, *, hold_enrollment=False):
        self.enrolled = []
        self.inferred = []
        self.started = threading.Event()
        self.released = threading.Event()
        if not hold_enrollment:
            self.released.set()

    def enroll_reference(self, reference, denoise):
        with wave.open(str(reference), "rb") as audio:
            assert (audio.getframerate(), audio.getnchannels()) == (48_000, 1)
        self.enrolled.append(denoise)
        self.started.set()
        assert self.released.wait(10), "Test did not release enrollment"
        return reference_profile()

    def synthesize(self, text, voice):
        self.inferred.append((text, voice))
        if isinstance(voice, dict):
            for key, expected in reference_profile().items():
                np.testing.assert_array_equal(voice[key], expected)
        return audio_samples()


class CountedStore(S3Store):
    def __init__(self, settings):
        super().__init__(settings)
        self.profile_reads = []
        self.reference_reads = []

    def get_private(self, key, max_bytes):
        self.profile_reads.append(key)
        return super().get_private(key, max_bytes)

    def get_reference(self, record, destination, max_bytes):
        self.reference_reads.append(record["reference_key"])
        return super().get_reference(record, destination, max_bytes)


@asynccontextmanager
async def runtime(redis, settings, *, hold_enrollment=False):
    stopped = asyncio.Event()
    engine = SyntheticEngine(hold_enrollment=hold_enrollment)
    store = CountedStore(settings)
    worker = Worker(Queue(redis, settings.namespace), settings, engine, store)
    task = asyncio.create_task(worker.run(stopped))
    try:
        yield engine, store
    finally:
        engine.released.set()
        stopped.set()
        try:
            await asyncio.wait_for(task, 10)
        finally:
            store.close()


@asynccontextmanager
async def stack_for(redis_url, local_s3, **overrides):
    endpoint, _ = local_s3
    settings = settings_for(
        redis_url, bucket=BUCKET, region=REGION, endpoint=endpoint, s3_addressing_style="path",
        reconcile_ms=50, **overrides,
    )
    worker_settings = WorkerSettings(
        redis_url=redis_url, namespace=settings.namespace, region=REGION, bucket=BUCKET,
        s3_endpoint=endpoint, heartbeat_ms=100, heartbeat_ttl_ms=1000, block_ms=25,
        clone_lease_ms=700, voice_storage_prefix=settings.voice_storage_prefix,
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        async with (
            Redis.from_url(redis_url, decode_responses=True) as redis,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as api,
            httpx.AsyncClient(timeout=5, trust_env=False) as objects,
        ):
            yield app, redis, api, objects, settings, worker_settings


async def stage_reference(api, objects, data, *, denoise=True, sha256=None):
    checksum = sha256 or hashlib.sha256(data).hexdigest()
    response = await init_voice(api, body=metadata(size_bytes=len(data), sha256=checksum, denoise=denoise))
    assert response.status_code == 201, response.text
    record = response.json()
    form = record["upload"]
    key = form["fields"]["key"]
    assert form["method"] == "POST"
    policy = json.loads(base64.b64decode(form["fields"]["policy"]))
    assert {"key": key} in policy["conditions"]
    assert {"Content-Type": "audio/wav"} in policy["conditions"]
    assert ["content-length-range", len(data), len(data)] in policy["conditions"]
    posted = await objects.post(form["url"], data=form["fields"], files={"file": ("sample.wav", data, "audio/wav")})
    assert posted.status_code in (200, 201, 204), posted.text
    response = await api.post(f"{VOICES}/{record['id']}/complete", headers=auth(ADMIN_KEY))
    assert response.status_code == 202, response.text
    return record["id"], key


async def wait_status(api, voice_id, expected):
    async with asyncio.timeout(10):
        while True:
            response = await api.get(f"{VOICES}/{voice_id}", headers=auth(ADMIN_KEY))
            assert response.status_code == 200
            record = response.json()
            if record["status"] == expected:
                return record
            assert record["status"] in {"upload_pending", "queued", "cloning"}, record
            await asyncio.sleep(0.025)


async def playback(api, voice_id, text, token=API_KEY):
    return await api.get("/api/tts", params={"text": text, "v": voice_id}, headers=auth(token))


@pytest.mark.asyncio
async def test_clone_once_across_replicas_with_real_post_s3_then_delete(redis_url, local_s3, tmp_path):
    source = tmp_path / "reference.wav"
    write_reference(source)
    sample = source.read_bytes()
    _, s3 = local_s3
    async with stack_for(redis_url, local_s3) as (app, redis, api, objects, settings, worker_settings):
        voice_id, reference_key = await stage_reference(api, objects, sample, denoise=False)
        assert (await objects.get(f"{local_s3[0]}/{BUCKET}/{reference_key}")).status_code == 403
        enroller = replace(worker_settings, worker_id="enroll-a", enable_enrollment=True)
        old_playback = replace(worker_settings, worker_id="legacy-playback")
        async with runtime(redis, enroller, hold_enrollment=True) as (a_engine, a_store):
            assert await asyncio.to_thread(a_engine.started.wait, 8)
            assert (await wait_status(api, voice_id, "cloning"))["revision"] == 1
            assert not await app.state.queue.available()
            async with runtime(redis, old_playback) as (old_engine, _):
                async with asyncio.timeout(8):
                    while not await app.state.queue.available():
                        await asyncio.sleep(0.025)
                result = await playback(api, "m", "Cue during dedicated enrollment")
                assert result.status_code == 302
                assert a_engine.inferred == [] and len(old_engine.inferred) == 1
                assert (await playback(api, voice_id, "unready cue")).status_code == 503
                a_engine.released.set()
                await wait_status(api, voice_id, "ready")
                assert (await playback(api, voice_id, "Ready but only an old worker")).status_code == 503
                assert len(old_engine.inferred) == 1
            assert a_engine.enrolled == [False]
            assert a_store.reference_reads == [reference_key]
            assert a_store.profile_reads == []

        owner = settings.voice_tenant
        registry = app.state.voice_registry
        record = await registry.get(owner, voice_id)
        assert record["profile_key"] and record["manifest_key"]
        for key in (record["profile_key"], record["manifest_key"]):
            assert (await objects.get(f"{local_s3[0]}/{BUCKET}/{key}")).status_code == 403
        assert [item for item in (await api.get(VOICES, headers=auth(API_KEY))).json()["voices"]
                if item["slug"] == voice_id] == [{"name": "Synthetic reference", "slug": voice_id}]
        # Remove the staging reference so a second enrollment cannot mask a cache/profile-load failure.
        await asyncio.to_thread(s3.delete_object, Bucket=BUCKET, Key=reference_key)
        b_settings = replace(worker_settings, worker_id="playback-b", enable_clone_playback=True)
        cue = "Same cue for cached playback"
        async with runtime(redis, b_settings) as (b_engine, b_store):
            first = await playback_when_available(api, voice_id, cue)
            assert (first.status_code, first.headers.get("X-TTS-Cache")) == (302, "MISS")
            assert first.content == b"" and first.headers["Cache-Control"] == "no-store"
            ranged = await objects.get(first.headers["Location"], headers={"Range": "bytes=0-31"})
            assert ranged.status_code == 206 and len(ranged.content) == 32
            assert ranged.headers["Content-Type"] == "audio/mpeg"
            second = await playback(api, voice_id, cue)
            assert (second.status_code, second.headers.get("X-TTS-Cache")) == (302, "HIT")
            warm = await playback(api, voice_id, "Different cue, warm local voice profile")
            assert (warm.status_code, warm.headers.get("X-TTS-Cache")) == (302, "MISS")
            assert len(b_engine.inferred) == 2 and not b_engine.enrolled
            assert sorted(b_store.profile_reads) == sorted([record["profile_key"], record["manifest_key"]])
            assert b_store.reference_reads == []

        offline = await playback(api, voice_id, cue)
        assert offline.status_code == 302 and offline.headers["X-TTS-Cache"] == "HIT"
        assert (await playback(api, voice_id, "Fresh cue with every worker offline")).status_code == 503

        restarted = replace(worker_settings, worker_id="enroll-a-restarted", enable_clone_playback=True)
        async with runtime(redis, restarted) as (engine, store):
            fresh = await playback_when_available(api, voice_id, "Unique cue after A restarted")
            assert fresh.status_code == 302 and fresh.headers["X-TTS-Cache"] == "MISS"
            assert not engine.enrolled and not store.reference_reads and len(store.profile_reads) == 2

            # Delay URL publication until after DELETE has committed.
            original_sign = app.state.sign
            signing = asyncio.Event()
            release_signer = asyncio.Event()

            async def delayed_sign(key):
                signing.set()
                await release_signer.wait()
                return await original_sign(key)

            app.state.sign = delayed_sign
            in_flight = asyncio.create_task(playback(api, voice_id, cue))
            try:
                await asyncio.wait_for(signing.wait(), 2)
                assert (await api.delete(f"{VOICES}/{voice_id}", headers=auth(ADMIN_KEY))).status_code == 204
            finally:
                release_signer.set()
                stale = await in_flight
            assert (stale.status_code, stale.headers.get("Location")) == (404, None)
            app.state.sign = original_sign
            assert (await playback(api, voice_id, cue)).status_code == 404
            listed = (await api.get(VOICES, headers=auth(API_KEY))).json()["voices"]
            assert all(item["slug"] != voice_id for item in listed)

        # GC's S3 deletes must avoid the independently expiring emitted MP3.
        cleanup = replace(worker_settings, worker_id="cleanup", enable_voice_cleanup=True)
        async with runtime(redis, cleanup):
            async with asyncio.timeout(8):
                while await registry.cleanup_due():
                    await asyncio.sleep(0.025)
        keys = await asyncio.to_thread(s3.list_objects_v2, Bucket=BUCKET, Prefix=settings.voice_storage_prefix + "/")
        assert {obj["Key"] for obj in keys.get("Contents", [])}.isdisjoint(
            {record["profile_key"], record["manifest_key"]},
        )
        assert (await objects.get(first.headers["Location"])).status_code == 200


async def playback_when_available(api, voice, text):
    async with asyncio.timeout(8):
        while (response := await playback(api, voice, text)).status_code == 503:
            await asyncio.sleep(0.025)
    return response


@pytest.mark.asyncio
async def test_checksum_and_overwrite_are_rejected_before_gpu(redis_url, local_s3, tmp_path):
    source = tmp_path / "reference.wav"
    write_reference(source)
    sample = source.read_bytes()
    endpoint, s3 = local_s3
    async with stack_for(redis_url, local_s3) as (app, redis, api, objects, settings, worker_settings):
        wrong_hash, _ = await stage_reference(api, objects, sample, sha256="0" * 64)
        overwritten, key = await stage_reference(api, objects, sample)
        # Simulate another permitted upload landed after the dispatcher had verified metadata.
        await asyncio.to_thread(s3.put_object, Bucket=BUCKET, Key=key, Body=b"X" * len(sample),
                                ContentLength=len(sample), ContentType="audio/wav")
        first_record = await app.state.voice_registry.get(settings.voice_tenant, overwritten)
        assert not first_record["reference_version"] and first_record["reference_etag"]
        async with runtime(redis, replace(worker_settings, enable_enrollment=True)) as (engine, store):
            checksum = await wait_status(api, wrong_hash, "failed")
            assert checksum["error_code"] == "reference_checksum_mismatch"
            changed = await wait_status(api, overwritten, "failed")
            assert changed["error_code"] == "reference_changed"
            assert not engine.enrolled and len(store.reference_reads) == 2 and not store.profile_reads
        for record in (checksum, changed):
            assert key not in repr(record) and endpoint not in repr(record)


@pytest.mark.asyncio
async def test_versioned_reference_and_recovery_after_immutable_upload(redis_url, local_s3, tmp_path):
    source = tmp_path / "reference.wav"
    write_reference(source)
    sample = source.read_bytes()
    _, s3 = local_s3
    await asyncio.to_thread(s3.put_bucket_versioning, Bucket=BUCKET,
                            VersioningConfiguration={"Status": "Enabled"})
    async with stack_for(redis_url, local_s3) as (app, redis, api, objects, settings, worker_settings):
        voice_id, key = await stage_reference(api, objects, sample, denoise=True)
        record = await app.state.voice_registry.get(settings.voice_tenant, voice_id)
        assert record["reference_version"]
        replacement = await asyncio.to_thread(
            s3.put_object, Bucket=BUCKET, Key=key, Body=b"X" * len(sample), ContentType="audio/wav",
        )
        assert replacement["VersionId"] != record["reference_version"]
        registry = app.state.voice_registry
        abandoned = await registry.claim("crashing-gpu", settings.voice_compatibility, 500, 2, 20)
        assert abandoned.voice_id == voice_id
        prefix = attempt_prefix(key, 1, abandoned.token)
        profile_key, manifest_key = prefix + "/profile.npz", prefix + "/manifest.json"
        profile = serialize_profile(reference_profile())
        sha = hashlib.sha256(profile).hexdigest()
        manifest = profile_manifest(worker_settings, abandoned.record, sha)
        s3_store = S3Store(worker_settings)
        try:
            await asyncio.to_thread(s3_store.put_private, profile_key, profile, "application/octet-stream")
            await asyncio.to_thread(s3_store.put_private, manifest_key, manifest, "application/json")
            with pytest.raises(UploadError):
                await asyncio.to_thread(s3_store.put_private, profile_key, b"replacement", "application/octet-stream")
        finally:
            s3_store.close()
        assert (await registry.get(settings.voice_tenant, voice_id))["status"] == "cloning"

        async with runtime(redis, replace(worker_settings, enable_enrollment=True)) as (engine, store):
            await wait_status(api, voice_id, "ready")
            assert engine.enrolled == [True] and store.reference_reads == [key]
        committed = await registry.get(settings.voice_tenant, voice_id)
        assert committed["attempt"] == "2"
        assert committed["profile_key"] != profile_key and committed["profile_sha256"] == sha
        assert not await registry.finish(abandoned, profile_key, sha, manifest_key)
