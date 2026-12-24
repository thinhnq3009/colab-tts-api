import asyncio
import base64
import hashlib
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import boto3
import httpx
import numpy as np
import pytest
from redis.asyncio import Redis
from redis.exceptions import NoPermissionError

from conftest import free_port, local_redis
from deploy.init_runtime import redis_acl
from dispatcher.app import create_app
from dispatcher.config import Settings
from shared.voice_registry import VoiceRegistry
from shared.voices import attempt_prefix
from universal.config import gate_pair, model_peaks, revisions
from universal.lifecycle import Model, ModelError, State
from universal.media import MediaCache, probe, video_ocr_geometry
from universal.pipeline import Pipeline, YIELD, text_box
from universal.queue import Candidate, Queue
from universal.scheduler import BatchController, Resources, Scheduler
from universal.storage import IntegrityError, Storage
from universal.supervisor import Supervisor
from universal.voice import Voices
from worker.config import WorkerSettings
from worker.profile_cache import profile_manifest, serialize_profile
from worker.storage import S3Store
from worker.voice_enrollment import VoiceEnrollment

pytestmark = pytest.mark.asyncio
TENANT = "test-tenant"
VOICE_ID = "clone-00000000-0000-0000-0000-000000000001"


def spec(mode="hybrid", output="video", **extra):
    return {"source_mode": mode, "output": output, "voice": {"id": "truc-ly"}, **extra}


async def begin(queue, jid, stage, owner="test", lease=45000):
    return await queue.claim(Candidate(jid, stage, 0), owner, lease)


async def new_job(queue, key, payload):
    kind, jid = await queue.submit(TENANT, key, payload, backoff=1)
    assert kind == "created"
    assert await queue.runtime("test", 45000)
    return jid


async def test_batch_readiness_tracks_independent_workers(redis_url, s3):
    settings = Settings(redis_url=redis_url, bucket="universal-test", region="us-east-1",
                        api_key="local-only", voice_tenant=TENANT, universal_video_enabled=True)
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        queue = app.state.video_queue
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            path = "/v1/health/ready"
            for owner in ("a", "b"):
                assert await queue.runtime(owner, 45000)
            await queue.run("advertise", "a", 10000, '{"configured":["tts"],"loading":["tts"]}')
            await queue.run("advertise", "b", 10000, '{"configured":["tts","ocr"],"warm":["tts"]}')
            ready = (await client.get(path)).json()
            assert ready["workers"] == ["a", "b"]
            assert ready["capabilities"]["tts"]["state"] == "warm"
            assert ready["capabilities"]["ocr"]["available"]
            await queue.release("b")
            ready = (await client.get(path)).json()
            assert ready["workers"] == ["a"]
            assert ready["capabilities"]["tts"]["state"] == "loading"
            await queue.run("advertise", "a", 5, '{"configured":["tts"]}')
            await asyncio.sleep(.02)
            assert (await client.get(path)).status_code == 503


async def test_batch_workers_share_queue_and_recover_lost_stage(redis_url):
    async with Redis.from_url(redis_url, decode_responses=True) as redis:
        queue = Queue(redis)
        first = await new_job(queue, "first", spec("tts", "mp3"))
        second = await new_job(queue, "second", spec("tts", "mp3"))
        assert await queue.runtime("other", 45000)
        owners = ("test", "other")
        claims = await asyncio.gather(*(begin(queue, first, "tts", owner, 150) for owner in owners))
        assert claims.count(None) == 1
        lost = next(claim for claim in claims if claim)
        survivor = owners[claims.index(None)]
        other = await begin(queue, second, "tts", survivor)
        assert await queue.checkpoint(lost, "part", {"key": "saved"})
        await queue.release(lost.stage["owner"])
        assert not await queue.renew(lost, 45000)
        assert await queue.commit(other, {"key": "second"})
        await asyncio.sleep(.16)
        await queue.reconcile()
        await asyncio.sleep(.01)
        await queue.reconcile()
        resumed = await begin(queue, first, "tts", survivor)
        assert resumed.stage["checkpoints"]["part"]["key"] == "saved"
        assert not await queue.commit(lost, {"key": "late"})
        assert await queue.commit(resumed, {"key": "first"})


async def test_dependencies_recovery_cancellation(redis_url):
    async with Redis.from_url(redis_url, decode_responses=True) as redis:
        queue = Queue(redis)
        jid = await new_job(queue, "dependencies", spec())
        assert await queue.submit(TENANT, "dependencies", spec()) == ["existing", jid]
        assert await queue.submit(TENANT, "dependencies", spec("stt")) == ["conflict"]
        assert await queue.status(jid, "other") is None
        assert await begin(queue, jid, "ocr") is None
        source = await begin(queue, jid, "prepare")
        assert await queue.commit(source, {"key": "source"})
        assert await begin(queue, jid, "join") is None
        ocr = await begin(queue, jid, "ocr")
        stt = await begin(queue, jid, "stt", lease=25)
        assert await queue.checkpoint(stt, "chunk-0", {"key": "checkpoint"})
        assert await queue.commit(ocr, {"key": "ocr"})
        assert await begin(queue, jid, "join") is None
        await asyncio.sleep(.045)
        # A fresh connection sees durable stage state and can recover the expired attempt.
        async with Redis.from_url(redis_url, decode_responses=True) as fresh:
            restarted = Queue(fresh)
            assert not await restarted.commit(stt, {"key": "stale"})
            await restarted.reconcile()
            await asyncio.sleep(.01)
            await restarted.reconcile()
            retry = await begin(restarted, jid, "stt")
            assert retry.stage["checkpoints"]["chunk-0"]["key"] == "checkpoint"
            assert not await queue.checkpoint(stt, "late", {"key": "stale"})
            assert await restarted.commit(retry, {"key": "stt"})
        join = await begin(queue, jid, "join")
        assert set(join.inputs) == {"ocr", "stt"}
        assert await begin(queue, jid, "translate") is None
        assert await queue.commit(join, {"key": "join"})
        translation = await begin(queue, jid, "translate")
        assert await begin(queue, jid, "tts") is None
        assert await queue.commit(translation, {"key": "translate"})
        tts = await begin(queue, jid, "tts")
        assert await begin(queue, jid, "render") is None
        assert await queue.checkpoint(tts, "c1", {"key": "audio"})
        assert await queue.commit(tts, {"key": "all-audio"})
        render = await begin(queue, jid, "render")
        assert set(render.inputs) == {"prepare", "translate", "tts"}
        assert await queue.run("cancel", jid, TENANT)
        assert not await queue.commit(render, {"key": "late-mp4"})
        assert (await queue.status(jid, TENANT))[0]["state"] == "CANCELLED"
        assert await redis.xpending("uai:v1:stream:render", "workers") == {
            "pending": 0, "min": None, "max": None, "consumers": []}
        await queue.release("test")


async def test_guard_is_atomic_and_manual_retry_preserves_dependencies(redis_url):
    async with Redis.from_url(redis_url, decode_responses=True) as redis:
        queue = Queue(redis)
        registry_key = f"tts:voices:{TENANT}:{VOICE_ID}"
        voice = {"id": VOICE_ID, "registry_key": registry_key, "revision": 2, "sha256": "a"*64,
                 "compatibility": "b"*64}
        await redis.hset(registry_key, mapping={"status": "ready", "revision": 2, "profile_sha256": "a"*64,
                                                "compatibility": "b"*64})
        jid = await new_job(queue, "atomic-voice", spec("stt", voice=voice))
        for kind in ("prepare", "stt", "join", "translate", "tts"):
            stage = await begin(queue, jid, kind)
            if kind != "tts":
                assert await queue.commit(stage, {"key": kind})
        assert await queue.fail(stage, "transient", retry=False)
        assert await queue.run("retry", jid, TENANT)
        stage = await begin(queue, jid, "tts")
        assert stage.inputs["translate"]["key"] == "translate"
        assert await queue.checkpoint(stage, "cue0", {"key": "mp3"})
        await redis.hset(registry_key, "status", "deleted")
        assert not await queue.commit(stage, {"key": "tts"})
        job, stages, valid = await queue.status(jid, TENANT)
        assert (job["state"], job["error"], valid) == ("FAILED", "voice_changed", False)
        assert stages["translate"]["state"] == "SUCCEEDED"
        assert not await queue.run("retry", jid, TENANT)
        await queue.release("test")


@pytest.fixture
def s3(monkeypatch):
    moto = pytest.importorskip("moto")
    for key in ("AWS_SESSION_TOKEN", "AWS_SECURITY_TOKEN", "AWS_PROFILE"):
        monkeypatch.delenv(key, raising=False)
    with moto.mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket="universal-test")
        yield client


def input_ref(s3, data, mime="video/mp4"):
    sha = hashlib.sha256(data).hexdigest()
    key = f"uai/v1/{TENANT}/input/{sha}"
    obj = s3.put_object(Bucket="universal-test", Key=key, Body=data, ContentType=mime,
                        ChecksumAlgorithm="SHA256", ChecksumSHA256=base64.b64encode(bytes.fromhex(sha)).decode())
    return {"sha256": sha, "size": len(data), "content_type": mime,
            "key": key, "etag": obj["ETag"], "version": obj.get("VersionId")}


async def test_video_api_schema_auth_s3_idempotency(redis_url, s3, monkeypatch):
    monkeypatch.setenv("UAI_TRANSLATION_MODEL", "local-test-provider")
    settings = Settings(redis_url=redis_url, bucket="universal-test", region="us-east-1",
                        api_key="local-only", voice_tenant=TENANT, universal_video_enabled=True)
    assert not any(path.startswith("/v1/video") for path in create_app().openapi()["paths"])
    app = create_app(settings)
    assert "/v1/video/jobs" in app.openapi()["paths"]
    ref = input_ref(s3, b"sample")
    media = {key: ref[key] for key in ("sha256", "size", "content_type")}
    headers = {"Authorization": "Bearer local-only", "Idempotency-Key": "local-request"}
    payload = {"media": media, "source_mode": "stt", "output": "video"}
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.post("/v1/video/jobs", json=payload)).status_code == 401
            upload = await client.post("/v1/video/uploads", json=media, headers=headers)
            assert upload.status_code == 200
            assert upload.json()["headers"]["If-None-Match"] == "*"
            result = await client.post("/v1/video/jobs", json=payload, headers=headers)
            assert result.status_code == 202, result.text
            jid = result.json()["id"]
            assert (await client.post("/v1/video/jobs", json=payload, headers=headers)).json()["id"] == jid
            assert (await client.post("/v1/video/jobs", json={**payload, "priority": 1}, headers=headers)).status_code == 409
            status = await client.get(f"/v1/video/jobs/{jid}", headers=headers)
            assert status.json()["stages"]["prepare"]["pending_reason"] == "worker_offline"
            assert (await client.post(f"/v1/video/jobs/{jid}/cancel", headers=headers)).status_code == 202


async def test_cloned_profile_reload_and_integrity(redis_url, s3, tmp_path):
    settings = WorkerSettings(redis_url=redis_url, bucket="universal-test", region="us-east-1")
    pins = revisions(Settings().voice_compatibility)
    token = "a"*32
    key = f"voices/{TENANT}/{VOICE_ID}/revisions/1/attempts/{token}"
    profile = {"speaker_emb": np.ones(192, dtype=np.float32), "codes": np.zeros((1, 16), dtype=np.int64)}
    blob = serialize_profile(profile)
    sha = hashlib.sha256(blob).hexdigest()
    record = {"id": VOICE_ID, "status": "ready", "revision": "1", "compatibility": pins["tts"],
              "profile_key": key+"/profile.npz", "manifest_key": key+"/manifest.json",
              "sha256": "b"*64, "profile_sha256": sha, "denoise": "0"}
    voice = {"id": VOICE_ID, "revision": 1, "compatibility": pins["tts"], "sha256": sha,
             "registry_key": f"tts:voices:{TENANT}:{VOICE_ID}"}
    store = S3Store(settings)
    try:
        for path, content in [(record["profile_key"], blob),
                              (record["manifest_key"], profile_manifest(settings, record, sha))]:
            s3.put_object(Bucket=store.bucket, Key=path, Body=content)
        async with Redis.from_url(redis_url, decode_responses=True) as redis:
            from universal.queue import Claim
            await redis.hset(voice["registry_key"], mapping=record)
            claim = Claim({"tenant": TENANT, "spec": {"voice": voice}}, {}, {})
            for _ in range(2):
                resolver = Voices(redis, store, settings)
                slug, path = await resolver.materialize(claim, tmp_path)
                assert slug == VOICE_ID and Path(path).is_file()
            s3.put_object(Bucket=store.bucket, Key=record["profile_key"], Body=b"tampered")
            with pytest.raises(ValueError, match="integrity"):
                await Voices(redis, store, settings).materialize(claim, tmp_path)
    finally:
        store.close()


class FakeModels:
    def __init__(self, kind):
        self.kind = kind

    async def load(self):
        pass

    async def run(self, request):
        if self.kind == "ocr":
            return [[{"text": "hello", "confidence": 0.98, "polygon": [[0, 0], [2, 2]]}] for _ in request["paths"]]
        if self.kind == "stt":
            return [{"text": "hello", "language": "English"} for _ in request["paths"]]
        from worker.audio import encode_mp3
        for item in request["cues"]:
            tone = (np.sin(np.arange(4800)/20) * 0.1).astype("float32")
            await asyncio.to_thread(encode_mp3, tone, 24000, Path(item["path"]), speed=1, gain=1, pitch=1,
                                    timeout_ms=3000, max_seconds=30, max_bytes=1000000)
        if request.get("standalone"):
            return {"parts": 2}
        return [200] * len(request["cues"])


async def test_pipeline_with_local_redis_s3_and_ffmpeg(redis_url, s3, tmp_path, monkeypatch):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg required")
    monkeypatch.setenv("UAI_SCRATCH", str(tmp_path))
    source = tmp_path / "fixture.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=96x64:rate=10:duration=1",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:v", "libx264", "-c:a", "aac",
                    str(source)], check=True)
    media = input_ref(s3, source.read_bytes())
    pins = {**revisions(Settings().voice_compatibility), "translate": "test"}
    async with Redis.from_url(redis_url, decode_responses=True) as redis:
        queue = Queue(redis)
        jid = await new_job(queue, "pipeline", spec(media=media, roi=[0, .5, 1, .5],
                                                   source_language="en", target_language="vi", revisions=pins))
        storage = Storage(s3, "universal-test")
        settings = WorkerSettings(redis_url=redis_url, bucket="universal-test")
        voices = Voices(redis, None, settings)
        pipeline = Pipeline(queue, storage, MediaCache(tmp_path, storage, 0), voices,
                            lambda cues, _: [{**row, "text": "Xin chao", "language": "vi"} for row in cues], pins)
        for kind in ("prepare", "ocr", "stt", "join", "translate", "tts", "render"):
            while True:
                claim = await begin(queue, jid, kind)
                assert claim
                output = await pipeline.execute(claim, FakeModels(kind), 2)
                if output is YIELD:
                    assert await queue.run("yield", *claim.identity)
                    continue
                assert await queue.commit(claim, output)
                break
        job, stages, _ = await queue.status(jid, TENANT)
        assert job["state"] == "SUCCEEDED"
        transcript = storage.json(stages["join"]["output"], tmp_path)
        assert transcript[0]["provenance"] == ["ocr", "stt"]
        coords = storage.json(stages["ocr"]["output"]["text_regions"], tmp_path)
        assert (coords["frame_width"], coords["frame_height"]) == (96, 64)
        assert coords["frames"][0]["regions"][0]["box"] == {"x": 0, "y": 32, "width": 2, "height": 2}
        mp4 = storage.pull(stages["render"]["output"], tmp_path / "result.mp4")
        assert probe(mp4)["duration"] == 1000
        broken = {**stages["render"]["output"], "sha256": "a"*64}
        with pytest.raises(IntegrityError, match="artifact_checksum"):
            storage.pull(broken, tmp_path / "corrupt.mp4")
        await queue.release("test")


async def test_video_text_box_maps_rotation_crop_and_scale():
    video = {"width": 1080, "height": 1920, "side_data_list": [{"rotation": 90}]}
    geometry = video_ocr_geometry(video, (.125, .5, .75, .5))
    line = {"text": "sample", "confidence": .98, "polygon": [[0, 0], [640, 0], [640, 240], [0, 240]]}
    mapped = text_box(line, geometry)
    assert (geometry["width"], geometry["height"]) == (1920, 1080)
    assert mapped["box"] == {"x": 240, "y": 540, "width": 720, "height": 270}


@pytest.mark.parametrize(("kind", "content_type"), [
    ("ocr", "image/png"), ("stt", "audio/wav"), ("tts", None),
])
async def test_standalone_api_jobs(kind, content_type, redis_url, s3, tmp_path, monkeypatch):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg required")
    monkeypatch.setenv("UAI_SCRATCH", str(tmp_path))
    if kind == "tts":
        body = {"text": "Synthetic speech test.", "voice": "f"}
    else:
        file = tmp_path / ("fixture.png" if kind == "ocr" else "fixture.wav")
        fixture = ["color=size=96x64:duration=1", "-frames:v", "1", "-threads", "1"] if kind == "ocr" else [
            "sine=frequency=440:duration=1", "-ar", "16000", "-ac", "1",
        ]
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", *fixture, str(file)], check=True)
        media = input_ref(s3, file.read_bytes(), content_type)
        body = {"media": {key: media[key] for key in ("sha256", "size", "content_type")}}
    settings = Settings(redis_url=redis_url, bucket="universal-test", region="us-east-1", api_key="local-only",
                        voice_tenant=TENANT, universal_video_enabled=True)
    app = create_app(settings)
    headers = {"Authorization": "Bearer local-only", "Idempotency-Key": "standalone-" + kind}
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            payload = await client.post("/v1/" + kind, json=body, headers=headers)
            assert payload.status_code == 202, payload.text
            jid = payload.json()["id"]
            duplicated = await client.post("/v1/" + kind, json=body, headers=headers)
            assert duplicated.json() == {"id": jid}
            queue = app.state.video_queue
            job, _, _ = await queue.status(jid, TENANT)
            if kind == "tts":
                assert "text" not in job["spec"] and job["spec"]["voice"]["id"] == "truc-ly"
                assert job["order"] == ["tts"]
            else:
                assert job["order"] == ["prepare", kind, "join"]
            assert await queue.runtime("test", 45000)
            storage = Storage(s3, settings.bucket)
            worker = WorkerSettings(redis_url=redis_url, bucket=settings.bucket)
            pipeline = Pipeline(queue, storage, MediaCache(tmp_path, storage, 0), Voices(queue.redis, None, worker),
                                None, revisions(settings.voice_compatibility))
            for stage in job["order"]:
                while True:
                    claim = await begin(queue, jid, stage)
                    output = await pipeline.execute(claim, FakeModels(stage), 1)
                    if output is YIELD:
                        assert await queue.run("yield", *claim.identity)
                    else:
                        assert await queue.commit(claim, output)
                        break
            done = await client.get("/v1/jobs/" + jid, headers=headers)
            assert done.json()["state"] == "SUCCEEDED" and done.json()["download"]
            if kind == "tts":
                assert output["key"].endswith("/speech.mp3")
                assert done.json()["warnings"] == [{"code": "text_split", "parts": 2}]
                storage.pull(output, tmp_path / "speech.mp3")
            else:
                assert storage.json(output, tmp_path)[0]["text"] == "hello"
            await queue.release("test")


async def test_scheduler_fairness_oom_and_eviction(tmp_path, monkeypatch):
    now = int(time.time()*1000)
    batches = BatchController({"ocr": 4, "stt": 2}, adaptive=False)
    scheduler = Scheduler("phase", {"ocr": object(), "stt": object()}, batches,
                          {"ocr": 4000, "stt": 4000}, (), tmp_path)
    scheduler.phase, scheduler.phase_since = "ocr", time.monotonic()
    fresh = Candidate("new", "ocr", now, 3)
    old = Candidate("old", "stt", now-160000)
    cpu = Candidate("cpu", "translate", now)
    assert scheduler.select([fresh, old, cpu], {}) == [cpu, old]
    assert scheduler.select([fresh, old, cpu], {"ocr": object()}) == [cpu]
    scheduler.oom("ocr")
    assert scheduler.batch("ocr") == 2
    assert Supervisor.classify(ModelError("cuda_oom")) == ("cuda_oom", True)

    class Idle:
        process = object()
        state = State.IDLE

        async def close(self):
            self.process, self.state = None, State.EVICTED

    paddle, qwen = Idle(), Idle()
    qwen.process, qwen.state = None, State.CACHED
    scheduler.models = {"ocr": paddle, "stt": qwen}
    async def sample():
        return Resources(15000, 8000, 7000, 0, 4<<30, 0, 20<<30, 0)
    monkeypatch.setattr(scheduler, "refresh", sample)
    assert await scheduler.reserve("stt", {})
    assert paddle.state == State.EVICTED


async def test_redis_aof_restart_recovers_checkpoint(redis_executable, tmp_path):
    port = free_port()
    with local_redis(redis_executable, tmp_path, port, aof=True) as (url, _):
        async with Redis.from_url(url, decode_responses=True) as redis:
            queue = Queue(redis)
            result = await queue.submit(TENANT, "redis-restart", spec("stt"), backoff=1)
            jid = result[1]
            assert await queue.runtime("test", 100)
            claim = await begin(queue, jid, "prepare", lease=100)
            assert await queue.checkpoint(claim, "initial", {"key": "persistent"})
    await asyncio.sleep(.12)
    with local_redis(redis_executable, tmp_path, port, aof=True) as (url, _):
        async with Redis.from_url(url, decode_responses=True) as redis:
            queue = Queue(redis)
            assert await queue.runtime("test", 45000)
            await queue.reconcile()
            await asyncio.sleep(.01)
            await queue.reconcile()
            current = await begin(queue, jid, "prepare")
            assert current.stage["checkpoints"] == {"initial": {"key": "persistent"}}
            assert not await queue.commit(claim, {"key": "stale"})
            assert await queue.commit(current, {"key": "recovered"})


async def test_model_subprocess_timeout_evicts_and_reloads(tmp_path, monkeypatch):
    package = tmp_path / "universal"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "engine_child.py").write_text(
        "import json, sys, time\n"
        "print(json.dumps({'ready': True}), flush=True)\n"
        "for line in sys.stdin:\n"
        "    request = json.loads(line)\n"
        "    if request.get('oom'):\n"
        "        print(json.dumps({'error': 'cuda_oom'}), flush=True)\n"
        "        break\n"
        "    if request.get('slow'): time.sleep(30)\n"
        "    print(json.dumps({'result': [1]}), flush=True)\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    model = Model("stt", "test", load_timeout=10, inference_timeout=.25)
    try:
        await model.load()
        assert model.state == State.READY
        assert await model.run({"paths": []}) == [1]
        first_pid = model.process.pid
        with pytest.raises(TimeoutError):
            await model.run({"paths": [], "slow": True})
        assert model.state == State.EVICTED
        assert await model.run({"paths": []}) == [1]
        assert model.process.pid != first_pid
        assert model.state == State.IDLE
        with pytest.raises(ModelError, match="cuda_oom"):
            await model.run({"paths": [], "oom": True})
        assert model.state == State.EVICTED
    finally:
        await model.close()


async def test_supervisor_oom_requeues_and_preserves_checkpoint(redis_url, tmp_path):
    async with Redis.from_url(redis_url, decode_responses=True) as redis:
        queue = Queue(redis)
        jid = await new_job(queue, "supervisor-oom", spec("stt"))
        assert await queue.commit(await begin(queue, jid, "prepare"), {"key": "media"})
        claim = await begin(queue, jid, "stt")
        assert await queue.checkpoint(claim, "chunk0", {"key": "prior-chunk"})

        class FailingPipeline:
            async def execute(self, claim, model, batch):
                assert batch == 4
                raise ModelError("cuda_oom")

        batches = BatchController({"stt": 4}, adaptive=False)
        scheduler = Scheduler("phase", {"stt": None}, batches, {"stt": 4000}, (), tmp_path)
        supervisor = Supervisor(queue, scheduler, FailingPipeline())
        await supervisor.execute(claim)
        assert supervisor.metrics["oom"] == 1
        assert scheduler.batch("stt") == 2
        status = (await queue.status(jid, TENANT))[1]["stt"]
        assert status["state"] == "RETRY_WAIT"
        await asyncio.sleep(.01)
        await queue.reconcile()
        recovered = await begin(queue, jid, "stt")
        assert recovered.stage["checkpoints"] == {"chunk0": {"key": "prior-chunk"}}
        assert not await queue.commit(claim, {"key": "stale"})
        assert await queue.run("cancel", jid, TENANT)
        await queue.release("test")


async def test_concurrent_requires_explicit_qualified_evidence(monkeypatch):
    monkeypatch.delenv("UAI_CONCURRENCY_EVIDENCE", raising=False)
    pins = revisions(Settings().voice_compatibility)
    assert gate_pair("phase", pins, model_peaks()) == ()
    assert gate_pair("adaptive", pins, model_peaks()) == ()
    with pytest.raises(ValueError, match="qualification"):
        gate_pair("concurrent", pins, model_peaks())


async def test_parallel_admission_reserves_memory_and_backs_off_after_oom(tmp_path, monkeypatch):
    models = {kind: Model(kind, "pin") for kind in ("tts", "stt", "ocr")}
    scheduler = Scheduler("parallel", models, BatchController(dict.fromkeys(models, 2), False),
                          model_peaks(), (), tmp_path, minimum_disk=0, minimum_ram=0)
    stats = Resources(15000, 7000, 8000, 20, 10**9, 10**9, 10**9, 15)
    monkeypatch.setattr("universal.scheduler.sample", lambda _: stats)
    active = {"tts": object()}

    assert await scheduler.assign("tts", active) is None  # First copy is still cold.
    await scheduler.refresh()
    models["tts"].state = State.RUNNING
    models["tts"].loaded_at = scheduler.sampled_at
    assert await scheduler.assign("tts", active) is None  # Sample predates the warm copy.
    stats = Resources(15000, 9000, 6000, 20, 10**9, 10**9, 10**9, 15)
    scheduler.sampled_at = 0
    assert await scheduler.assign("tts", active) is None  # Less than 4000 MiB + margin.

    stats = Resources(15000, 4000, 11000, 20, 10**9, 10**9, 10**9, 15)
    scheduler.sampled_at = 0
    assert await scheduler.assign("tts", active) == "tts:2"
    models["stt"].state = State.RUNNING
    active["stt"] = object()
    # 4000 + 5000 + 4500 MiB exceeds the configured capacity even with free VRAM.
    assert await scheduler.assign("ocr", active) is None
    assert await scheduler.assign("tts", active, primary_only=True) is None

    scheduler.oom("tts")
    assert scheduler.parallel_limit == 1
    assert scheduler.batch("tts") == 1
    assert await scheduler.assign("ocr", {"tts": object()}) is None
    scheduler.cooldown_until = 0
    assert await scheduler.assign("ocr", {"tts": object()}) == "ocr"


async def test_parallel_supervisor_runs_same_engine_jobs_with_independent_leases(redis_url, tmp_path, monkeypatch):
    package = tmp_path / "universal"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "engine_child.py").write_text(
        "import json, os, sys, time\n"
        "from pathlib import Path\n"
        "print(json.dumps({'ready': True}), flush=True)\n"
        "for line in sys.stdin:\n"
        "    job_id = json.loads(line)['job']\n"
        "    Path(job_id).write_text(str(os.getpid()), encoding='ascii')\n"
        "    while not Path('finish').exists(): time.sleep(.01)\n"
        "    print(json.dumps({'result': {'key': 'result/' + job_id + '.mp3'}}), flush=True)\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    total = 15000
    monkeypatch.setattr("universal.scheduler.sample",
                        lambda _: Resources(total, 0, total, 0, 10**9, 10**9, 10**9, 0))
    started = asyncio.Queue()
    finish = tmp_path / "finish"
    processed = set()

    async def synthesize(claim, model, batch):
        job_id = claim.job["id"]
        assert job_id not in processed
        processed.add(job_id)
        await model.load()
        await started.put(job_id)
        return await model.run({"job": job_id})

    async with Redis.from_url(redis_url, decode_responses=True) as redis:
        queue = Queue(redis)
        jobs = set()
        for index in range(4):
            result, job_id = await queue.submit(TENANT, f"parallel-tts-{index}", spec("tts", "audio"))
            assert result == "created"
            jobs.add(job_id)
        scheduler = Scheduler("parallel", {"tts": Model("tts", "pin")}, BatchController({"tts": 2}, False),
                              model_peaks(), (), tmp_path, minimum_disk=0, minimum_ram=0)
        supervisor = Supervisor(queue, scheduler, SimpleNamespace(execute=synthesize),
                                heartbeat_ms=100, lease_ms=1000)
        stop = asyncio.Event()
        runner = asyncio.create_task(supervisor.run(stop))
        try:
            async with asyncio.timeout(8):
                wave = [await started.get() for _ in range(3)]
                while not all((tmp_path / job_id).exists() for job_id in wave):
                    await asyncio.sleep(0.05)
                await asyncio.sleep(1.05)  # Outlive the initial lease while all three are active.
                assert len({(tmp_path / job_id).read_text(encoding="ascii") for job_id in wave}) == 3
                assert started.empty()
                states = [(await queue.status(job_id, TENANT))[1]["tts"]["state"] for job_id in jobs]
                assert sorted(states) == ["READY", "RUNNING", "RUNNING", "RUNNING"]
                finish.touch()
                while {(await queue.status(job_id, TENANT))[0]["state"] for job_id in jobs} != {"SUCCEEDED"}:
                    await asyncio.sleep(0.05)
            assert processed == jobs
            assert supervisor.metrics["gpu_slots_peak"] == 3
            assert supervisor.metrics["lease_lost"] == 0
        finally:
            finish.touch()
            stop.set()
            await asyncio.wait_for(runner, 5)


async def test_opt_in_acl_scopes_video_worker_and_legacy_worker(redis_url):
    async with Redis.from_url(redis_url, decode_responses=True) as admin:
        rules = redis_acl("tts", "d-pass", "w-pass", "h-pass", "v-pass")
        for rule in rules.splitlines()[1:]:
            _, username, *permissions = rule.split()
            await admin.execute_command("ACL", "SETUSER", username, *permissions)
        client_config = admin.connection_pool.connection_kwargs
        def account(username, password):
            return Redis(host=client_config["host"], port=client_config["port"], username=username,
                         password=password, decode_responses=True)

        async with account("dispatcher", "d-pass") as dispatcher, account("worker", "w-pass") as legacy:
            async with account("video-worker", "v-pass") as video:
                guard_key = f"tts:voices:{TENANT}:{VOICE_ID}"
                record = {"status": "ready", "revision": 1, "profile_sha256": "a"*64, "compatibility": "b"*64}
                await dispatcher.hset(guard_key, mapping=record)
                assert (await video.hgetall(guard_key))["status"] == "ready"
                for key in (guard_key, "tts:playback"):
                    with pytest.raises(NoPermissionError):
                        await video.hset(key, "status", "deleted")
                with pytest.raises(NoPermissionError):
                    await legacy.get("uai:v1:runtime")
                queue = Queue(dispatcher)
                assert await queue.run("upload_budget", TENANT)
                code, jid = await queue.submit(TENANT, "opt-in-acl", spec("stt", voice={
                    "id": VOICE_ID, "revision": 1, "sha256": "a"*64,
                    "compatibility": "b"*64, "registry_key": guard_key,
                }))
                assert code == "created"
                worker = Queue(video)
                assert await worker.runtime("test", 45000)
                assert await worker.run("advertise", "test", 10000, '{"configured":["stt"]}')
                assert "test" in await queue.workers()
                for kind in ("prepare", "stt", "join", "translate", "tts", "render"):
                    assert any(c.kind == kind for c in await worker.ready())
                    assert await worker.commit(await begin(worker, jid, kind), {"key": kind})
                assert (await queue.status(jid, TENANT))[0]["state"] == "SUCCEEDED"
                await worker.release("test")


async def test_batch_enrollment_acl_recovers_and_fences_claims(redis_url):
    from urllib.parse import urlsplit

    endpoint = urlsplit(redis_url)
    namespace = "batch-enrollment-test"
    rules = redis_acl(namespace, "d-pass", "w-pass", "h-pass", "v-pass", enable_batch_enrollment=True)
    rule = next(line for line in rules.splitlines() if line.startswith("user video-worker "))
    permissions, selector = rule.split(" (", 1)
    async with Redis.from_url(redis_url, decode_responses=True) as admin, Redis(
        host=endpoint.hostname, port=endpoint.port, username="video-worker", password="v-pass",
        decode_responses=True,
    ) as video:
        await admin.execute_command("ACL", "SETUSER", "video-worker", "reset",
                                    *permissions.split()[2:], "(" + selector)
        creator, registry = VoiceRegistry(admin, namespace), VoiceRegistry(video, namespace)
        compat = revisions(Settings().voice_compatibility)["tts"]
        await registry.setup(compat)
        assert not await registry.has_ready(compat, 1_000)
        for key in (f"{namespace}:playback", "other:voices:private"):
            with pytest.raises(NoPermissionError):
                await video.hset(key, "status", "deleted")
        reference = f"voices/{TENANT}/{VOICE_ID}/upload/{'1'*32}/reference"
        state, _, _ = await creator.create(TENANT, VOICE_ID, "idem", "digest",
                                          {"compatibility": compat, "reference_key": reference},
                                          60_000, 8, 60_000, 8)
        assert state == "created"
        assert (await creator.complete(TENANT, VOICE_ID, "version", "etag", 60_000, 8, 8))[0] == "queued"
        assert await registry.has_ready(compat, 1_000)
        old = await registry.claim("first", compat, 1_000, 3, block_ms=None)
        assert old
        await asyncio.sleep(1.1)
        assert await registry.has_ready(compat, 1_000)
        current = await registry.claim("next", compat, 1_000, 3, block_ms=None)
        assert current and current.token != old.token
        assert await registry.renew(current, 10_000)
        assert not await registry.renew(old, 10_000)
        prefix = attempt_prefix(reference, 1, current.token)
        assert await registry.finish(current, prefix + "/profile.npz", "a"*64, prefix + "/manifest.json")
        assert (await creator.get(TENANT, VOICE_ID))["status"] == "ready"
        assert not await registry.has_ready(compat, 1_000)


async def test_batch_supervisor_shares_tts_lane_with_enrollment(redis_url, tmp_path, monkeypatch):
    settings = WorkerSettings(redis_url=redis_url, bucket="universal-test", region="us-east-1")
    revision = revisions(Settings().voice_compatibility)["tts"]
    reference = f"voices/{TENANT}/{VOICE_ID}/upload/{'1'*32}/reference"
    completed = []
    stored = {}

    async def infer(wav, denoise, renew, lost):
        assert await renew() and wav.read_bytes() == b"test reference"
        completed.append("voice_clone")
        return {"speaker_emb": np.ones(192, dtype=np.float32), "codes": np.zeros((1, 16), dtype=np.int64)}

    async def synthesize(claim, model, batch):
        completed.append("tts")
        return {"key": f"result/{claim.job['id']}.mp3"}

    store = SimpleNamespace(
        get_reference=lambda record, path, limit: path.write_bytes(b"test reference"),
        put_private=lambda key, blob, content_type: stored.update({key: blob}),
    )
    monkeypatch.setattr("worker.voice_enrollment.normalize_reference",
                        lambda src, dst, *args, **kwargs: shutil.copyfile(src, dst))
    monkeypatch.setattr("universal.scheduler.sample", lambda _: SimpleNamespace(
        used=0, total=15000, free=15000, ram_free=10**9, disk_free=10**9,
    ))
    async with Redis.from_url(redis_url, decode_responses=True) as redis:
        registry = VoiceRegistry(redis, settings.namespace)
        await registry.setup(revision)
        created, _, _ = await registry.create(
            TENANT, VOICE_ID, "enroll", "hash", {"compatibility": revision, "reference_key": reference,
                                                "sha256": "a"*64, "denoise": "0", "content_type": "audio/wav"},
            60_000, 8, 60_000, 8,
        )
        assert created == "created"
        assert (await registry.complete(TENANT, VOICE_ID, "version", "etag", 60_000, 8, 8))[0] == "queued"
        queue = Queue(redis)
        state, job = await queue.submit(TENANT, "preset-first", spec("tts", "audio"))
        assert state == "created"
        model = Model("tts", revision)
        scheduler = Scheduler("phase", {"tts": model}, BatchController({"tts": 1}, False),
                              {"tts": 256}, (), tmp_path, minimum_disk=0, minimum_ram=0)
        supervisor = Supervisor(queue, scheduler, SimpleNamespace(execute=synthesize), heartbeat_ms=100,
                                enrollment=VoiceEnrollment(settings, registry, store, infer))
        stop = asyncio.Event()
        runner = asyncio.create_task(supervisor.run(stop))
        try:
            async with asyncio.timeout(10):
                while (await registry.get(TENANT, VOICE_ID))["status"] != "ready":
                    await asyncio.sleep(0.1)
            record = await registry.get(TENANT, VOICE_ID)
            assert record["profile_key"] in stored and record["manifest_key"] in stored
            assert (await queue.status(job, TENANT))[0]["state"] == "SUCCEEDED"
            assert completed == ["tts", "voice_clone"]
        finally:
            stop.set()
            await asyncio.wait_for(runner, 5)
