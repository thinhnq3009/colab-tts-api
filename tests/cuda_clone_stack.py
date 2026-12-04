"""Run a two-replica CUDA voice acceptance test using disposable loopback services."""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import secrets
import subprocess
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from botocore.exceptions import ClientError
from redis.asyncio import Redis

from deployment_acceptance import ProbeFailure, require, summary
from dispatcher.app import create_app
from dispatcher.config import Settings
from shared.queue import Queue
from verification.clone_metrics import collect
from worker.config import WorkerSettings
from worker.model import VieNeuEngine
from worker.profile_cache import MANIFEST_MAX_BYTES, PROFILE_MAX_BYTES, profile_manifest, verify_profile
from worker.service import Worker
from worker.storage import S3Store


API = "/api/tts"
VOICES = API + "/voices"
CUES = (
    "Xin chào các bạn. Chúng ta bắt đầu nhé!",
    "Đúng rồi, câu trả lời của bạn rất chính xác.",
    "Hẹn gặp lại các bạn vào ngày mai.",
    "Đội màu xanh đang dẫn trước.",
    "Mời người chơi tiếp theo chuẩn bị.",
    "Chỉ còn mười giây nữa.",
)


def elapsed(started):
    return round((time.perf_counter() - started) * 1000, 2)


def answer(response, statuses, phase):
    require(response.status_code in statuses, f"{phase} HTTP {response.status_code}")
    return response


def loopback(url, schemes):
    parsed = urlsplit(url)
    require(parsed.scheme in schemes and parsed.hostname in {"127.0.0.1", "localhost", "::1"} and parsed.port,
            "Use an explicit loopback port for both disposable services")
    return parsed


class ObservedStore(S3Store):
    def __init__(self, settings):
        super().__init__(settings)
        self.references = 0
        self.profiles = 0

    def get_reference(self, record, destination, max_bytes):
        self.references += 1
        return super().get_reference(record, destination, max_bytes)

    def get_private(self, key, max_bytes):
        self.profiles += 1
        return super().get_private(key, max_bytes)


@asynccontextmanager
async def runtime(redis, settings, stats):
    start = time.perf_counter()
    engine = await asyncio.to_thread(VieNeuEngine, settings)
    stop = asyncio.Event()
    store = None
    task = None
    try:
        store = ObservedStore(settings)
        worker = Worker(Queue(redis, settings.namespace), settings, engine, store)
        stats["model_startup_ms"] = elapsed(start)
        start = time.perf_counter()
        await worker.warmup()
        stats["worker_warmup_ms"] = elapsed(start)
        task = asyncio.create_task(worker.run(stop))
        async with asyncio.timeout(10):
            while not worker._ready.is_set():
                if task.done():
                    await task
                    raise ProbeFailure("Worker exited before readiness")
                await asyncio.sleep(0.025)
        yield store
    finally:
        try:
            if task is not None:
                stop.set()
                await asyncio.wait_for(task, 20)
        finally:
            if store is not None:
                stats.update(reference_downloads=store.references, profile_object_downloads=store.profiles)
                store.close()
            await asyncio.to_thread(engine.close)


class Acceptance:
    def __init__(self, api, objects, endpoint, admin_token, playback_token, sample, mime, out, run):
        self.api = api
        self.objects = objects
        self.endpoint = urlsplit(endpoint)
        self.admin = {"Authorization": "Bearer " + admin_token}
        self.playback = {"Authorization": "Bearer " + playback_token}
        self.sample = sample
        self.mime = mime
        self.out = out
        self.run = run
        self.ids = []

    def validate_url(self, url):
        origin = urlsplit(url)
        require((origin.scheme, origin.hostname, origin.port) ==
                (self.endpoint.scheme, self.endpoint.hostname, self.endpoint.port),
                "Presigned URL escaped the disposable S3 endpoint")
        return url

    async def submit(self, denoise, stats):
        started = time.perf_counter()
        response = answer(await self.api.post(f"{VOICES}/clone", headers={
            **self.admin, "Idempotency-Key": uuid4().hex,
        }, json={
            "name": "Authorized CUDA acceptance reference", "content_type": self.mime,
            "size_bytes": len(self.sample), "sha256": hashlib.sha256(self.sample).hexdigest(),
            "denoise": denoise, "consent_confirmed": True,
        }), {201}, "voice init").json()
        voice = response["id"]
        self.ids.append(voice)
        form = response["upload"]
        answer(await self.objects.post(self.validate_url(form["url"]), data=form["fields"],
                                       files={"file": ("reference", self.sample, self.mime)}),
               {200, 201, 204}, "S3 upload")
        enqueued = time.perf_counter()
        answer(await self.api.post(f"{VOICES}/{voice}/complete", headers=self.admin), {202}, "voice complete")
        stats["complete_http_ms"] = elapsed(enqueued)
        return voice, started

    async def status(self, voice):
        return answer(await self.api.get(f"{VOICES}/{voice}", headers=self.admin), {200}, "voice status").json()

    async def wait_state(self, voice, allowed, max_seconds=180):
        async with asyncio.timeout(max_seconds):
            while True:
                record = await self.status(voice)
                current = record["status"]
                if current in allowed:
                    return current
                code = record.get("error_code", "unavailable")
                require(current in {"queued", "cloning"}, f"Enrollment ended in {current} ({code})")
                await asyncio.sleep(0.025 if "cloning" in allowed else 0.1)

    async def play(self, voice, text, expected, audio=None):
        start = time.perf_counter()
        response = await self.api.get(API, params={"v": voice, "text": text}, headers=self.playback)
        duration = elapsed(start)
        answer(response, {302}, f"playback {expected}")
        require(response.headers.get("X-TTS-Cache") == expected, "Unexpected audio cache disposition")
        require(response.content == b"" and response.headers.get("Cache-Control") == "no-store",
                "Playback redirect contract changed")
        location = self.validate_url(response.headers["Location"])
        if audio is not None:
            media = answer(await self.objects.get(location), {200}, "signed playback GET")
            require(media.content and media.headers.get("Content-Type") == "audio/mpeg", "Invalid playback media")
            ranged = answer(await self.objects.get(location, headers={"Range": "bytes=0-31"}), {206}, "signed range")
            require(len(ranged.content) == 32, "Invalid S3 range length")
            with audio.open("xb") as output:
                output.write(media.content)
        return duration, text, location

    def cue(self, index, mode):
        return f"{CUES[index % len(CUES)]} Mẫu {self.run + index + mode * 100}."

    async def media_matrix(self, voice, mode, stats, label, samples):
        misses, hits = [], []
        for index in range(samples):
            cue = self.cue(index, mode)
            audio = self.out / f"{label}.mp3" if index == 0 else None
            duration, *_ = await self.play(voice, cue, "MISS", audio=audio)
            misses.append(duration)
            duration, *_ = await self.play(voice, cue, "HIT")
            hits.append(duration)
        stats["audio_miss"] = summary(misses)
        stats["audio_hit"] = summary(hits)
        stats["cold_model_profile_http_ms"] = misses[0]
        stats["warm_model_profile_http"] = summary(misses[1:])
        stats["samples_ms"] = {"miss": misses, "hit": hits}

    async def delete(self, voice):
        answer(await self.api.delete(f"{VOICES}/{voice}", headers=self.admin), {204}, "voice delete")


def read_artifacts(store, settings, record):
    blob = store.get_private(record["profile_key"], PROFILE_MAX_BYTES)
    manifest = store.get_private(record["manifest_key"], MANIFEST_MAX_BYTES)
    expected = profile_manifest(settings, record, record["profile_sha256"])
    profile = verify_profile(blob, manifest, record["profile_sha256"], expected)
    return {
        "attempts": int(record["attempt"]),
        "revision": int(record["revision"]),
        "profile_bytes": len(blob),
        "speaker_emb_shape": list(profile["speaker_emb"].shape),
        "codes_shape": list(profile["codes"].shape),
        "profile_read_verified": True,
    }


def s3_exists(store, key):
    try:
        store.client.head_object(Bucket=store.bucket, Key=key)
        return True
    except ClientError as error:
        if error.response["ResponseMetadata"]["HTTPStatusCode"] in {404, 410}:
            return False
        raise


async def gpu_log(path, stop):
    with path.open("w", encoding="utf-8") as csv:
        while not stop.is_set():
            result = await asyncio.to_thread(subprocess.run, [
                "nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits",
            ], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=5, check=True)
            csv.write(result.stdout)
            csv.flush()
            try:
                await asyncio.wait_for(stop.wait(), 0.5)
            except TimeoutError:
                pass


async def exercise(args, report, out):
    endpoint = os.environ["S3_ENDPOINT_URL"]
    redis_url = os.environ["REDIS_URL"]
    loopback(endpoint, {"http", "https"})
    loopback(redis_url, {"redis", "rediss"})
    require(bool(os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY")),
            "Provide disposable local S3 credentials")
    require(not os.environ.get("AWS_SESSION_TOKEN"), "Use local fixture credentials without an AWS session token")
    sample = args.reference.read_bytes()
    require(0 < len(sample) <= 10 * 1024**2, "Expected authorized audio up to 10 MiB")
    mime = {".wav": "audio/wav", ".mp3": "audio/mpeg"}.get(args.reference.suffix.lower())
    require(mime is not None, "Expected WAV or MP3 reference")
    tag = uuid4().hex
    namespace = "cuda-clone-" + tag
    settings = Settings(
        redis_url=redis_url, namespace=namespace, bucket=os.environ["S3_BUCKET"],
        region=os.environ.get("S3_REGION", "us-east-1"), endpoint=endpoint, s3_addressing_style="path",
        api_key=secrets.token_urlsafe(32), voice_clone_enabled=True, voice_clone_admin_secret=secrets.token_urlsafe(32),
        voice_storage_prefix=f"reference/{tag}", reconcile_ms=50, voice_upload_ttl_seconds=30,
        voice_upload_window_seconds=30,
    )
    worker = WorkerSettings(
        redis_url=redis_url, bucket=settings.bucket, region=settings.region, namespace=namespace,
        s3_endpoint=endpoint, prefix=f"audio/{tag}", voice_storage_prefix=settings.voice_storage_prefix,
        heartbeat_ms=250, heartbeat_ttl_ms=2_500, block_ms=50,
    )
    report["revisions"] = {
        "model": worker.model, "model_revision": worker.model_revision,
        "sdk_revision": worker.runtime_revision, "codec_revision": worker.codec_revision,
    }
    report["playback_deadline_ms"] = settings.timeout_ms
    app = create_app(settings)
    stats = report["workers"] = {"enrollment_a": {}, "playback_b": {}, "restarted_a": {}}
    modes = report["denoise_modes"] = {}
    run = int(tag[:5], 16)

    async with (
        app.router.lifespan_context(app),
        Redis.from_url(redis_url, decode_responses=True) as redis,
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as api,
        httpx.AsyncClient(timeout=15, trust_env=False) as objects,
    ):
        stack = Acceptance(api, objects, endpoint, settings.voice_clone_admin_secret, settings.api_key,
                           sample, mime, out, run)
        registry = app.state.voice_registry
        persisted = {}
        inspector = S3Store(worker)
        try:
            async with (
                runtime(redis, replace(worker, worker_id="a", enable_enrollment=True), stats["enrollment_a"]) as a,
                runtime(redis, replace(worker, worker_id="b", enable_clone_playback=True), stats["playback_b"]) as b,
            ):
                for mode, (label, denoise) in enumerate((("original", False), ("denoised", True))):
                    stats_mode = modes[label] = {}
                    voice, start = await stack.submit(denoise, stats_mode)
                    state = await stack.wait_state(voice, {"cloning", "ready"})
                    require(state == "cloning", "Did not observe overlapping enrollment and preset dispatch")
                    stats_mode["preset_playback_during_enrollment_ms"], *_ = await stack.play(
                        "m", stack.cue(10, mode), "MISS",
                    )
                    await stack.wait_state(voice, {"ready"})
                    stats_mode["init_to_ready_observed_ms"] = elapsed(start)
                    record = await registry.get(settings.voice_tenant, voice)
                    require(record["attempt"] == "1" and record["denoise"] == str(int(denoise)),
                            "Enrollment retried or changed denoise mode")
                    stats_mode["persisted_profile"] = await asyncio.to_thread(read_artifacts, inspector, worker, record)
                    persisted[label] = (voice, mode, record)
                    before = b.profiles
                    await stack.media_matrix(voice, mode, stats_mode, label, args.samples)
                    require(b.profiles - before == 2, "Warm synthesis downloaded the profile again")
                    stats_mode["worker_b_profile_object_downloads"] = b.profiles - before
                require(a.references == 2 and a.profiles == 0 and b.references == 0,
                        "A worker unexpectedly re-enrolled or downloaded a reference")
            for label, (voice, mode, record) in persisted.items():
                modes[label]["offline_audio_hit_ms"], *_ = await stack.play(voice, stack.cue(0, mode), "HIT")
                answer(await api.get(API, params={"v": voice, "text": stack.cue(9, mode)},
                                     headers=stack.playback), {503}, "offline uncached clone")
                await asyncio.to_thread(inspector.delete_private, record["reference_key"], True)
                require(not await asyncio.to_thread(s3_exists, inspector, record["reference_key"]),
                        "Staged reference was available at restart")

            async with runtime(redis, replace(worker, worker_id="a-restarted", enable_clone_playback=True,
                                              enable_voice_cleanup=True), stats["restarted_a"]) as restarted:
                for label, (voice, mode, record) in persisted.items():
                    before = restarted.profiles
                    duration, cue, old_url = await stack.play(
                        voice, stack.cue(8, mode), "MISS", audio=out / f"{label}-restarted.mp3",
                    )
                    modes[label]["restart_uncached_playback_ms"] = duration
                    require(restarted.profiles - before == 2 and restarted.references == 0,
                            "Restart did not use the existing immutable profile")
                    after = await registry.get(settings.voice_tenant, voice)
                    require(all(after[k] == record[k] for k in ("attempt", "revision", "profile_sha256")),
                            "Voice changed while reusing the profile")
                    await stack.delete(voice)
                    answer(await api.get(API, params={"v": voice, "text": cue}, headers=stack.playback),
                           {404}, "tombstoned clone playback")
                    listing = answer(await api.get(VOICES, headers=stack.playback), {200}, "voice catalog").json()
                    require(all(item["slug"] != voice for item in listing["voices"]), "Deleted voice remained listed")
                    async with asyncio.timeout(15):
                        while (
                            await asyncio.to_thread(s3_exists, inspector, record["profile_key"])
                            or await asyncio.to_thread(s3_exists, inspector, record["manifest_key"])
                        ):
                            await asyncio.sleep(0.25)
                    answer(await objects.get(old_url), {200}, "previously issued playback URL")
                    modes[label]["delete_gc_verified"] = True
        finally:
            try:
                for voice in stack.ids:
                    await stack.delete(voice)
            finally:
                inspector.close()


async def run(args, report):
    stop = asyncio.Event()
    sampling = asyncio.create_task(gpu_log(args.output_dir / "gpu.csv", stop))
    try:
        await exercise(args, report, args.output_dir)
        report["status"] = "passed"
    finally:
        stop.set()
        await sampling


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--consent-confirmed", action="store_true", required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Create a new private output directory")
    parser.add_argument("--samples", type=int, default=4)
    args = parser.parse_args()
    require(2 <= args.samples <= len(CUES), f"Choose 2 to {len(CUES)} samples per mode")
    args.output_dir.mkdir(mode=0o700)
    logfile = args.output_dir / "worker.log"
    logging.basicConfig(filename=logfile, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    report = {"status": "failed", "samples_per_mode": args.samples}
    started = time.perf_counter()
    try:
        asyncio.run(run(args, report))
    except ProbeFailure as error:
        report["error"] = str(error)
        raise SystemExit(str(error)) from None
    except Exception as error:
        report["error"] = type(error).__name__
        raise SystemExit(f"CUDA stack acceptance failed ({type(error).__name__})") from None
    finally:
        report["duration_ms"] = elapsed(started)
        report["metrics"] = collect([logfile], args.output_dir / "gpu.csv")
        (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("CUDA clone stack acceptance passed")


if __name__ == "__main__":
    main()
