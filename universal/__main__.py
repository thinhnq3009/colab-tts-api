import argparse
import asyncio
import logging
import os
import signal
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from redis.asyncio import Redis
from worker.config import WorkerSettings
from worker.storage import S3Store
from worker.voice_enrollment import VoiceEnrollment
from shared.voice_registry import VoiceRegistry
from shared.voices import compatibility

from . import review
from .config import cpu_runtime, engine_limits, flag, gate_pair, model_peaks, revisions
from .lifecycle import Model, ModelError
from .media import MediaCache, blocking, command
from .pipeline import Pipeline
from .queue import GPU, NAMESPACE, Queue
from .scheduler import BatchController, Scheduler, sample
from .storage import Storage
from .supervisor import Supervisor
from .translation import Translation
from .voice import Voices, enroll_with_model

LOG = logging.getLogger(__name__)


def configuration():
    settings = WorkerSettings.from_env()
    compat = compatibility(settings.model, settings.model_revision, settings.runtime_revision,
                           settings.codec_revision, settings.voice_profile_version)
    pins = revisions(compat)
    enabled = [kind for kind in GPU if flag(f"UAI_ENABLE_{kind.upper()}")]
    if not enabled or any(not pins[kind] for kind in enabled):
        raise ValueError("Enable at least one engine and configure its immutable revision")
    return settings, pins, enabled


async def verify_voices(model, scratch, *, strict=False):
    verified = {}
    for slug, info in review.VOICES.items():
        if not review.model_path(slug):
            continue
        with TemporaryDirectory(dir=scratch) as folder:
            target = Path(folder) / "probe.mp3"
            try:
                durations = await model.run({"voice": slug, "standalone": True,
                                             "cues": [{"text": "Xin chào, đây là bản thử giọng.", "path": str(target)}]})
                if len(durations) != 1 or durations[0] <= 0 or not target.stat().st_size:
                    raise ModelError("invalid_probe")
            except (ModelError, TimeoutError, OSError) as error:
                LOG.warning("voice_probe_failed voice=%s code=%s", slug,
                            str(error) if isinstance(error, ModelError) else type(error).__name__)
                if strict:
                    raise
                continue
            LOG.info("voice_probe_ok voice=%s duration_ms=%s", slug, durations[0])
            verified[slug] = info["sha256"]
    return verified


async def main_async(command_name):
    settings, pins, enabled = configuration()
    if command_name == "smoke":
        for kind in enabled:
            model = Model(kind, pins[kind])
            try:
                await model.load()
                if kind == "tts":
                    await verify_voices(model, os.getenv("UAI_SCRATCH"), strict=True)
            finally:
                await model.close()
        return
    if cpu_runtime() and flag("UAI_BENCHMARK_ONLY"):
        raise ValueError("The T4 benchmark requires a GPU")
    mode = "sequential" if cpu_runtime() else os.getenv("SCHEDULER_MODE", "parallel")
    if mode not in {"sequential", "phase", "parallel", "concurrent", "adaptive"}:
        raise ValueError("Invalid SCHEDULER_MODE")
    gpu_limit = 1 if cpu_runtime() else int(os.getenv("UAI_GPU_SLOTS", "3"))
    if not 1 <= gpu_limit <= 8:
        raise ValueError("UAI_GPU_SLOTS must be between 1 and 8")
    limits, peaks = engine_limits(), model_peaks()
    margin = float(os.getenv("UAI_VRAM_MARGIN", "0.15"))
    if (not 0.05 <= margin <= 0.5 or any(not 1 <= count <= 16 for count in limits.values())
            or any(not 256 <= peak <= 15360 for peak in peaks.values())):
        raise ValueError("Invalid resource configuration")
    if flag("UAI_BENCHMARK_ONLY"):
        # Experimental concurrency requires a dedicated ephemeral local Redis on the T4.
        if urlsplit(settings.redis_url).hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Benchmark Redis must be local")
        pair = tuple(sorted(os.getenv("UAI_CONCURRENT_PAIR", "ocr,stt").split(","))) if mode in {"concurrent", "adaptive"} else ()
        if pair and (len(set(pair)) != 2 or not set(pair) <= set(enabled)):
            raise ValueError("Invalid benchmark pair")
    elif mode in {"concurrent", "adaptive"}:
        pair = gate_pair(mode, pins, peaks)
    else:
        pair = ()
    if pair or flag("UAI_BENCHMARK_ONLY"):
        gpu = command(["nvidia-smi", "--id=0", "--query-gpu=name", "--format=csv,noheader"],
                      capture=True, timeout=5).decode().strip()
        if gpu not in {"Tesla T4", "NVIDIA T4"}:
            raise ValueError("Concurrent mode qualification requires a T4")
    models = {kind: Model(kind, pins[kind], load_timeout=int(os.getenv("UAI_LOAD_TIMEOUT", "900")),
                          inference_timeout=int(os.getenv("UAI_INFERENCE_TIMEOUT", "180"))) for kind in enabled}
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    scratch = Path(os.getenv("UAI_SCRATCH", "/content/uai-scratch"))
    scratch.mkdir(parents=True, exist_ok=True)
    os.environ["UAI_SCRATCH"] = str(scratch)
    redis = Redis.from_url(settings.redis_url, decode_responses=True, socket_timeout=2, socket_connect_timeout=2)
    store_settings = settings
    if mode == "parallel":
        store_settings = replace(settings, concurrency=max(settings.concurrency, gpu_limit + 2))
    s3 = S3Store(store_settings)
    try:
        enrollment = None
        if flag("UAI_ENABLE_VOICE_CLONE"):
            if ("tts" not in models or flag("UAI_BENCHMARK_ONLY")
                    or (settings.model_device == "cpu" and not settings.universal_cpu)):
                raise ValueError("Batch voice enrollment requires a Universal TTS engine outside benchmarks")
            registry = VoiceRegistry(redis, settings.namespace)
            await registry.setup(pins["tts"])
            infer = partial(enroll_with_model, models["tts"], settings.clone_timeout_ms / 1_000)
            enrollment = VoiceEnrollment(settings, registry, s3, infer)
        if flag("UAI_BENCHMARK_ONLY"):
            marker = os.getenv("UAI_BENCHMARK_MARKER")
            if not marker or await redis.get(NAMESPACE + "benchmark") != marker:
                raise ValueError("Benchmark requires the harness' disposable Redis")
        if command_name == "check":
            await redis.ping()
            if probe_key := os.getenv("UAI_S3_PROBE_KEY"):
                await blocking(s3.client.head_object, Bucket=settings.bucket, Key=probe_key)
            else:
                await blocking(s3.client.head_bucket, Bucket=settings.bucket)
            print(sample(scratch))
            return
        with TemporaryDirectory(prefix="media-", dir=scratch) as temp:
            capacity = int(os.getenv("UAI_MIN_DISK_MIB", "2048")) * 1024**2
            queue = Queue(redis)
            if "tts" in models:
                queue.voice_models = await verify_voices(models["tts"], scratch)
            storage = Storage(s3.client, s3.bucket)
            pipeline = Pipeline(queue, storage, MediaCache(Path(temp), storage, capacity),
                                Voices(redis, s3, settings), Translation(), pins)
            scheduler = Scheduler(mode, models, BatchController(limits, mode == "adaptive"), peaks, pair, scratch,
                                  margin=margin, minimum_disk=capacity, gpu_limit=gpu_limit,
                                  minimum_ram=int(os.getenv("UAI_MIN_RAM_MIB", "1024"))*1024**2,
                                  quantum=float(os.getenv("UAI_PHASE_QUANTUM", "60")),
                                  max_wait=float(os.getenv("UAI_MAX_WAIT", "120")))
            supervisor = Supervisor(queue, scheduler, pipeline, enrollment=enrollment,
                                    lease_ms=int(os.getenv("UAI_LEASE_MS", "45000")),
                                    heartbeat_ms=int(os.getenv("UAI_HEARTBEAT_MS", "5000")),
                                    drain=int(os.getenv("UAI_DRAIN_SECONDS", "30")))
            await supervisor.run(stop)
    finally:
        await redis.aclose()
        s3.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("serve", "check", "smoke"), nargs="?", default="serve")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not flag("UAI_WORKER_ENABLED"):
        parser.error("UAI_WORKER_ENABLED=1 is required")
    try:
        mode = os.getenv("WORKER_MODE", "batch")
        if mode == "live":
            if args.command != "serve":
                parser.error("Use batch mode for Universal Worker diagnostics")
            os.execv(sys.executable, [sys.executable, "-m", "worker"])
        if mode != "batch":
            parser.error("Invalid WORKER_MODE")
        asyncio.run(main_async(args.command))
    except Exception as error:
        LOG.error("worker_stopped kind=%s", type(error).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
