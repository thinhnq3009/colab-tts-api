"""Run the same private S3 fixtures against four T4 scheduler modes."""
import argparse
import asyncio
import csv
import json
import os
import random
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from redis.asyncio import Redis
from redis.exceptions import RedisError

from .__main__ import configuration
from .config import flag, model_peaks, qualification_id
from .media import command
from .queue import NAMESPACE, Queue
from .storage import digest

MODES = ("sequential", "phase", "concurrent", "adaptive")
TERMINAL = {"SUCCEEDED", "FAILED", "CANCELLED"}


def port():
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        return server.getsockname()[1]


def percentile(values, probability):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[round((len(ordered)-1)*probability)]


async def wait_redis(redis, process):
    until = time.monotonic() + 10
    while time.monotonic() < until and process.poll() is None:
        try:
            if await redis.ping():
                return
        except RedisError:
            await asyncio.sleep(0.1)
    raise RuntimeError("benchmark_redis_unavailable")


async def wave(queue, redis, worker, fixtures, revisions, timeout, label):
    started = time.monotonic()
    before = json.loads(await redis.get(NAMESPACE+"heartbeat") or "{}")
    ids = {}
    # The worker can admit only eight outstanding jobs per tenant. Feed remaining
    # fixtures when capacity returns, preserving the same submission order.
    pending = list(fixtures)
    seen = {}
    peaks = {"vram_mib": 0, "ram_bytes": 0}
    samples = []
    while pending or len(seen) < len(ids):
        if worker.poll() is not None or time.monotonic() - started >= timeout:
            raise RuntimeError("benchmark_worker_exit_or_deadline")
        while pending:
            fixture = pending[0]
            spec = {**fixture["spec"], "revisions": revisions}
            result = await queue.submit(fixture["tenant"], uuid4().hex, spec, ttl=timeout * 1000)
            if result[0] == "capacity":
                break
            if result[0] != "created":
                raise RuntimeError("benchmark_fixture_rejected")
            ids[result[1]] = (fixture["tenant"], fixture["name"])
            pending.pop(0)
        for job_id in ids.keys() - seen.keys():
            tenant, name = ids[job_id]
            job, stages, _ = await queue.status(job_id, tenant)
            if job["state"] in TERMINAL:
                last = stages[job["order"][-1]]
                seen[job_id] = {"name": name, "state": job["state"], "error": job.get("error"),
                                "elapsed_ms": job["finished_at"]-job["created_at"],
                                "output": last.get("output"), "stages": {
                                    kind: {"output": stage.get("output"),
                                           "ms": stage["finished_at"] - stage["first_started_at"]
                                           if stage.get("first_started_at") and stage.get("finished_at") else None,
                                           "retries": stage.get("retries", 0)}
                                    for kind, stage in stages.items()}}
        heartbeat = json.loads(await redis.get(NAMESPACE + "heartbeat") or "{}")
        resource = heartbeat.get("resources", {})
        if resource:
            peaks["vram_mib"] = max(peaks["vram_mib"], resource["used"])
            peaks["ram_bytes"] = max(peaks["ram_bytes"], resource["ram_used"])
            samples.append(resource)
        await asyncio.sleep(0.5)
    wall = time.monotonic() - started
    await asyncio.sleep(float(os.getenv("UAI_HEARTBEAT_MS", "5000"))/1000 + .5)
    after = json.loads(await redis.get(NAMESPACE + "heartbeat") or "{}")
    def count(key):
        return after.get("counters", {}).get(key, 0) - before.get("counters", {}).get(key, 0)
    def model_delta(key):
        return {kind: value - before.get(key, {}).get(kind, 0)
                for kind, value in after.get(key, {}).items()}
    videos = [item["output"]["duration_ms"] for item in seen.values()
              if item["state"] == "SUCCEEDED" and "duration_ms" in item["output"]]
    latencies = [item["elapsed_ms"] for item in seen.values() if item["state"] == "SUCCEEDED"]
    return {"temperature": label, "seconds": wall, "jobs": list(seen.values()),
            "video_minutes_per_hour": sum(videos)*.06/wall, "completed_videos": len(videos),
            "p50_ms": percentile(latencies, .5), "p95_ms": percentile(latencies, .95),
            "oom": count("oom"), "retries": sum(stage["retries"] for item in seen.values()
                                               for stage in item["stages"].values()),
            "engine_stages_per_hour": {kind: count(kind+"_finished")*3600/wall for kind in ("ocr", "stt", "tts")},
            "engine_checkpoint_units_per_hour": {
                kind: count(kind+"_checkpoint_units")*3600/wall for kind in ("ocr", "stt", "tts")},
            "model_loading_seconds": model_delta("model_loading_seconds"),
            "model_evictions": model_delta("model_evictions"),
            "gpu_utilization_mean": statistics.mean(s["utilization"] for s in samples) if samples else None,
            "cpu_utilization_mean": statistics.mean(s["cpu"] for s in samples) if samples else None,
            **peaks}


async def trial(mode, index, root, fixtures, pins, timeout):
    run_dir = root / f"{index:02d}-{mode}"
    run_dir.mkdir()
    redis_port = port()
    url = f"redis://127.0.0.1:{redis_port}/0"
    env = {**os.environ, "UAI_BENCHMARK_ONLY": "1", "UAI_ENABLE_VOICE_CLONE": "0",
           "UAI_BENCHMARK_MARKER": uuid4().hex,
           "REDIS_URL": url, "WORKER_MODE": "batch", "SCHEDULER_MODE": mode,
           "UAI_LOCAL_CACHE": str(run_dir / "models"), "UAI_SCRATCH": str(run_dir / "scratch")}
    # Clone fixtures can supply a private snapshot of existing registry hashes. The snapshot
    # is restored only into this disposable Redis, using the source profile's staging S3 keys.
    with (run_dir / "redis.log").open("w") as redis_log, (run_dir / "worker.log").open("w") as log:
        service = subprocess.Popen(
            ["redis-server", "--bind", "127.0.0.1", "--port", str(redis_port), "--save", "", "--appendonly", "no"],
            cwd=run_dir, stdout=redis_log, stderr=subprocess.STDOUT,
        )
        worker = None
        async with Redis.from_url(url, decode_responses=True) as redis:
            try:
                await wait_redis(redis, service)
                await redis.set(NAMESPACE+"benchmark", env["UAI_BENCHMARK_MARKER"])
                for fixture in fixtures:
                    record = fixture.get("voice_record")
                    if record:
                        voice = fixture["spec"]["voice"]
                        ns = env.get("REDIS_NAMESPACE", "tts")
                        key = f"{ns}:voices:{fixture['tenant']}:{voice['id']}"
                        if voice["registry_key"] != key:
                            raise ValueError("benchmark_voice_namespace")
                        await redis.hset(key, mapping=record)
                worker = subprocess.Popen([sys.executable, "-m", "universal", "serve"], env=env,
                                          stdout=log, stderr=subprocess.STDOUT)
                queue = Queue(redis)
                rows = []
                for label in ("cold", "warm"):
                    rows.append(await wave(queue, redis, worker, fixtures, pins, timeout, label))
                return rows
            finally:
                if worker is not None and worker.poll() is None:
                    worker.terminate()
                    try:
                        worker.wait(timeout=45)
                    except subprocess.TimeoutExpired:
                        worker.kill()
                        worker.wait(timeout=10)
                service.terminate()
                service.wait(timeout=10)


def summary(report):
    lines = ["| Mode | Run | Median seconds | Median video min/hour | Peak VRAM MiB | OOM |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for mode in MODES:
        for temperature in ("cold", "warm"):
            group = [r for r in report["runs"] if r["mode"] == mode and r["temperature"] == temperature]
            if group:
                seconds = statistics.median(r["seconds"] for r in group)
                throughput = statistics.median(r["video_minutes_per_hour"] for r in group)
                peak = max(r["vram_mib"] for r in group)
                oom = sum(r["oom"] for r in group)
                lines.append(f"| {mode} | {temperature} | {seconds:.2f} | {throughput:.2f} | {peak} | {oom} |")
    return "\n".join(lines) + "\n"


async def benchmark(args):
    _, pins, enabled = configuration()
    if len(enabled) != 3 or not pins["translate"] or args.repeats < 3:
        raise ValueError("Enable all engines and translation, with at least three repeats")
    gpu = command(["nvidia-smi", "--id=0", "--query-gpu=name", "--format=csv,noheader"],
                  capture=True, timeout=5).decode().strip()
    if gpu not in {"Tesla T4", "NVIDIA T4"} or shutil.which("redis-server") is None:
        raise ValueError("A T4 and redis-server are required")
    fixtures = json.loads(args.fixture.read_text(encoding="utf-8"))
    if (len(fixtures) < 12 or {f["spec"]["source_mode"] for f in fixtures} != {"ocr", "stt", "hybrid"}
            or any(f["spec"]["output"] != "video" for f in fixtures)):
        raise ValueError("Use at least 12 video fixtures covering OCR, STT and hybrid")
    pair = tuple(sorted(os.getenv("UAI_CONCURRENT_PAIR", "ocr,stt").split(",")))
    report = {"gpu": "Tesla T4", "fixture_sha256": digest(args.fixture), "revisions": pins,
              "configuration": qualification_id(pins, model_peaks(), pair), "pair": pair, "runs": [],
              "cold": "fresh SSD cache; shared persistent Drive cache",
              "warm": "repeat workload in the same process with SSD cache and current model residency"}
    args.out.mkdir(parents=True, exist_ok=False)
    order = list(MODES) * args.repeats
    random.Random(args.seed).shuffle(order)
    for index, mode in enumerate(order):
        with tempfile.TemporaryDirectory(prefix="uai-bench-", dir=os.getenv("UAI_SCRATCH")) as temp:
            temp = Path(temp)
            try:
                rows = await trial(mode, index, temp, fixtures, pins, args.timeout)
                for row in rows:
                    report["runs"].append({"mode": mode, "repeat": index, **row})
                (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                (args.out / "comparison.md").write_text(summary(report), encoding="utf-8")
                fields = ["mode", "repeat", "temperature", "seconds", "video_minutes_per_hour",
                          "p50_ms", "p95_ms", "vram_mib", "ram_bytes", "gpu_utilization_mean",
                          "cpu_utilization_mean", "completed_videos", "oom", "retries"]
                with (args.out / "runs.csv").open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fields, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(report["runs"])
            finally:
                for path in temp.glob("*/*.log"):
                    shutil.copyfile(path, args.out / f"{mode}-{index}-{path.name}")


def qualify(args):
    report = json.loads(args.report.read_text(encoding="utf-8"))
    review = json.loads(args.review.read_text(encoding="utf-8"))
    metrics = {"ocr_cer", "stt_cer", "cue_timing_error_ms", "tts_overrun_rate", "video_decode"}
    if (review.get("report_sha256") != digest(args.report) or review.get("quality_pass") is not True
            or not metrics <= set(review.get("metrics", {}))):
        raise ValueError("A passing quality review tied to the raw report is required")
    cold = {mode: [r for r in report["runs"] if r["mode"] == mode and r["temperature"] == "cold"] for mode in MODES}
    warm = {mode: [r for r in report["runs"] if r["mode"] == mode and r["temperature"] == "warm"] for mode in MODES}
    runs = min(len(rows) for groups in (cold, warm) for rows in groups.values())
    gains = []
    for groups in (cold, warm):
        baseline = statistics.median(r["video_minutes_per_hour"] for r in groups["phase"])
        candidate = statistics.median(r["video_minutes_per_hour"] for r in groups["concurrent"])
        gains.append(candidate/baseline - 1 if baseline else 0)
    qualified = [r for r in report["runs"] if r["mode"] in {"concurrent", "adaptive"}]
    oom = sum(r["oom"] for r in qualified)
    if (runs < 3 or oom or min(gains) < .10 or report["gpu"] != "Tesla T4"
            or any(any(job["state"] != "SUCCEEDED" for job in r["jobs"]) for r in report["runs"])):
        raise ValueError("T4 throughput, reliability or repeat threshold not met")
    evidence = {key: report[key] for key in ("gpu", "fixture_sha256", "configuration")}
    evidence.update(oom=oom, median_gain=min(gains), quality_pass=True, runs_per_mode=runs,
                    report_sha256=digest(args.report))
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(evidence, handle, indent=2)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--fixture", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--repeats", type=int, default=3)
    run.add_argument("--seed", type=int, default=23)
    run.add_argument("--timeout", type=int, default=7200)
    gate = commands.add_parser("qualify")
    gate.add_argument("--report", type=Path, required=True)
    gate.add_argument("--review", type=Path, required=True)
    gate.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not flag("UAI_WORKER_ENABLED"):
        parser.error("UAI_WORKER_ENABLED=1 is required")
    if args.command == "run":
        asyncio.run(benchmark(args))
    else:
        qualify(args)


if __name__ == "__main__":
    main()
