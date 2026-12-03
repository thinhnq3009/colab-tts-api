"""Staging HTTP probes for a deployed dispatcher, Redis, S3 and TTS workers.

Run with Python and requirements-test.txt. Only the supplied staging endpoint is
used for TTS requests. AWS signatures, auth headers and response bodies are kept
out of the report. Fault injection and checks of service internals are separate.
"""

import argparse
import asyncio
import json
import math
import os
import re
import ssl
import time
from collections import Counter
from datetime import datetime, timezone
from itertools import count
from pathlib import Path
from urllib.parse import parse_qs, urlsplit, urlunsplit
from uuid import uuid4

import httpx


PROMPTS = (
    "Xin chào các bạn. Chúng ta bắt đầu nhé!",
    "Đúng rồi, câu trả lời của bạn rất chính xác.",
    "Hãy chọn một trong ba đáp án trên màn hình.",
    "Chỉ còn mười giây nữa để hoàn thành câu hỏi này.",
    "Đội màu xanh đang dẫn trước với năm điểm.",
    "Mời người chơi tiếp theo chuẩn bị sẵn sàng.",
)


class ProbeFailure(Exception):
    pass


def require(condition, message):
    if not condition:
        raise ProbeFailure(message)


def percentile(samples, fraction):
    return round(sorted(samples)[math.ceil(len(samples) * fraction) - 1], 1)


def summary(samples):
    return {
        "samples": len(samples),
        "p50_ms": percentile(samples, 0.50),
        "p95_ms": percentile(samples, 0.95),
        "max_ms": round(max(samples), 1),
    }


def cue(run_id, name, index):
    return f"{PROMPTS[index % len(PROMPTS)]} Mẫu {run_id} {name} {index}."


class Staging:
    def __init__(self, http, base_url, run_id, api_key):
        self.http = http
        self.base_url = base_url.rstrip("/")
        self.run_id = run_id
        self.api_headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    async def health(self, workers_expected):
        live = await self.http.get(self.base_url + "/health/live")
        ready = await self.http.get(self.base_url + "/health/ready")
        require(live.status_code == 200 and live.json().get("status") == "ok", "Live health failed")
        require(ready.status_code == 200 and ready.json().get("status") == "ok", "Ready health failed")
        workers_available = ready.json().get("workers_available")
        require(workers_available is workers_expected, f"Expected workers_available={workers_expected}")

    async def playback(self, name, index=0, **options):
        params = {
            "text": cue(self.run_id, name, index),
            "v": "f" if index % 2 == 0 else "m",
            "rate": "1.0",
        }
        params.update(options)
        started = time.perf_counter()
        response = await self.http.get(self.base_url + "/api/tts", params=params, headers=self.api_headers)
        return response, 1000 * (time.perf_counter() - started)

    def redirect(self, response, expected_cache=None):
        require(response.status_code == 302, f"Expected 302, got HTTP {response.status_code}")
        require(response.content == b"", "302 contains a response body")
        require(response.headers.get("Cache-Control") == "no-store", "302 is missing no-store")
        require(bool(response.headers.get("X-Request-Id")), "302 is missing request ID")
        cache = response.headers.get("X-TTS-Cache")
        require(cache in {"HIT", "MISS"}, "302 is missing cache status")
        if expected_cache is not None:
            require(cache == expected_cache, f"Expected {expected_cache}, got {cache}")
        signed = urlsplit(response.headers.get("Location", ""))
        hostname = signed.hostname or ""
        require(signed.scheme == "https" and not signed.username and not signed.password, "Expected signed HTTPS URL")
        aws_service_labels = hostname.split(".")
        require(hostname.endswith((".amazonaws.com", ".amazonaws.com.cn")) and any(
            label == "s3" or label.startswith("s3-") for label in aws_service_labels
        ),
                "Expected S3 URL on an AWS endpoint")
        fields = parse_qs(signed.query)
        require(all(fields.get(key) for key in ("X-Amz-Signature", "X-Amz-Expires", "X-Amz-Credential")),
                "Expected a SigV4 signature")
        return signed

    async def media(self, signed, *, check_unsigned=False):
        response = await self.http.get(signed.geturl(), headers={"Range": "bytes=0-31"})
        require(response.status_code == 206, f"Signed range GET returned HTTP {response.status_code}")
        require(response.headers.get("Content-Type", "").split(";")[0] == "audio/mpeg", "Unexpected media type")
        require(len(response.content) == 32 and response.headers.get("Content-Range", "").startswith("bytes 0-31/"),
                "Unexpected byte range")
        require(response.content.startswith(b"ID3") or response.content[0] == 255 and response.content[1] & 224 == 224,
                "MP3 header not found")
        if check_unsigned:
            unsigned = urlunsplit((signed.scheme, signed.netloc, signed.path, "", ""))
            denied = await self.http.get(unsigned, headers={"Range": "bytes=0-31"})
            require(denied.status_code in {403, 404}, f"Unsigned GET returned HTTP {denied.status_code}")


async def smoke(staging):
    await staging.health(workers_expected=True)
    miss, miss_ms = await staging.playback("playback")
    signed = staging.redirect(miss, "MISS")
    await staging.media(signed, check_unsigned=True)
    hit, hit_ms = await staging.playback("playback")
    require(staging.redirect(hit, "HIT").path == signed.path, "Cache hit changed the object key")
    return {"miss_ms": round(miss_ms, 1), "hit_ms": round(hit_ms, 1), "signed_range": 206}


async def offline(staging):
    await staging.health(workers_expected=False)
    hit, elapsed = await staging.playback("playback")
    await staging.media(staging.redirect(hit, "HIT"))
    miss, _ = await staging.playback("playback", v="m")
    require(miss.status_code == 503, f"Different voice without a worker returned HTTP {miss.status_code}")
    return {"offline_hit_ms": round(elapsed, 1), "other_voice_status": miss.status_code}


async def cors(staging):
    origin = "https://staging-cross-origin.example"
    target = staging.base_url + "/api/tts"
    preflight = await staging.http.options(target, headers={
        "Origin": origin,
        "Access-Control-Request-Method": "GET",
        "Access-Control-Request-Headers": "Authorization, Range",
    })
    require(preflight.status_code == 200, "Dispatcher CORS preflight failed")
    require(preflight.headers.get("Access-Control-Allow-Origin") == "*", "Dispatcher preflight origin mismatch")
    allowed_headers = {value.strip().lower() for value in preflight.headers["Access-Control-Allow-Headers"].split(",")}
    require({"authorization", "range"} <= allowed_headers, "Required preflight headers are missing")
    answer = await staging.http.get(target, params={"text": cue(staging.run_id, "playback", 0), "v": "f", "rate": "1.0"},
                                    headers={**staging.api_headers, "Origin": origin})
    signed = staging.redirect(answer, "HIT")
    require(answer.headers.get("Access-Control-Allow-Origin") == "*", "Dispatcher redirect origin mismatch")
    require("Access-Control-Allow-Credentials" not in answer.headers, "Dispatcher allows credentialed CORS")
    media = await staging.http.get(signed.geturl(), headers={"Origin": origin, "Range": "bytes=0-31"})
    require(media.status_code == 206, "S3 CORS Range request failed")
    require(media.headers.get("Access-Control-Allow-Origin") == "*", "S3 response origin mismatch")
    return {"dispatcher_preflight": 200, "dispatcher_redirect": 302, "s3_range": 206, "origins": "*"}


async def burst(staging, check_parallel):
    replies = await asyncio.gather(*(staging.playback("burst") for _ in range(20)))
    status_counts = Counter(response.status_code for response, _ in replies)
    require(status_counts == {302: 20}, f"Burst HTTP statuses: {dict(sorted(status_counts.items()))}")
    signed = [staging.redirect(response) for response, _ in replies]
    require(len({(item.hostname, item.path) for item in signed}) == 1, "Identical calls returned different objects")
    request_ids = {response.headers["X-Request-Id"] for response, _ in replies}
    require(len(request_ids) == len(replies), "HTTP requests must have independent request IDs")
    counts = Counter(response.headers["X-TTS-Cache"] for response, _ in replies)
    require(counts["MISS"] >= 1, "Expected an uncached burst cue")
    await staging.media(signed[0])
    result = {"single_object_redirects": len(replies), "cache": counts,
              "redirect_latency": summary([elapsed for _, elapsed in replies])}
    if not check_parallel:
        return result
    distinct = await asyncio.gather(*(staging.playback("parallel", index) for index in range(2)))
    distinct_urls = [staging.redirect(response, "MISS") for response, _ in distinct]
    require(len({item.path for item in distinct_urls}) == 2, "Distinct cues returned the same object")
    await asyncio.gather(*(staging.media(item) for item in distinct_urls))
    return {**result, "distinct_objects": 2}


async def expiry(staging, wait_limit):
    await staging.health(workers_expected=True)
    miss, _ = await staging.playback("expiry")
    signed = staging.redirect(miss, "MISS")
    await staging.media(signed, check_unsigned=True)
    async with staging.http.stream("GET", signed.geturl()) as response:
        require(response.status_code == 200, f"Signed direct GET returned HTTP {response.status_code}")
        require(response.headers.get("Content-Type", "").split(";")[0] == "audio/mpeg", "Unexpected media type")
    query = parse_qs(signed.query)
    try:
        signed_at = datetime.strptime(query["X-Amz-Date"][0], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        ttl = int(query["X-Amz-Expires"][0])
    except (KeyError, ValueError):
        raise ProbeFailure("Signed GET has invalid expiry fields") from None
    wait = max(0, signed_at.timestamp() + ttl - time.time() + 2)
    require(wait <= wait_limit, "Signature lifetime exceeds the expiry probe wait limit")
    await asyncio.sleep(wait)
    expired = await staging.http.get(signed.geturl(), headers={"Range": "bytes=0-31"})
    require(expired.status_code == 403, f"Expired GET returned HTTP {expired.status_code}")
    fresh, _ = await staging.playback("expiry")
    fresh_url = staging.redirect(fresh, "HIT")
    require(fresh_url.path == signed.path and fresh_url.query != signed.query, "Cache hit did not refresh signature")
    await staging.media(fresh_url)
    return {"signed_get": 200, "signed_range": 206, "expired_get": 403, "signed_ttl_seconds": ttl}


async def sample(staging, output, index):
    hit, _ = await staging.playback("benchmark", index)
    signed = staging.redirect(hit, "HIT")
    media = await staging.http.get(signed.geturl())
    require(media.status_code == 200, f"Signed media GET returned HTTP {media.status_code}")
    require(media.headers.get("Content-Type") == "audio/mpeg", "Unexpected sample media type")
    with output.open("xb") as destination:
        destination.write(media.content)
    return {"transcript": cue(staging.run_id, "benchmark", index), "bytes": len(media.content),
            "voice": "f" if index % 2 == 0 else "m"}


async def benchmark(staging, samples, duration=0, interval=0):
    timings = {"miss_redirect": [], "hit_redirect": [], "s3_range": []}
    statuses = Counter()
    failures = Counter()
    start = time.monotonic()
    for index in count() if duration else range(samples):
        started = time.monotonic()
        if duration and started >= start + duration:
            break
        try:
            miss, elapsed = await staging.playback("benchmark", index)
            statuses[f"miss_{miss.status_code}"] += 1
            signed = staging.redirect(miss, "MISS")
            timings["miss_redirect"].append(elapsed)
            hit, elapsed = await staging.playback("benchmark", index)
            statuses[f"hit_{hit.status_code}"] += 1
            require(staging.redirect(hit, "HIT").path == signed.path, "Cache hit changed the object key")
            timings["hit_redirect"].append(elapsed)
            media_start = time.perf_counter()
            await staging.media(signed)
            timings["s3_range"].append(1000 * (time.perf_counter() - media_start))
        except ProbeFailure as error:
            failures[str(error)] += 1
        except httpx.HTTPError as error:
            failures[type(error).__name__] += 1
        if duration:
            print(json.dumps({"elapsed_seconds": round(time.monotonic() - start, 1), "completed": index + 1,
                              "miss_302": statuses["miss_302"], "failures": sum(failures.values())}), flush=True)
            await asyncio.sleep(max(0, min(started + interval, start + duration) - time.monotonic()))
    return {
        "duration_seconds": round(time.monotonic() - start, 1),
        "statuses": statuses,
        "failures": failures,
        "latency": {name: summary(values) for name, values in timings.items() if values},
    }


async def main(args):
    verify = ssl.create_default_context()
    if args.ca_file:
        verify.load_verify_locations(cafile=args.ca_file)
    async with httpx.AsyncClient(timeout=8, follow_redirects=False, trust_env=False, verify=verify,
                                 limits=httpx.Limits(max_connections=25)) as http:
        staging = Staging(http, args.base_url, args.run_id, os.getenv("TTS_PROBE_API_KEY"))
        if args.scenario == "smoke":
            return await smoke(staging)
        if args.scenario == "offline":
            return await offline(staging)
        if args.scenario == "cors":
            return await cors(staging)
        if args.scenario == "burst":
            return await burst(staging, args.check_parallel)
        if args.scenario == "expiry":
            return await expiry(staging, args.seconds)
        if args.scenario == "sample":
            return await sample(staging, args.output, args.index)
        if args.scenario == "benchmark":
            return await benchmark(staging, args.samples)
        return await benchmark(staging, args.samples, args.seconds, args.interval)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=("smoke", "offline", "cors", "burst", "expiry", "sample", "benchmark", "soak"))
    parser.add_argument("--base-url", required=True, help="HTTPS staging origin, without a path")
    parser.add_argument("--ca-file", help="PEM file for the staging CA, if private")
    parser.add_argument("--run-id", default=uuid4().hex[:8], help="Reuse smoke run ID for the offline probe")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--index", type=int, default=0, help="Benchmark cue to save with the sample scenario")
    parser.add_argument("--output", type=Path, help="New local MP3 output for the sample scenario")
    parser.add_argument("--check-parallel", action="store_true", help="Also send distinct cues when two workers are ready")
    parser.add_argument("--seconds", type=int, help="Soak duration (default 7200) or expiry wait limit (default 600)")
    parser.add_argument("--interval", type=float, default=30, help="Soak seconds between new cues")
    args = parser.parse_args()
    if args.seconds is None:
        args.seconds = 600 if args.scenario == "expiry" else 7200
    url = urlsplit(args.base_url)
    if url.scheme != "https" or not url.hostname or url.username or url.password or url.path not in ("", "/") or url.query or url.fragment:
        parser.error("base URL must be an HTTPS origin without credentials, path, query or fragment")
    if not re.fullmatch(r"[a-zA-Z0-9-]{1,32}", args.run_id):
        parser.error("run ID must contain 1–32 letters, digits or hyphens")
    if args.samples < 1 or args.seconds < 1 or not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("samples, seconds and interval must be positive")
    if args.scenario == "sample" and (args.index < 0 or args.output is None or args.output.suffix.lower() != ".mp3"):
        parser.error("sample requires a nonnegative index and an MP3 output path")
    report = {"started_utc": datetime.now(timezone.utc).isoformat(), "scenario": args.scenario, "run_id": args.run_id}
    try:
        report.update(asyncio.run(main(args)))
    except ProbeFailure as error:
        report["failures"] = {str(error): 1}
    except (httpx.HTTPError, OSError, ValueError) as error:
        report["failures"] = {type(error).__name__: 1}
    print(json.dumps(report, indent=2))
    return bool(report.get("failures"))


if __name__ == "__main__":
    raise SystemExit(cli())
