"""Fault probes for the dedicated AWS staging namespace using a synthetic MP3.

Run inside a disposable container on the staging Compose network. Mount an MP3
and use STS PutObject credentials for the staging prefix. Worker processes use
the production Redis queue protocol, while inference and encoding are bypassed.
"""

import argparse
import asyncio
import base64
import hashlib
import json
import multiprocessing
import os
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from queue import Empty
from urllib.parse import urlencode, urlsplit
from uuid import uuid4

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from redis.asyncio import Redis

from shared.queue import Queue


BASE = "http://dispatcher:8080"
NAMESPACE = "tts:staging"
PREFIX = "tts/staging/audio"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def request(path, *, direct=False, ranged=False):
    url = path if direct else BASE + path
    headers = {}
    if not direct and (key := os.getenv("TTS_API_KEY")):
        headers["Authorization"] = "Bearer " + key
    if ranged:
        headers["Range"] = "bytes=0-31"
    try:
        with urllib.request.build_opener(NoRedirect()).open(urllib.request.Request(url, headers=headers), timeout=7) as resp:
            return resp.status, resp.headers, resp.read(4096)
    except urllib.error.HTTPError as error:
        return error.code, error.headers, error.read(4096)


async def playback(text):
    return await asyncio.to_thread(request, "/api/tts?" + urlencode({"text": text, "v": "f"}))


async def open_playback(text):
    reader, writer = await asyncio.open_connection("dispatcher", 8080)
    query = urlencode({"text": text, "v": "f"})
    headers = [f"GET /api/tts?{query} HTTP/1.1", "Host: dispatcher:8080", "Connection: close"]
    if key := os.getenv("TTS_API_KEY"):
        headers.append(f"Authorization: Bearer {key}")
    writer.write(("\r\n".join(headers) + "\r\n\r\n").encode())
    await writer.drain()
    return reader, writer


async def abort_playback(text):
    _, writer = await open_playback(text)
    await asyncio.sleep(0.1)
    writer.close()
    await writer.wait_closed()


async def playback_status(text):
    reader, writer = await open_playback(text)
    try:
        async with asyncio.timeout(7):
            response_head = await reader.readuntil(b"\r\n\r\n")
        status_line, *headers = response_head.lower().split(b"\r\n")
        return int(status_line.split()[1]), any(header.startswith(b"retry-after:") for header in headers)
    finally:
        writer.close()
        await writer.wait_closed()


def assert_redirect(reply, cache=None):
    status, headers, body = reply
    assert status == 302, f"Expected 302, got {status}"
    assert body == b"" and headers.get("Cache-Control") == "no-store"
    if cache:
        assert headers.get("X-TTS-Cache") == cache
    url = headers["Location"]
    assert urlsplit(url).hostname.endswith(".amazonaws.com")
    return url


def assert_s3_range(url):
    status, headers, body = request(url, direct=True, ranged=True)
    assert status == 206 and len(body) == 32 and headers.get_content_type() == "audio/mpeg"


def redis_client(worker=False):
    url = urlsplit(os.environ["REDIS_URL"])
    if worker:
        worker_env = Path("/run/qa/worker.env").read_text().splitlines()
        value = next(line.removeprefix("REDIS_URL=") for line in worker_env if line.startswith("REDIS_URL="))
        worker_url = urlsplit(value)
        url = url._replace(netloc=f"{worker_url.username}:{worker_url.password}@{url.hostname}:{url.port}")
    return Redis.from_url(url.geturl(), decode_responses=True, socket_timeout=2,
                          socket_connect_timeout=2)


class FixtureUpload:
    def __init__(self, creds_path, media_path):
        access = json.loads(Path(creds_path).read_text())["Credentials"]
        self.s3 = boto3.client(
            "s3", region_name=os.environ["S3_REGION"], aws_access_key_id=access["AccessKeyId"],
            aws_secret_access_key=access["SecretAccessKey"], aws_session_token=access["SessionToken"],
            config=Config(signature_version="s3v4", connect_timeout=2, read_timeout=2,
                          retries={"total_max_attempts": 1}),
        )
        self.bucket = os.environ["S3_BUCKET"]
        self.data = Path(media_path).read_bytes()
        self.checksum = base64.b64encode(hashlib.sha256(self.data).digest()).decode("ascii")

    def put(self, key):
        response = self.s3.put_object(
            Bucket=self.bucket, Key=key, Body=self.data, ContentType="audio/mpeg", IfNoneMatch="*",
            ChecksumSHA256=self.checksum,
        )
        assert response.get("ChecksumSHA256") == self.checksum


def object_key(claim):
    return f"{PREFIX}/{claim.digest}/{claim.token}.mp3"


async def heartbeat(queue, name):
    while True:
        await asyncio.sleep(0.4)
        await queue.heartbeat(name, 1500)


async def worker(name, mode, output, creds, audio):
    async with redis_client(worker=True) as client:
        queue = Queue(client, NAMESPACE)
        await queue.setup()
        store = FixtureUpload(creds, audio)
        await queue.heartbeat(name, 1500)
        output.put(("ready", name, None, time.monotonic()))
        heartbeat_task = asyncio.create_task(heartbeat(queue, name))
        while True:
            if heartbeat_task.done():
                heartbeat_task.result()
            claim = await queue.claim(name, lease_ms=650, max_attempts=2, block_ms=100)
            if claim is None:
                continue
            output.put(("claimed", name, claim, time.monotonic()))
            if mode == "before-put":
                await asyncio.Event().wait()
            await asyncio.sleep(0.15)
            await queue.renew(claim, 650)
            key = object_key(claim)
            if mode == "deny-put":
                try:
                    await asyncio.to_thread(store.put, "qa-denied/" + claim.token + ".mp3")
                except ClientError as error:
                    assert error.response["ResponseMetadata"]["HTTPStatusCode"] == 403
                    output.put(("put_denied", name, claim, time.monotonic()))
                    await queue.fail(claim, retry=False, max_attempts=2)
                    continue
                raise AssertionError("Worker credential accepted out-of-prefix PUT")
            await asyncio.to_thread(store.put, key)
            output.put(("uploaded", name, claim, time.monotonic()))
            if mode == "after-put":
                await asyncio.Event().wait()
            assert await queue.finish(claim, key, 3_600_000)
            output.put(("committed", name, claim, time.monotonic()))


def worker_process(name, mode, output, creds, audio):
    try:
        asyncio.run(worker(name, mode, output, creds, audio))
    except Exception as error:
        output.put(("error", name, type(error).__name__, time.monotonic()))
        raise SystemExit(1) from None


async def eventually(probe, message, seconds=5):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        if result := await probe():
            return result
        await asyncio.sleep(0.025)
    raise AssertionError(message)


async def persistence(mode, run_id, creds, audio):
    assert os.environ.get("REDIS_NAMESPACE") == NAMESPACE, "The Compose environment must target staging"
    cache_digest = hashlib.sha256((run_id + "-cache").encode()).hexdigest()
    pending_digest = hashlib.sha256((run_id + "-pending").encode()).hexdigest()
    async with redis_client() as client, redis_client(worker=True) as worker_client:
        queue = Queue(client, NAMESPACE)
        worker_queue = Queue(worker_client, NAMESPACE)
        await queue.setup()
        assert not await queue.available(), "Stop other staging workers before running persistence probe"
        worker_id = "qa-persistence-" + run_id
        store = FixtureUpload(creds, audio)
        if mode == "seed":
            assert await client.zcard(NAMESPACE + ":active") == 0
            await worker_queue.heartbeat(worker_id, 5_000)
            try:
                assert (await queue.submit(cache_digest, {}, 120_000, 8))[0] == "queued"
                completed = await worker_queue.claim(worker_id, 5_000, 2, 100)
                assert completed.digest == cache_digest
                await asyncio.to_thread(store.put, object_key(completed))
                assert await worker_queue.finish(completed, object_key(completed), 3_600_000)
                assert (await queue.submit(pending_digest, {}, 120_000, 8))[0] == "queued"
                pending = await worker_queue.claim(worker_id, 650, 2, 100)
                assert pending.digest == pending_digest
            finally:
                await worker_queue.offline(worker_id)
            print(json.dumps({"seeded_cache": True, "seeded_pending_claim": True}))
        else:
            cached = await queue.cached(cache_digest)
            assert cached and cached.startswith(f"{PREFIX}/{cache_digest}/")
            assert await client.zcard(NAMESPACE + ":active") == 1

            async def claim():
                return await worker_queue.claim(worker_id, 5_000, 2, 100)

            recovered = await eventually(claim, "Restart did not retain pending stream entry")
            assert recovered.digest == pending_digest
            assert (await queue.status(recovered.job_id))["attempt"] == "2"
            await asyncio.to_thread(store.put, object_key(recovered))
            assert await worker_queue.finish(recovered, object_key(recovered), 3_600_000)
            assert await client.zcard(NAMESPACE + ":active") == 0
            print(json.dumps({"cache_retained": True, "pending_reclaimed_attempt": 2, "queue_active": 0}))


def status_code(reply):
    return reply[0]


async def run(case, creds, audio):
    assert os.environ.get("REDIS_NAMESPACE") == NAMESPACE, "The Compose environment must target staging"
    assert os.environ.get("S3_BUCKET") == "thinhnq-tts-audio-012158585998", "Unexpected staging bucket"
    context = multiprocessing.get_context("spawn")
    events = context.Queue()
    prefix = "qa-" + uuid4().hex[:8]
    processes = {}
    observed = []

    def start(suffix, mode="normal"):
        name = prefix + "-" + suffix
        process = context.Process(target=worker_process, args=(name, mode, events, creds, audio))
        process.start()
        processes[name] = process
        return name

    async def wait_for(*, event, name=None, seconds=5):
        async def scan():
            while True:
                try:
                    item = events.get_nowait()
                except Empty:
                    break
                observed.append(item)
                assert item[0] != "error", f"Fixture worker failed ({item[2]})"
            return next((item for item in observed if item[0] == event and (name is None or item[1] == name)), None)
        return await eventually(scan, f"Worker event missing: {event}", seconds)

    async def stop(queue, name):
        process = processes.pop(name)
        if process.is_alive():
            process.kill()
        await asyncio.to_thread(process.join, 4)
        await queue.offline(name)

    async with redis_client() as client:
        queue = Queue(client, NAMESPACE)
        await queue.setup()
        assert not await queue.available(), "Stop other staging workers before running isolated fixture tests"
        if await client.zcard(NAMESPACE + ":active"):
            assert status_code(await playback("Kiểm tra queue đã hết hạn " + prefix)) == 503
        assert await client.zcard(NAMESPACE + ":active") == 0, "Staging queue must start empty"
        try:
            if case == "browser-fixture":
                fixture = start("A")
                await wait_for(event="ready", name=fixture)
                print(json.dumps({"ready": True, "wait_seconds": 40}), flush=True)
                await wait_for(event="committed", name=fixture, seconds=40)
                print(json.dumps({"committed": True}))
            elif case == "burst":
                a, b = start("A"), start("B")
                await wait_for(event="ready", name=a)
                await wait_for(event="ready", name=b)
                burst = await asyncio.gather(*(playback("Kiểm thử đồng thời " + prefix) for _ in range(20)))
                signed = [assert_redirect(reply) for reply in burst]
                assert len({urlsplit(url).path for url in signed}) == 1
                assert len({reply[1]["X-Request-Id"] for reply in burst}) == 20
                assert any(reply[1]["X-TTS-Cache"] == "MISS" for reply in burst)
                await wait_for(event="committed")
                assert len([item for item in observed if item[0] == "claimed"]) == 1
                assert_s3_range(signed[0])
                parallel = await asyncio.gather(*(playback(text + prefix) for text in ("Xin chào ", "Hẹn gặp lại ")))
                media = [assert_redirect(reply, "MISS") for reply in parallel]
                assert len({urlsplit(url).path for url in media}) == 2
                await wait_for(event="committed", name=a)
                await wait_for(event="committed", name=b)
                claims = [item for item in observed if item[0] == "claimed"][1:]
                assert {item[1] for item in claims} == {a, b}
                for item in claims:
                    assert (await queue.status(item[2].job_id))["state"] == "succeeded"
                print(json.dumps({"redirects": 20, "burst_claims": 1, "distinct_cue_workers": 2, "s3_range": 206}))
            elif case == "denied":
                denied = start("A", "deny-put")
                await wait_for(event="ready", name=denied)
                reply = await playback("Phụ thuộc lưu trữ từ chối " + prefix)
                event = await wait_for(event="put_denied")
                assert status_code(reply) == 500 and "Location" not in reply[1]
                assert await queue.cached(event[2].digest) is None
                print(json.dumps({"s3_put": 403, "dispatcher": 500, "cache_mapping": False}))
            elif case == "saturation":
                paused = start("A", "before-put")
                await wait_for(event="ready", name=paused)
                text = "Kiểm thử giới hạn " + prefix
                first = asyncio.create_task(playback(text))
                await wait_for(event="claimed", name=paused)
                await abort_playback(text)
                replies = await asyncio.gather(*(playback_status(f"Đợi xử lý {prefix} {index}") for index in range(12)))
                counts = Counter(status for status, _ in replies)
                assert counts[429] and counts[504], f"Unexpected combined status counts: {dict(counts)}"
                assert set(counts) <= {429, 504}
                assert all(has_retry_after for status, has_retry_after in replies if status == 429)
                assert status_code(await first) == 504
                await stop(queue, paused)

                async def drained():
                    offline = await playback("Kiểm tra offline " + prefix)
                    assert status_code(offline) == 503
                    return await client.zcard(NAMESPACE + ":active") == 0

                await eventually(drained, "Expired backlog remained after dispatch cleanup")
                survivor = start("B")
                await wait_for(event="ready", name=survivor)
                fresh = await playback("Cue mới sau quá tải " + prefix)
                assert_redirect(fresh, "MISS")
                _, _, complete, _ = await wait_for(event="committed", name=survivor)
                assert complete.payload["text"] == "Cue mới sau quá tải " + prefix
                assert len([item for item in observed if item[0] == "claimed" and item[1] == survivor]) == 1
                print(json.dumps({"saturation": counts, "aborted_socket": True, "offline": 503, "new_job": 302}))
            else:
                doomed = start("A", case)
                await wait_for(event="ready", name=doomed)
                flight = asyncio.create_task(playback("Khôi phục tác vụ " + prefix))
                _, _, stale, _ = await wait_for(event="uploaded" if case == "after-put" else "claimed")
                assert not flight.done()
                assert await queue.cached(stale.digest) is None
                await stop(queue, doomed)
                survivor = start("B")
                await wait_for(event="ready", name=survivor)
                answer = await flight
                signed = assert_redirect(answer, "MISS")
                _, _, recovered, _ = await wait_for(event="committed", name=survivor)
                assert recovered.job_id == stale.job_id and recovered.token != stale.token
                async with redis_client(worker=True) as worker_client:
                    worker_queue = Queue(worker_client, NAMESPACE)
                    assert not await worker_queue.finish(stale, object_key(stale), 60_000)
                assert await queue.cached(recovered.digest) == object_key(recovered)
                assert urlsplit(signed).path.endswith(recovered.token + ".mp3")
                assert_s3_range(signed)
                active = await playback("Kiểm tra replica sống " + prefix)
                assert_redirect(active, "MISS")
                print(json.dumps({"fault": case, "recovered": True, "fence_rejected": True, "new_job": 302}))
            assert await client.zcard(NAMESPACE + ":active") == 0
        finally:
            for name in list(processes):
                await stop(queue, name)
            events.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("browser-fixture", "burst", "before-put", "after-put", "denied",
                                         "saturation", "seed", "verify"))
    parser.add_argument("--run-id")
    parser.add_argument("--credentials", default="/run/qa/worker-sts.json")
    parser.add_argument("--audio", default="/run/qa/fixture.mp3")
    args = parser.parse_args()
    if args.case in {"seed", "verify"}:
        if not args.run_id or not args.run_id.isalnum() or len(args.run_id) > 32:
            parser.error("seed/verify require an alphanumeric --run-id of at most 32 characters")
        asyncio.run(persistence(args.case, args.run_id, args.credentials, args.audio))
    else:
        asyncio.run(run(args.case, args.credentials, args.audio))
