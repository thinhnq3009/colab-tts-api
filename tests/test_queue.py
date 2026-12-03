import asyncio
import subprocess
import sys
from uuid import uuid4
from urllib.parse import urlsplit

import pytest
import pytest_asyncio
from redis.asyncio import Redis

from shared.queue import GROUP, Claim, Queue


pytestmark = pytest.mark.asyncio


async def test_redis_acl_scoped_to_deployment_prefix(redis_url):
    ns = "scoped-" + uuid4().hex
    async with Redis.from_url(redis_url, decode_responses=True) as admin:
        await admin.execute_command("ACL", "SETUSER", ns, "on", ">fixture-secret",
                                    f"~{ns}:*", f"&{ns}:done", "+@all")
        async with Redis(host="127.0.0.1", port=urlsplit(redis_url).port, username=ns,
                         password="fixture-secret", decode_responses=True) as scoped:
            q = Queue(scoped, ns)
            await q.setup()
            await q.heartbeat("worker", 1000)
            kind, _ = await q.submit("sample", {"text": "hello"}, 1000, 1)
            assert kind == "queued"
            claim = await q.claim("worker", 1000, 1, 5)
            assert await q.finish(claim, "sample.mp3", 1000)
            assert await q.cached("sample") == "sample.mp3"


async def test_admission_discards_stream_entries_when_payload_already_expired(queue):
    queue.retention = 10
    _, job_id = await queue.submit("expired", {}, 20, 1)
    await asyncio.sleep(.08)
    assert await queue.status(job_id) == {}
    assert (await queue.submit("fresh", {}, 1000, 1))[0] == "queued"
    assert await queue.redis.xlen(queue.stream) == 1


@pytest_asyncio.fixture
async def queue(redis_url):
    async with Redis.from_url(redis_url, decode_responses=True) as redis:
        queue = Queue(redis, f"test-{uuid4().hex}")
        await queue.setup()
        await queue.heartbeat("worker", 30_000)
        yield queue


async def test_admission_singleflight_and_offline_cache(queue):
    payload = {"text": "Synthetic cue"}
    submissions = await asyncio.gather(*(queue.submit("same", payload, 3_000, 1) for _ in range(20)))
    assert [kind for kind, _ in submissions].count("queued") == 1
    assert [kind for kind, _ in submissions].count("joined") == 19
    job_id, = {value for _, value in submissions}
    assert await queue.submit("other", payload, 3_000, 1) == ("full", "")

    claim = await queue.claim("worker", lease_ms=1_000, max_attempts=2, block_ms=10)
    assert claim.job_id == job_id
    assert claim.payload == payload
    assert await queue.submit("other", payload, 3_000, 1) == ("full", "")
    assert await queue.cached("same") is None
    assert await queue.finish(claim, "local/committed.mp3", 60_000)
    await queue.offline("worker")

    assert not await queue.available()
    assert await queue.submit("same", payload, 3_000, 1) == ("hit", "local/committed.mp3")
    assert await queue.submit("other", payload, 3_000, 1) == ("offline", "")
    state = await queue.status(job_id)
    assert state["state"] == "succeeded"
    assert state["object_key"] == "local/committed.mp3"
    assert {"payload", "lease", "token"}.isdisjoint(state)
    assert await queue.redis.xlen(queue.stream) == 0
    assert (await queue.redis.xpending(queue.stream, GROUP))["pending"] == 0


async def test_worker_process_kill_leaves_reclaimable_job_and_fences_stale_attempt(queue, redis_url):
    _, job_id = await queue.submit("recover", {"text": "Synthetic recoverable cue"}, 6_000, 1)
    worker = '''
import asyncio
import sys
from redis.asyncio import Redis
from shared.queue import Queue

async def run():
    async with Redis.from_url(sys.argv[1], decode_responses=True) as redis:
        queue = Queue(redis, sys.argv[2])
        claim = await queue.claim("worker-a", lease_ms=1_000, max_attempts=2, block_ms=200)
        assert claim is not None
        await asyncio.Event().wait()

asyncio.run(run())
'''
    process = subprocess.Popen([sys.executable, "-c", worker, redis_url, queue.namespace])
    try:
        async with asyncio.timeout(4):
            while (state := await queue.status(job_id))["state"] != "running":
                assert process.poll() is None
                await asyncio.sleep(0.01)
        assert state["worker"] == "worker-a"
    finally:
        if process.poll() is None:
            process.kill()
        await asyncio.to_thread(process.wait, 5)

    replica = Queue(queue.redis, queue.namespace)
    stale = Claim(job_id, "recover", state["token"], int(state["deadline"]), {})
    assert await replica.claim("worker-b", lease_ms=1_000, max_attempts=2, block_ms=10) is None
    async with asyncio.timeout(3):
        while (claim := await replica.claim("worker-b", lease_ms=1_000, max_attempts=2, block_ms=10)) is None:
            await asyncio.sleep(0.01)
    assert claim.job_id == job_id and claim.token != stale.token
    assert (await queue.status(job_id))["attempt"] == "2"
    assert not await queue.renew(stale, 1_000)
    assert not await queue.fail(stale, retry=False, max_attempts=2)
    assert not await queue.finish(stale, "local/stale.mp3", 60_000)
    assert await queue.cached("recover") is None
    assert await replica.finish(claim, "local/recovered.mp3", 60_000)
    assert await queue.cached("recover") == "local/recovered.mp3"
    assert (await queue.redis.xpending(queue.stream, GROUP))["pending"] == 0


async def test_retry_stops_at_attempt_limit(queue):
    _, job_id = await queue.submit("retry", {}, 3_000, 1)
    first = await queue.claim("worker", lease_ms=1_000, max_attempts=2, block_ms=10)
    assert await queue.fail(first, retry=True, max_attempts=2)
    assert (await queue.status(job_id))["state"] == "queued"
    second = await queue.claim("worker", lease_ms=1_000, max_attempts=2, block_ms=10)
    assert second.job_id == first.job_id and second.token != first.token
    assert await queue.fail(second, retry=True, max_attempts=2)
    assert (await queue.status(job_id))["state"] == "failed"
    assert (await queue.status(job_id))["attempt"] == "2"
    assert await queue.claim("worker", lease_ms=1_000, max_attempts=2, block_ms=10) is None
    assert await queue.cached("retry") is None


async def test_expired_cue_is_skipped_and_cannot_be_published(queue):
    _, running_id = await queue.submit("running", {}, 250, 2)
    claim = await queue.claim("worker", lease_ms=1_000, max_attempts=2, block_ms=10)
    _, queued_id = await queue.submit("queued", {}, 250, 2)
    await asyncio.sleep(0.35)

    assert not await queue.finish(claim, "local/expired.mp3", 60_000)
    assert await queue.claim("worker", lease_ms=1_000, max_attempts=2, block_ms=10) is None
    assert (await queue.status(running_id))["state"] == "expired"
    assert (await queue.status(queued_id))["state"] == "expired"
    assert await queue.cached("running") is None
    assert await queue.redis.xlen(queue.stream) == 0
    assert (await queue.submit("replacement", {}, 3_000, 1))[0] == "queued"
