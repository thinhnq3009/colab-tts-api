import asyncio

import pytest
from redis.asyncio import Redis

from conftest import free_port, local_redis
from shared.queue import GROUP, Queue


@pytest.mark.asyncio
async def test_aof_hard_restart_restores_cache_and_pending_entry(redis_executable, tmp_path):
    port = free_port()
    with local_redis(redis_executable, tmp_path, port, aof=True) as (url, process):
        async with Redis.from_url(url, decode_responses=True) as redis:
            queue = Queue(redis, "persist")
            await queue.setup()
            await queue.heartbeat("worker-a", 10_000)
            assert (await queue.submit("cached", {}, 10_000, 2))[0] == "queued"
            cached_job = await queue.claim("worker-a", 300, 2, 10)
            assert await queue.finish(cached_job, "audio/cached.mp3", 30_000)
            kind, pending_id = await queue.submit("pending", {}, 10_000, 2)
            assert kind == "queued"
            abandoned = await queue.claim("worker-a", 300, 2, 10)
            assert abandoned.job_id == pending_id
            assert (await redis.xpending(queue.stream, GROUP))["pending"] == 1
            process.kill()
            await asyncio.to_thread(process.wait, 5)

    with local_redis(redis_executable, tmp_path, port, aof=True) as (url, _):
        async with Redis.from_url(url, decode_responses=True) as redis:
            reopened = Queue(redis, "persist")
            assert await reopened.cached("cached") == "audio/cached.mp3"
            assert (await reopened.status(cached_job.job_id))["state"] == "succeeded"
            assert (await redis.xpending(reopened.stream, GROUP))["pending"] == 1
            async with asyncio.timeout(3):
                while (recovered := await reopened.claim("worker-b", 1000, 2, 10)) is None:
                    await asyncio.sleep(0.01)
            assert recovered.job_id == pending_id and recovered.token != abandoned.token
            assert not await reopened.finish(abandoned, "audio/stale.mp3", 30_000)
            assert await reopened.finish(recovered, "audio/recovered.mp3", 30_000)
            assert await reopened.cached("pending") == "audio/recovered.mp3"
            assert (await redis.xpending(reopened.stream, GROUP))["pending"] == 0
