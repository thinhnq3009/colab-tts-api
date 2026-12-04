import asyncio
from uuid import uuid4

import pytest
from redis.asyncio import Redis

from conftest import free_port, local_redis
from shared.queue import Queue
from shared.voice_registry import GROUP, VoiceRegistry
from shared.voices import VoiceRef, attempt_prefix, clone_playback_namespace


pytestmark = pytest.mark.asyncio
TENANT = "stage"
COMPAT = "a" * 64
DIGEST = "b" * 64


async def create_pending(registry, *, upload_ttl_ms=15_000):
    voice_id = f"clone-{uuid4()}"
    reference_key = f"test/voices/{TENANT}/{voice_id}/upload/{uuid4().hex}/reference"
    kind, record, _ = await registry.create(
        TENANT, voice_id, uuid4().hex, DIGEST,
        {"reference_key": reference_key, "compatibility": COMPAT, "name": "Synthetic enrollment"},
        upload_ttl_ms, 10, 60_000, 100,
    )
    assert kind == "created"
    assert record["status"] == "upload_pending"
    return voice_id


async def complete(registry, voice_id, *, job_ttl_ms=15_000, queue_cap=3, tenant_cap=2):
    return await registry.complete(TENANT, voice_id, "ref-version", '"ref-tag"', job_ttl_ms, queue_cap, tenant_cap)


async def claim_next(registry, worker, *, lease_ms=2000, max_attempts=2):
    async with asyncio.timeout(5):
        while not (claim := await registry.claim(worker, COMPAT, lease_ms, max_attempts, 20)):
            await asyncio.sleep(0.01)
    return claim


def objects(claim):
    prefix = attempt_prefix(claim.record["reference_key"], int(claim.record["revision"]), claim.token)
    return prefix + "/profile.npz", DIGEST, prefix + "/manifest.json"


async def test_pending_claim_and_fence_survive_redis_crash(redis_executable, tmp_path):
    port = free_port()
    with local_redis(redis_executable, tmp_path, port, aof=True) as (url, process):
        async with Redis.from_url(url, decode_responses=True) as redis:
            registry = VoiceRegistry(redis, "voice-crash")
            await registry.setup(COMPAT)
            voice_id = await create_pending(registry)
            assert (await complete(registry, voice_id))[1]["status"] == "queued"
            crashed = await claim_next(registry, "crashed", lease_ms=250)
            assert crashed.voice_id == voice_id and crashed.record["attempt"] == "1"
            assert (await redis.xpending(registry.stream(COMPAT), GROUP))["pending"] == 1
            # The worker published both candidate S3 artifacts but never committed them.
            staged = set(objects(crashed)[::2])
            process.kill()
            await asyncio.to_thread(process.wait, 5)

    with local_redis(redis_executable, tmp_path, port, aof=True) as (url, _):
        async with Redis.from_url(url, decode_responses=True) as redis:
            registry = VoiceRegistry(redis, "voice-crash")
            assert (await registry.get(TENANT, voice_id))["status"] == "cloning"
            winner = await claim_next(registry, "recovered")
            assert winner.voice_id == voice_id and winner.record["attempt"] == "2"
            assert winner.token != crashed.token
            assert winner.record["reference_version"] == "ref-version"
            assert winner.record["reference_etag"] == '"ref-tag"'
            assert not await registry.renew(crashed, 2_000)
            assert not await registry.fail(crashed, "stale_attempt", False, 2)
            assert not await registry.finish(crashed, *objects(crashed))
            assert not await registry.finish(winner, *objects(crashed))
            assert await registry.finish(winner, *objects(winner))
            assert not await registry.finish(winner, *objects(winner))
            assert (await redis.xpending(registry.stream(COMPAT), GROUP))["pending"] == 0
            assert await redis.xlen(registry.stream(COMPAT)) == 0
            committed = await registry.get(TENANT, voice_id)
            assert committed["status"] == "ready"
            assert committed["profile_key"] == objects(winner)[0] and committed["profile_key"] not in staged
            assert await registry.list_ready(TENANT, COMPAT) == [{"slug": voice_id, "name": committed["name"]}]
            assert await registry.list_ready(TENANT, "c" * 64) == []
            assert await registry.list_ready("elsewhere", COMPAT) == []
            # Advance the already-scheduled GC items without sleeping through upload policy TTLs.
            cleanup_key = f"{registry.namespace}:voice-clone:cleanup"
            for cleanup_id in await redis.zrange(cleanup_key, 0, -1):
                await redis.zadd(cleanup_key, {cleanup_id: 0})
            cleanup = await registry.cleanup_due()
            assert {item.key for item in cleanup} == staged | {crashed.record["reference_key"]}
            assert all(item.all_versions for item in cleanup)
            for item in cleanup:
                await registry.finish_cleanup(item)
            assert await registry.cleanup_due() == []

            playback = Queue(redis, clone_playback_namespace(registry.namespace, COMPAT))
            await playback.setup()
            await playback.heartbeat("playback", 3_000)
            ref = VoiceRef.from_record(TENANT, committed)
            kind, job_id = await playback.submit(DIGEST, ref.playback_fields(), 3_000, 1)
            assert kind == "queued"
            in_flight = await playback.claim("playback", 2_000, 2, 20)
            assert in_flight.job_id == job_id
            assert await registry.delete(TENANT, voice_id)
            assert await registry.delete(TENANT, voice_id)
            assert not await playback.finish(in_flight, "audio/stale.mp3", 60_000,
                                             voice_guard=(registry.namespace, ref))
            assert await playback.cached(DIGEST) is None
            assert (await playback.status(job_id))["state"] == "failed"
            assert await redis.xlen(playback.stream) == 0
            assert await registry.list_ready(TENANT, COMPAT) == []
            assert (await registry.get(TENANT, voice_id))["status"] == "deleted"
            assert {item.key for item in await registry.cleanup_due()} == set(objects(winner)[::2])


async def test_delete_fences_running_attempt_and_releases_admission(redis_url):
    async with Redis.from_url(redis_url, decode_responses=True) as redis:
        registry = VoiceRegistry(redis, f"clone-delete-{uuid4().hex}")
        await registry.setup(COMPAT)
        first = await create_pending(registry)
        second = await create_pending(registry)
        assert (await complete(registry, first, queue_cap=2, tenant_cap=1))[1]["status"] == "queued"
        assert (await complete(registry, second, queue_cap=2, tenant_cap=1))[0] == "full"
        old = await claim_next(registry, "stale")
        assert await registry.delete(TENANT, first)
        assert not await registry.renew(old, 2_000)
        assert not await registry.finish(old, *objects(old))
        assert (await complete(registry, second, queue_cap=2, tenant_cap=1))[1]["status"] == "queued"
        assert (await claim_next(registry, "replacement")).voice_id == second


async def test_retry_budget_and_deadline_end_jobs(redis_url):
    async with Redis.from_url(redis_url, decode_responses=True) as redis:
        registry = VoiceRegistry(redis, f"clone-retry-{uuid4().hex}")
        await registry.setup(COMPAT)
        first = await create_pending(registry)
        await complete(registry, first)
        attempt = await claim_next(registry, "pre-timeout", lease_ms=200)
        assert await registry.fail(attempt, "model_unavailable", True, 2)
        assert (await registry.get(TENANT, first))["status"] == "queued"
        attempt = await claim_next(registry, "post-timeout", lease_ms=200)
        assert attempt.record["attempt"] == "2"
        assert await registry.fail(attempt, "model_unavailable", True, 2)
        rec = await registry.get(TENANT, first)
        assert (rec["status"], rec["error_code"]) == ("failed", "model_unavailable")

        upload_expired = await create_pending(registry, upload_ttl_ms=1)
        queued_expired = await create_pending(registry)
        await complete(registry, queued_expired, job_ttl_ms=1)
        await asyncio.sleep(0.02)
        await registry.sweep()
        assert (await registry.get(TENANT, upload_expired))["status"] == "expired"
        rec = await registry.get(TENANT, queued_expired)
        assert (rec["status"], rec["error_code"]) == ("failed", "enrollment_expired")
        assert await redis.xlen(registry.stream(COMPAT)) == 0
