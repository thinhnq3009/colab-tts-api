"""Redis Streams delivery, liveness, singleflight and fenced publication."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from redis.asyncio import Redis
from redis.exceptions import ResponseError


SCRIPT = Path(__file__).with_suffix(".lua").read_text(encoding="utf-8")
GROUP = "tts-workers"


@dataclass(frozen=True)
class Claim:
    job_id: str
    digest: str
    token: str
    deadline_ms: int
    payload: dict


class Queue:
    def __init__(self, redis: Redis, namespace: str):
        self.redis = redis
        self.namespace = namespace
        self.channel = f"{namespace}:done"
        self.stream = f"{namespace}:live"
        self.retention = int(os.getenv("TTS_JOB_RETENTION_MS", "600000"))
        if self.retention <= 0:
            raise ValueError("TTS_JOB_RETENTION_MS must be positive")
        self.script = redis.register_script(SCRIPT)
        self.cursor = "0-0"

    async def setup(self):
        try:
            await self.redis.xgroup_create(self.stream, GROUP, id="0", mkstream=True)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def _run(self, *args):
        return await self.script(keys=[f"{self.namespace}:"], args=list(args))

    async def submit(self, digest: str, payload: dict, timeout_ms: int, queue_cap: int):
        kind, value = await self._run("submit", digest, json.dumps(payload, allow_nan=False),
                                      timeout_ms, queue_cap, uuid4().hex, self.retention)
        return kind, value

    async def cached(self, digest):
        return await self.redis.get(f"{self.namespace}:cache:{digest}")

    async def status(self, job_id):
        return await self.redis.hgetall(f"{self.namespace}:job:{job_id}")

    async def available(self):
        return bool(await self._run("available"))

    async def heartbeat(self, worker_id, ttl_ms):
        await self._run("heartbeat", worker_id, ttl_ms)

    async def offline(self, worker_id):
        await self.redis.zrem(f"{self.namespace}:workers", worker_id)

    async def claim(self, worker_id, lease_ms, max_attempts, block_ms):
        # A fixed stream consumer bounds Redis group metadata across notebook restarts.
        # Claim tokens, not Redis consumer names, identify the owner of each attempt.
        claimed = await self.redis.xautoclaim(self.stream, GROUP, "replicas",
                                               lease_ms, self.cursor, count=1)
        self.cursor, messages = claimed[:2]
        if not messages:
            result = await self.redis.xreadgroup(GROUP, "replicas", {self.stream: ">"},
                                                 count=1, block=max(1, block_ms) if block_ms else None)
            if not result:
                return None
            messages = result[0][1]
        entry, fields = messages[0]
        job_id = fields["job"]
        token = uuid4().hex
        data = await self._run("begin", job_id, worker_id, token, lease_ms, max_attempts, entry)
        if data:
            digest, payload, deadline = data
            return Claim(job_id, digest, token, int(deadline), json.loads(payload))
        return None

    async def renew(self, claim, lease_ms):
        return bool(await self._run("renew", claim.job_id, claim.token, lease_ms))

    async def finish(self, claim, object_key, cache_ttl_ms, *, voice_guard=None):
        guard = ()
        if voice_guard is not None:
            namespace, voice = voice_guard
            guard = (f"{namespace}:voices:{voice.tenant}:{voice.voice_id}", voice.revision,
                     voice.profile_sha256, voice.compatibility)
        return bool(await self._run("finish", claim.job_id, claim.token, object_key, cache_ttl_ms, *guard))

    async def fail(self, claim, retry, max_attempts):
        return bool(await self._run("fail", claim.job_id, claim.token, int(retry), max_attempts))
