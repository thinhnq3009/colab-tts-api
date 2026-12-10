"""Durable voice metadata and the fenced, compatibility-scoped enrollment queue."""

import json
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from redis.asyncio import Redis
from redis.exceptions import ResponseError

from .voices import SHA256


SCRIPT = Path(__file__).with_suffix(".lua").read_text(encoding="utf-8")
GROUP = "voice-enrollers"
CONSUMER = "replicas"


@dataclass(frozen=True, slots=True)
class CloneClaim:
    tenant: str
    voice_id: str
    token: str
    deadline_ms: int
    record: dict[str, str]
    server_time_ms: int


@dataclass(frozen=True, slots=True)
class Cleanup:
    id: str
    key: str
    all_versions: bool


class VoiceRegistry:
    def __init__(self, redis: Redis, namespace: str):
        self.redis = redis
        self.namespace = namespace
        self.script = redis.register_script(SCRIPT)
        self.cursors: dict[str, str] = {}

    def stream(self, compatibility: str) -> str:
        return f"{self.namespace}:voice-clone:jobs:{compatibility}"

    async def setup(self, compatibility: str) -> None:
        try:
            await self.redis.xgroup_create(self.stream(compatibility), GROUP, id="0", mkstream=True)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def _run(self, *args):
        return await self.script(keys=[f"{self.namespace}:"], args=list(args))

    async def create(self, tenant: str, voice_id: str, idem_hash: str, request_hash: str,
                     metadata: dict[str, str], upload_ttl_ms: int, resource_cap: int, idem_ttl_ms: int,
                     rate_per_minute: int) -> tuple[str, dict[str, str], int]:
        kind, *details = await self._run(
            "create", tenant, voice_id, idem_hash, request_hash, json.dumps(metadata),
            upload_ttl_ms, resource_cap, idem_ttl_ms, rate_per_minute,
        )
        if details:
            data, now = details
            return kind, json.loads(data), int(now)
        return kind, {}, 0

    async def get(self, tenant: str, voice_id: str) -> dict[str, str]:
        fields = iter(await self._run("get", tenant, voice_id))
        return dict(zip(fields, fields))

    async def list_ready(self, tenant: str, compatibility: str) -> list[dict[str, str]]:
        return [{"slug": voice_id, "name": name} for voice_id, name in await self._run("list", tenant, compatibility)]

    async def complete(self, tenant: str, voice_id: str, version: str, etag: str,
                       job_ttl_ms: int, queue_cap: int, tenant_cap: int) -> tuple[str, dict[str, str]]:
        kind, *data = await self._run("complete", tenant, voice_id, version, etag, job_ttl_ms, queue_cap, tenant_cap)
        return kind, json.loads(data[0]) if data else {}

    async def delete(self, tenant: str, voice_id: str) -> bool:
        return bool(await self._run("delete", tenant, voice_id))

    async def claim(self, worker_id: str, compatibility: str, lease_ms: int,
                    max_attempts: int, block_ms: int | None) -> CloneClaim | None:
        stream = self.stream(compatibility)
        reply = await self.redis.xautoclaim(
            stream, GROUP, CONSUMER, lease_ms, self.cursors.get(compatibility, "0-0"), count=1,
        )
        self.cursors[compatibility], messages = reply[:2]
        if not messages:
            streams = await self.redis.xreadgroup(
                GROUP, CONSUMER, {stream: ">"}, count=1,
                block=None if block_ms is None else max(1, block_ms),
            )
            if not streams:
                return None
            messages = streams[0][1]
        entry, fields = messages[0]
        tenant, voice_id = fields["tenant"], fields["voice_id"]
        token = uuid4().hex
        reply = await self._run("begin", tenant, voice_id, compatibility, entry, worker_id,
                                token, lease_ms, max_attempts)
        if not reply:
            return None
        encoded, now = reply
        data = json.loads(encoded)
        return CloneClaim(tenant, voice_id, token, int(data["deadline_ms"]), data, int(now))

    async def has_ready(self, compatibility: str, lease_ms: int) -> bool:
        stream = self.stream(compatibility)
        groups = await self.redis.xinfo_groups(stream)
        group = next(info for info in groups if info["name"] == GROUP)
        lag = group.get("lag")
        if lag is None:
            lag = (await self.redis.xlen(stream)) - group["pending"]
        if lag > 0:
            return True
        return bool(group["pending"] and await self.redis.xpending_range(
            stream, GROUP, "-", "+", 1, idle=lease_ms,
        ))

    async def renew(self, claim: CloneClaim, lease_ms: int) -> bool:
        return bool(await self._run("renew", claim.tenant, claim.voice_id, claim.token, lease_ms))

    async def finish(self, claim: CloneClaim, profile_key: str, profile_sha256: str, manifest_key: str) -> bool:
        if not SHA256.fullmatch(profile_sha256):
            raise ValueError("Invalid profile checksum")
        return bool(await self._run("finish", claim.tenant, claim.voice_id, claim.token,
                                    profile_key, profile_sha256, manifest_key))

    async def fail(self, claim: CloneClaim, error_code: str, retry: bool, max_attempts: int) -> bool:
        return bool(await self._run("fail", claim.tenant, claim.voice_id, claim.token,
                                    error_code, int(retry), max_attempts))

    async def sweep(self) -> None:
        await self._run("sweep")

    async def cleanup_due(self, limit: int = 16) -> list[Cleanup]:
        if not 1 <= limit <= 64:
            raise ValueError("Invalid cleanup batch size")
        return [Cleanup(item_id, **json.loads(value))
                for item_id, value in await self._run("cleanup_due", limit)]

    async def finish_cleanup(self, cleanup: Cleanup) -> None:
        await self._run("finish_cleanup", cleanup.id)
