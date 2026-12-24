import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

NAMESPACE = "uai:v1:"
GPU = ("ocr", "stt", "tts")
CPU = ("prepare", "join", "translate", "render")
KINDS = GPU + CPU
SCRIPT = Path(__file__).with_name("orchestration.lua").read_text(encoding="utf-8")


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def graph(spec):
    mode = spec["source_mode"]
    if mode == "tts":
        return {"tts": []}
    sources = ("ocr", "stt") if mode == "hybrid" else (mode,)
    stages = {"prepare": []}
    stages.update({kind: ["prepare"] for kind in sources})
    stages["join"] = list(sources)
    if spec["output"] in {"translation", "video"}:
        stages["translate"] = ["join"]
    if spec["output"] == "video":
        stages["tts"] = ["translate"]
        stages["render"] = ["prepare", "translate", "tts"]
    return stages


@dataclass(frozen=True)
class Candidate:
    job_id: str
    kind: str
    queued_at: int
    priority: int = 0


@dataclass(frozen=True)
class Claim:
    job: dict
    stage: dict
    inputs: dict

    @property
    def identity(self):
        return self.job["id"], self.stage["kind"], self.stage["token"]


class Queue:
    def __init__(self, redis):
        self.redis = redis
        self.voice_models = {}  # Only checkpoints that passed local synthesis.
        self.script = redis.register_script(SCRIPT)

    async def run(self, *args):
        return await self.script(keys=[NAMESPACE], args=args)

    @staticmethod
    def idem_key(tenant, request_id):
        digest = hashlib.sha256(request_id.encode()).hexdigest()
        return f"{NAMESPACE}idem:{tenant}:{digest}"

    async def replay(self, tenant, request_id, digest):
        return await self.run("replay", self.idem_key(tenant, request_id), digest)

    async def submit(self, tenant, request_id, spec, *, ttl=86400000, attempts=4, backoff=1000, digest=None):
        stages = graph(spec)
        job = {
            "id": uuid4().hex, "tenant": tenant, "spec": spec, "order": list(stages),
            "idem": self.idem_key(tenant, request_id),
            "digest": digest or hashlib.sha256(encode(spec).encode()).hexdigest(),
            "ttl": ttl, "max_attempts": attempts, "backoff": backoff, "schema": 1,
        }
        return await self.run("submit", job["id"], encode(job), encode(stages))

    async def status(self, job_id, tenant):
        result = await self.run("status", job_id, tenant)
        if result:
            return json.loads(result[0]), json.loads(result[1]), bool(result[2])
        return None

    async def runtime(self, owner, lease_ms):
        return bool(await self.run("runtime", owner, lease_ms))

    async def release(self, owner):
        await self.run("release", owner)

    async def workers(self):
        return {owner: json.loads(data) for owner, data in await self.run("workers", "")}

    async def reconcile(self):
        await self.run("reconcile", "")

    async def ready(self, kinds=KINDS, limit=16):
        async with self.redis.pipeline(transaction=False) as pipe:
            for kind in kinds:
                # At most 32 active jobs. Unsupported voices must not hide later eligible jobs.
                count = max(limit, 32) if kind == "tts" else limit
                pipe.zrange(f"{NAMESPACE}ready:{kind}", 0, count-1, withscores=True)
            rows = await pipe.execute()
        items = [(item.split(":")[0], kind, int(at))
                 for kind, row in zip(kinds, rows) for item, at in row]
        jobs = list(dict.fromkeys(job for job, _, _ in items))
        if not jobs:
            return []
        async with self.redis.pipeline(transaction=False) as pipe:
            for job in jobs:
                pipe.hget(f"{NAMESPACE}job:{job}", "meta")
            meta = await pipe.execute()
        from . import review
        specs = {job: json.loads(raw)["spec"] for job, raw in zip(jobs, meta) if raw}
        result = []
        tts_count = 0
        for job, kind, at in items:
            if job not in specs:
                continue
            spec = specs[job]
            voice = spec.get("voice") or {}
            slug = voice.get("id")
            if kind == "tts" and ("model" in voice or slug in review.VOICES):
                if slug not in self.voice_models or self.voice_models[slug] != voice.get("model"):
                    continue
            if kind == "tts":
                if tts_count >= limit:
                    continue
                tts_count += 1
            result.append(Candidate(job, kind, at, spec.get("priority", 0)))
        return result

    async def claim(self, candidate, owner, lease_ms):
        result = await self.run("claim", candidate.job_id, candidate.kind, uuid4().hex, owner, lease_ms)
        if result:
            return Claim(*(json.loads(value) for value in result))
        return None

    async def renew(self, claim, lease_ms):
        return bool(await self.run("renew", *claim.identity, lease_ms))

    async def checkpoint(self, claim, step, ref):
        return bool(await self.run("checkpoint", *claim.identity, step, encode(ref)))

    async def commit(self, claim, ref):
        return bool(await self.run("commit", *claim.identity, encode(ref)))

    async def fail(self, claim, code, *, retry):
        return bool(await self.run("fail", *claim.identity, code, int(retry)))
