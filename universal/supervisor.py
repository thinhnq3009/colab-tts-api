import asyncio
import logging
import time
from collections import Counter
from subprocess import SubprocessError
from urllib.error import HTTPError, URLError
from uuid import uuid4

from botocore.exceptions import BotoCoreError, ClientError
from redis.exceptions import RedisError
from worker.model import EngineUnavailable
from worker.storage import UploadError

from .config import cpu_runtime
from .lifecycle import ModelError, RequestRejected, State
from .pipeline import LeaseLost, YIELD
from .queue import CPU, NAMESPACE, Candidate, encode
from .storage import IntegrityError

LOG = logging.getLogger(__name__)
ENROLLMENT_ID = "voice-enrollment"


class Supervisor:
    def __init__(self, queue, scheduler, pipeline, *, enrollment=None, lease_ms=45000, heartbeat_ms=5000, drain=30):
        if not 0 < heartbeat_ms * 2 < lease_ms:
            raise ValueError("Heartbeat must be less than half the lease")
        self.queue, self.scheduler, self.pipeline = queue, scheduler, pipeline
        self.lease_ms, self.interval, self.drain = lease_ms, heartbeat_ms / 1000, drain
        self.owner = uuid4().hex
        self.busy = {}
        self.overlapping = set()
        self.metrics = Counter()
        self.samples = Counter()
        self.started = time.monotonic()
        self.enrollment = enrollment
        self.prefer_enrollment = False
        self.enrollment_probe_at = 0
        self.enrollment_ready_at = None

    async def heartbeat(self):
        stats = self.scheduler.resources
        kinds = (*CPU, *self.scheduler.models)
        slots = self.scheduler.gpu_slots
        warm = sorted({model.kind for model in slots.values()
                       if model.state in {State.READY, State.IDLE, State.RUNNING}})
        configured = (*kinds, "voice_clone") if self.enrollment else kinds
        loading = sorted({model.kind for model in slots.values()
                          if model.state == State.LOADING and model.kind not in warm})
        primary_tts = self.scheduler.models.get("tts")
        if self.enrollment and primary_tts.state in {State.READY, State.IDLE, State.RUNNING}:
            warm.append("voice_clone")
        if self.enrollment and primary_tts.state == State.LOADING:
            loading.append("voice_clone")
        from . import review
        voices = self.queue.voice_models or {}
        data = {"review_model": voices.get(review.SLUG, ""), "voice_models": voices,
                "device": "cpu" if cpu_runtime() else "cuda",
                "mode": self.scheduler.mode, "configured": configured, "warm": warm, "loading": loading,
                "resources": vars(stats) if stats else {}, "counters": dict(self.metrics),
                "model_seconds": dict(self.samples), "uptime_seconds": time.monotonic() - self.started}
        data["model_loading_seconds"] = {kind: sum(model.loading_seconds for model in slots.values() if model.kind == kind)
                                         for kind in self.scheduler.models}
        data["model_evictions"] = {kind: sum(model.evictions for model in slots.values() if model.kind == kind)
                                   for kind in self.scheduler.models}
        if self.scheduler.mode == "parallel":
            active = Counter(slots[slot].kind for slot, task in self.busy.items() if slot in slots and not task.done())
            data["gpu_slots"] = {"active": sum(active.values()), "by_engine": dict(active),
                                 "limit": self.scheduler.parallel_limit}
        data["video_minutes_per_hour"] = self.metrics["video_duration_ms"] * .06 / max(1, data["uptime_seconds"])
        data["queue"] = {}
        async with self.queue.redis.pipeline(transaction=False) as pipe:
            for kind in kinds:
                key = f"{NAMESPACE}ready:{kind}"
                pipe.zcard(key)
                pipe.zrange(key, 0, 0, withscores=True)
            counts = await pipe.execute()
        sec, micro = await self.queue.redis.time()
        now = sec*1000 + micro//1000
        for index, kind in enumerate(kinds):
            count, oldest = counts[2*index:2*index+2]
            data["queue"][kind] = {"ready": count, "oldest_ms": max(0, now-oldest[0][1]) if oldest else 0}
        await self.queue.run("advertise", self.owner, int(self.interval * 3000), encode(data))
        LOG.info("worker_metrics %s", encode(data))

    async def enrollment_candidates(self, candidates, now):
        if not self.enrollment or "tts" in self.busy:
            return candidates
        tts_ready = any(item.kind == "tts" for item in candidates)
        if tts_ready and not self.prefer_enrollment:
            return candidates
        if now >= self.enrollment_probe_at:
            self.enrollment_probe_at = now + 1
            if not await self.enrollment.registry.has_ready(
                self.scheduler.models["tts"].revision, self.enrollment.settings.clone_lease_ms,
            ):
                self.enrollment_ready_at = None
            elif self.enrollment_ready_at is None:
                self.enrollment_ready_at = time.time() * 1000
        if self.enrollment_ready_at is not None:
            queued_at = self.enrollment_ready_at
            if self.scheduler.mode == "parallel":
                # Compete with OCR/STT as before and get first pick of the next TTS slot.
                queued_at = min(queued_at, min((item.queued_at - 5000 * item.priority - 1
                                              for item in candidates if item.kind == "tts"), default=queued_at))
                return [*candidates, Candidate(ENROLLMENT_ID, "tts", queued_at)]
            return [*(item for item in candidates if item.kind != "tts"),
                    Candidate(ENROLLMENT_ID, "tts", queued_at)]
        return candidates

    async def execute_enrollment(self, claim):
        try:
            await self.enrollment.process(claim)
        except EngineUnavailable as error:
            if isinstance(error.__cause__, ModelError) and str(error.__cause__) in {"cpu_oom", "cuda_oom"}:
                self.metrics["oom"] += 1
                self.scheduler.oom("tts")
            self.metrics["voice_clone_engine_error"] += 1

    async def renew(self, claim):
        while True:
            await asyncio.sleep(self.interval)
            if not await self.queue.renew(claim, self.lease_ms):
                return

    @staticmethod
    def classify(error):
        if isinstance(error, RequestRejected):
            return str(error), False
        if isinstance(error, ModelError):
            return str(error), True
        if isinstance(error, TimeoutError):
            return "operation_timeout", True
        if isinstance(error, IntegrityError):
            return "artifact_integrity", False
        if isinstance(error, UploadError):
            return "voice_storage", error.retry
        if isinstance(error, ClientError):
            status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
            return "s3_request", status >= 500 or status in {408, 409, 429}
        if isinstance(error, HTTPError):
            return "translation_provider", error.code >= 500 or error.code in {408, 429}
        if isinstance(error, (BotoCoreError, URLError, OSError)):
            return "io_unavailable", True
        if isinstance(error, SubprocessError):
            return "media_processing_failed", False
        if isinstance(error, ValueError) and str(error) in {
            "voice_changed", "revision_unavailable", "translation_not_configured", "missing_required_media_stream",
            "cue_limit", "no_source_cues",
        }:
            return str(error), False
        return "invalid_stage_output", False

    async def execute(self, claim, slot=None):
        kind = claim.stage["kind"]
        slot = slot or kind
        model = self.scheduler.gpu_slots.get(slot)
        start = time.monotonic()
        initial_checkpoints = len(claim.stage.get("checkpoints", {}))
        self.metrics["checkpoint_recovery"] += bool(claim.stage.get("checkpoints") and claim.stage.get("error"))
        batch = self.scheduler.batch(kind)
        run = asyncio.create_task(self.pipeline.execute(claim, model, batch))
        renew = asyncio.create_task(self.renew(claim))
        try:
            done, _ = await asyncio.wait((run, renew), return_when=asyncio.FIRST_COMPLETED)
            if renew in done:
                renew.result()
                raise LeaseLost()
            output = run.result()
            if output is YIELD:
                committed = await self.queue.run("yield", *claim.identity)
            else:
                committed = await self.queue.commit(claim, output)
            if not committed:
                raise LeaseLost()
            units = len(claim.stage.get("checkpoints", {})) - initial_checkpoints
            self.scheduler.observe(kind, units, time.monotonic() - start, slot in self.overlapping)
            self.metrics[kind + "_slices"] += 1
            self.metrics[kind + "_checkpoint_units"] += units
            self.metrics[kind + "_configured_batch"] = batch
            if output is not YIELD:
                self.metrics[kind + "_finished"] += 1
                if kind == "render":
                    self.metrics["video_duration_ms"] += output["duration_ms"]
            await self.scheduler.success(kind)
        except (RedisError, LeaseLost):
            self.metrics["lease_lost"] += 1
        except asyncio.CancelledError:
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)
            try:
                await self.queue.run("yield", *claim.identity)
            except RedisError:
                pass
            raise
        except Exception as error:
            code, retry = self.classify(error)
            if code in {"cpu_oom", "cuda_oom"}:
                self.metrics["oom"] += 1
                self.scheduler.oom(kind)
            try:
                if await self.queue.fail(claim, code, retry=retry):
                    self.metrics["retryable_errors" if retry else "permanent_errors"] += 1
            except RedisError:
                self.metrics["redis_errors"] += 1
            voice = (claim.job["spec"].get("voice") or {}).get("id")
            LOG.warning("stage_error job=%s engine=%s code=%s slot=%s voice=%s attempt=%s retryable=%s",
                        claim.job["id"], kind, code, slot, "clone" if voice and voice.startswith("clone-") else voice,
                        claim.stage.get("attempts"), retry)
        finally:
            for task in (run, renew):
                if not task.done():
                    task.cancel()
            await asyncio.gather(run, renew, return_exceptions=True)
            elapsed = time.monotonic() - start
            self.samples[kind] += elapsed
            LOG.info("stage_slice job=%s engine=%s seconds=%.3f", claim.job["id"], kind, elapsed)

    async def dispatch(self, candidates):
        slots = self.scheduler.gpu_slots
        blocked = set()
        for item in self.scheduler.select(candidates, self.busy):
            enrollment = item.job_id == ENROLLMENT_ID
            if not enrollment and item.kind in blocked:
                continue
            slot = await self.scheduler.assign(item.kind, self.busy, primary_only=enrollment)
            if slot is None:
                if not enrollment:
                    blocked.add(item.kind)
                # Let an old GPU stage drain competing work if it needs a larger memory budget.
                if (self.scheduler.mode == "parallel" and item.kind in slots and slots.keys() & self.busy.keys()
                        and time.time() * 1000 - item.queued_at >= self.scheduler.max_wait * 1000):
                    break
                continue
            if enrollment:
                settings = self.enrollment.settings
                claim = await self.enrollment.registry.claim(
                    self.owner, self.scheduler.models["tts"].revision,
                    settings.clone_lease_ms, settings.clone_max_attempts, block_ms=None,
                )
                self.prefer_enrollment = False
                self.enrollment_ready_at = None
                if not claim:
                    continue
                work = self.execute_enrollment(claim)
            else:
                claim = await self.queue.claim(item, self.owner, self.lease_ms)
                if not claim:
                    continue
                if item.kind == "tts":
                    self.prefer_enrollment = True
                work = self.execute(claim, slot)
            if slot in slots:
                active = {other for other, task in self.busy.items() if other in slots and not task.done()}
                if active:
                    self.overlapping.update(active | {slot})
                peak = "cpu_slots_peak" if cpu_runtime() else "gpu_slots_peak"
                self.metrics[peak] = max(self.metrics[peak], len(active) + 1)
            self.busy[slot] = asyncio.create_task(work)

    async def run(self, stop):
        heartbeat_at = 0
        cleanup = None
        try:
            while not stop.is_set():
                for slot, task in list(self.busy.items()):
                    if task.done():
                        task.result()
                        del self.busy[slot]
                        self.overlapping.discard(slot)
                try:
                    await self.queue.reconcile()
                    now = time.monotonic()
                    if now >= heartbeat_at:
                        await self.queue.runtime(self.owner, self.lease_ms)
                        heartbeat_at = now + self.interval
                        await self.scheduler.refresh()
                        await self.heartbeat()
                        if self.enrollment and cleanup is None:
                            cleanup = asyncio.create_task(self.enrollment.cleanup(stop))
                    candidates = await self.queue.ready((*CPU, *self.scheduler.models))
                    candidates = await self.enrollment_candidates(candidates, now)
                    await self.dispatch(candidates)
                except RedisError as error:
                    heartbeat_at = 0
                    self.metrics["redis_errors"] += 1
                    LOG.warning("redis_reconnect kind=%s", type(error).__name__)
                    await asyncio.sleep(1)
                except (OSError, TimeoutError, SubprocessError, ValueError) as error:
                    LOG.warning("scheduler_resource_sample_failed kind=%s", type(error).__name__)
                    await asyncio.sleep(1)
                try:
                    await asyncio.wait_for(stop.wait(), timeout=0.25)
                except TimeoutError:
                    pass
        finally:
            if cleanup is not None:
                cleanup.cancel()
                await asyncio.gather(cleanup, return_exceptions=True)
            if self.busy:
                async def maintain_lease():
                    while True:
                        await self.queue.runtime(self.owner, self.lease_ms)
                        await asyncio.sleep(self.interval)

                guard = asyncio.create_task(maintain_lease())
                _, pending = await asyncio.wait(self.busy.values(), timeout=self.drain)
                for task in pending:
                    task.cancel()
                await asyncio.gather(*self.busy.values(), return_exceptions=True)
                guard.cancel()
                await asyncio.gather(guard, return_exceptions=True)
            await self.scheduler.close()
            try:
                await self.queue.release(self.owner)
            except RedisError:
                pass
            LOG.info("worker_drained checkpoints_persisted counters=%s", encode(dict(self.metrics)))
