import asyncio
import hashlib
import logging
import re
import tempfile
import time
from collections import deque
from collections.abc import Awaitable, Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

import numpy as np
from botocore.exceptions import ConnectionError as S3ConnectionError
from botocore.exceptions import ClientError, HTTPClientError
from redis.exceptions import RedisError

from shared.queue import Claim, Queue
from shared.voice_registry import CloneClaim, VoiceRegistry
from shared.voices import (
    CLONE_ID, CLONE_PREFIX, TENANT_ID, VoiceRef, attempt_prefix, clone_playback_namespace, compatibility,
)

from .audio import SAMPLE_RATE, encode_mp3
from .config import WorkerSettings
from .enrollment import EnrollmentError, normalize_reference
from .model import EngineUnavailable
from .profile_cache import (
    MANIFEST_MAX_BYTES, PROFILE_MAX_BYTES, ProfileCache, VoiceProfile,
    profile_manifest, serialize_profile, verify_profile,
)
from .storage import UploadError


LOGGER = logging.getLogger(__name__)
REDIS_ERRORS = (RedisError, OSError, TimeoutError)
HEX_ID = re.compile(r"[0-9a-f]{32}")
HEX_DIGEST = re.compile(r"[0-9a-f]{64}")


class Engine(Protocol):
    sample_rate: int

    def synthesize(self, text: str, voice: str | VoiceProfile) -> np.ndarray: ...

    def enroll_reference(self, path: Path, denoise: bool) -> VoiceProfile: ...


class Store(Protocol):
    def put(self, path: Path, key: str) -> None: ...

    def get_reference(self, record: dict[str, str], destination: Path, max_bytes: int) -> None: ...

    def get_private(self, key: str, max_bytes: int) -> bytes: ...

    def put_private(self, key: str, data: bytes, content_type: str) -> None: ...

    def delete_private(self, key: str, all_versions: bool) -> None: ...


@contextmanager
def _clone_phase(phase: str):
    started = time.perf_counter()
    try:
        yield
    finally:
        LOGGER.info("clone_phase phase=%s duration_ms=%.1f", phase, (time.perf_counter() - started) * 1_000)


async def _sleep_or_wake(event: asyncio.Event, seconds: float) -> None:
    try:
        await asyncio.wait_for(event.wait(), seconds)
    except TimeoutError:
        pass


async def _blocking(func, *args, **kwargs):
    # Keep any per-job files and the model lock alive until the bounded call exits.
    task = asyncio.create_task(asyncio.to_thread(func, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.gather(task, return_exceptions=True)
        raise


class Worker:
    def __init__(
        self, queue: Queue, settings: WorkerSettings, engine: Engine, store: Store, *,
        registry: VoiceRegistry | None = None, clone_queue: Queue | None = None,
    ) -> None:
        self.queue = queue
        self.settings = settings
        self.engine = engine
        self.store = store
        self._ready = asyncio.Event()
        self._wake_heartbeat = asyncio.Event()
        self._engine_lock = asyncio.Lock()
        self._compatibility = compatibility(
            settings.model, settings.model_revision, settings.runtime_revision,
            settings.codec_revision, settings.voice_profile_version,
        )
        self._playback_queues = [queue] if settings.serves_playback else []
        self.clone_queue = None
        if settings.enable_clone_playback:
            self.clone_queue = clone_queue or Queue(queue.redis, clone_playback_namespace(
                queue.namespace, self._compatibility,
            ))
            self._playback_queues.append(self.clone_queue)
        self.registry = registry
        if self.registry is None and (
            settings.enable_enrollment or settings.enable_clone_playback or settings.enable_voice_cleanup
        ):
            self.registry = VoiceRegistry(queue.redis, queue.namespace)
        self._profiles = ProfileCache(settings.profile_cache_max_entries, settings.profile_cache_max_bytes)

    async def run(self, stop: asyncio.Event) -> None:
        # Each slot can encode/upload independently while this runtime shares one model.
        slots = self.settings.concurrency
        try:
            async with asyncio.TaskGroup() as group:
                group.create_task(self._heartbeat(stop))
                if self._playback_queues:
                    for _ in range(slots):
                        group.create_task(self._work(stop))
                if self.settings.enable_enrollment:
                    if self.settings.serves_playback:
                        LOGGER.warning("voice_enrollment_shares_model_with_playback")
                    group.create_task(self._enroll(stop))
                if self.settings.enable_voice_cleanup:
                    group.create_task(self._cleanup(stop))
                await stop.wait()
                self._wake_heartbeat.set()
        finally:
            for queue in self._playback_queues:
                try:
                    await queue.offline(self.settings.worker_id)
                except REDIS_ERRORS:
                    pass  # Redis expires the heartbeat if the connection is unavailable.

    async def _heartbeat(self, stop: asyncio.Event) -> None:
        settings = self.settings
        delay = settings.reconnect_min_ms / 1_000
        while not stop.is_set():
            try:
                if not self._ready.is_set():
                    for queue in self._playback_queues:
                        await queue.setup()
                    if settings.enable_enrollment:
                        await self.registry.setup(self._compatibility)
                for queue in self._playback_queues:
                    await queue.heartbeat(settings.worker_id, settings.heartbeat_ttl_ms)
            except REDIS_ERRORS:
                if self._ready.is_set():
                    LOGGER.warning("redis_disconnected")
                self._ready.clear()
                await _sleep_or_wake(stop, delay)
                delay = min(delay * 2, settings.reconnect_max_ms / 1_000)
                continue
            if not self._ready.is_set():
                LOGGER.info("redis_connected")
            self._ready.set()
            delay = settings.reconnect_min_ms / 1_000
            await _sleep_or_wake(self._wake_heartbeat, settings.heartbeat_ms / 1_000)
            self._wake_heartbeat.clear()

    async def _work(self, stop: asyncio.Event) -> None:
        settings = self.settings
        delay = settings.reconnect_min_ms / 1_000
        queues = deque(self._playback_queues)
        block_ms = max(1, settings.block_ms // len(queues))
        while not stop.is_set():
            if not self._ready.is_set():
                await _sleep_or_wake(stop, delay)
                continue
            try:
                if len(queues) > 1:
                    for queue in queues:
                        claim = await queue.claim(settings.worker_id, settings.lease_ms, settings.max_attempts, 0)
                        if claim is not None:
                            break
                    else:
                        queue = queues[0]
                        claim = await queue.claim(settings.worker_id, settings.lease_ms, settings.max_attempts, block_ms)
                    queues.rotate(-1)
                else:
                    queue = queues[0]
                    claim = await queue.claim(settings.worker_id, settings.lease_ms, settings.max_attempts, block_ms)
            except REDIS_ERRORS:
                self._ready.clear()
                self._wake_heartbeat.set()
                await _sleep_or_wake(stop, delay)
                continue
            if claim is not None:
                await self._process(claim, queue)

    async def _lease(self, renew: Callable[[], Awaitable[bool]], lease_ms: int, lost: asyncio.Event) -> None:
        interval = min(self.settings.heartbeat_ms, lease_ms / 3) / 1_000
        retry = self.settings.reconnect_min_ms / 1_000
        expires = asyncio.get_running_loop().time() + lease_ms / 1_000
        delay = interval
        while not lost.is_set():
            await _sleep_or_wake(lost, delay)
            if lost.is_set():
                break
            started = asyncio.get_running_loop().time()
            try:
                valid = await renew()
            except REDIS_ERRORS:
                if asyncio.get_running_loop().time() >= expires:
                    lost.set()
                delay = min(retry, interval)
                continue
            if not valid:
                lost.set()
                break
            expires = started + lease_ms / 1_000
            delay = interval

    async def _until_lost(self, action: Callable[[], Awaitable[bool]], lost: asyncio.Event) -> bool:
        while not lost.is_set():
            try:
                return await action()
            except REDIS_ERRORS:
                await _sleep_or_wake(lost, self.settings.reconnect_min_ms / 1_000)
        return False

    def _parameters(self, claim: Claim, *, clone_lane: bool = False) -> tuple[str, str, float, float, float]:
        settings = self.settings
        payload = claim.payload
        expected = {
            "provider": "vieneu", "model": settings.model, "model_revision": settings.model_revision,
            "runtime_revision": settings.runtime_revision, "codec_revision": settings.codec_revision,
            "voice_profile_version": settings.voice_profile_version, "encoder_revision": settings.encoder_revision,
            "format": "mp3", "sample_rate": SAMPLE_RATE,
        }
        if any(payload.get(name) != expected_value for name, expected_value in expected.items()):
            raise ValueError("Worker profile and queue payload differ")
        if not HEX_ID.fullmatch(claim.token) or not HEX_DIGEST.fullmatch(claim.digest):
            raise ValueError("Invalid claim identifiers")

        voice = payload.get("voice")
        text = payload.get("text")
        if clone_lane:
            if not isinstance(voice, str) or not CLONE_ID.fullmatch(voice):
                raise ValueError("Clone playback requires a custom voice")
        elif not isinstance(voice, str) or voice.startswith(CLONE_PREFIX) or voice not in settings.voices:
            raise ValueError("Voice preset unavailable")
        if not isinstance(text, str) or not text:
            raise ValueError("Text is required")
        # JavaScript's UTF-16 slice can leave a trailing unpaired high surrogate.
        utf16 = text.encode("utf-16-le", "surrogatepass")
        if len(utf16) > 3_000:
            raise ValueError("Text is too long")
        text = utf16.decode("utf-16-le", "replace")

        values = []
        for name, minimum, maximum in (("speed", 0.5, 1.5), ("gain", 0.0, 1.4), ("pitch", 0.5, 2.0)):
            value = payload.get(name)
            if type(value) not in (int, float) or not minimum <= value <= maximum:
                raise ValueError("Invalid speech processing parameter")
            values.append(float(value))
        speed, gain, pitch = values
        return text, voice if clone_lane else settings.voices[voice], speed, gain, pitch

    async def warmup(self) -> None:
        settings = self.settings
        started = time.perf_counter()
        samples = await _blocking(self.engine.synthesize, settings.warmup_text, settings.voices["f"])
        with tempfile.TemporaryDirectory(prefix="tts-") as temp:
            await self._encode(samples, Path(temp) / "audio.mp3", speed=1.0, gain=1.0, pitch=1.06)
        for entry in settings.profile_prewarm:
            tenant, voice_id = entry.split("/")
            try:
                await self._profile(tenant, voice_id)
            except (ValueError, KeyError, UploadError, S3ConnectionError, HTTPClientError, *REDIS_ERRORS) as error:
                LOGGER.warning("voice_profile_prewarm_failed kind=%s", type(error).__name__)
        LOGGER.info("worker_warmed duration_ms=%.1f", (time.perf_counter() - started) * 1_000)

    async def _encode(self, samples: np.ndarray, path: Path, *, speed: float, gain: float, pitch: float) -> None:
        await _blocking(
            encode_mp3, samples, self.engine.sample_rate, path, speed=speed, gain=gain, pitch=pitch,
            timeout_ms=self.settings.ffmpeg_timeout_ms, max_seconds=self.settings.max_audio_seconds,
            max_bytes=self.settings.max_audio_bytes,
        )

    async def _process(self, claim: Claim, queue: Queue | None = None) -> None:
        queue = queue or self.queue
        settings = self.settings
        lost = asyncio.Event()
        renewer = asyncio.create_task(self._lease(lambda: queue.renew(claim, settings.lease_ms), settings.lease_ms, lost))
        try:
            await self._deliver(claim, lost, queue)
        except Exception as error:
            LOGGER.warning("task_error kind=%s", type(error).__name__)
            retry = isinstance(error, (S3ConnectionError, HTTPClientError, EngineUnavailable))
            if queue is self.clone_queue and isinstance(error, REDIS_ERRORS):
                retry = True
            if isinstance(error, UploadError):
                retry = error.retry
            await self._until_lost(lambda: queue.fail(claim, retry, settings.max_attempts), lost)
            if isinstance(error, EngineUnavailable):
                # Exit the unhealthy runtime so active replicas can handle further jobs.
                raise
        finally:
            renewer.cancel()
            await asyncio.gather(renewer, return_exceptions=True)

    async def _deliver(self, claim: Claim, lost: asyncio.Event, queue: Queue) -> None:
        settings = self.settings
        playback_started = time.perf_counter()
        clone = queue is self.clone_queue
        text, voice_id, speed, gain, pitch = self._parameters(claim, clone_lane=clone)
        voice: str | VoiceProfile = voice_id
        if clone:
            voice, cache_hit, ref = await self._profile(claim.payload.get("voice_tenant"), voice_id, claim.payload)
        async with self._engine_lock:
            if not await self._until_lost(lambda: queue.renew(claim, settings.lease_ms), lost):
                return
            if clone:
                await self._active_ref(ref.tenant, ref.voice_id, claim.payload)
            started = time.perf_counter()
            samples = await _blocking(self.engine.synthesize, text, voice)
            generated = time.perf_counter()
        # Inference may cross the playback deadline before the next renewal tick.
        if not await self._until_lost(lambda: queue.renew(claim, settings.lease_ms), lost):
            return
        with tempfile.TemporaryDirectory(prefix="tts-") as temp:
            path = Path(temp) / "audio.mp3"
            await self._encode(samples, path, speed=speed, gain=gain, pitch=pitch)
            encoded = time.perf_counter()
            if not await self._until_lost(lambda: queue.renew(claim, settings.lease_ms), lost):
                return
            if clone:
                await self._active_ref(ref.tenant, ref.voice_id, claim.payload)
            # Fenced attempts never overwrite one another. An uncommitted object can expire via S3 lifecycle.
            key = f"{settings.prefix}/{claim.digest}/{claim.token}.mp3"
            await _blocking(self.store.put, path, key)
            uploaded = time.perf_counter()
        guard = {"voice_guard": (self.queue.namespace, ref)} if clone else {}
        if await self._until_lost(lambda: queue.finish(claim, key, settings.cache_ttl_ms, **guard), lost):
            LOGGER.info(
                "task_succeeded generation_ms=%.1f encode_ms=%.1f upload_ms=%.1f",
                (generated - started) * 1_000, (encoded - generated) * 1_000, (uploaded - encoded) * 1_000,
            )
            if clone:
                LOGGER.info(
                    "clone_playback profile=%s duration_ms=%.1f",
                    "warm" if cache_hit else "cold", (time.perf_counter() - playback_started) * 1_000,
                )
        elif clone:
            await self._until_lost(lambda: queue.fail(claim, False, settings.max_attempts), lost)

    async def _active_ref(
        self, tenant: str, voice_id: str, payload: dict | None,
    ) -> tuple[VoiceRef, dict[str, str]]:
        if not isinstance(tenant, str) or not TENANT_ID.fullmatch(tenant):
            raise ValueError("Invalid clone playback tenant")
        record = await self.registry.get(tenant, voice_id)
        if record.get("status") != "ready" or record.get("compatibility") != self._compatibility:
            self._profiles.forget_voice(tenant, voice_id)
            raise ValueError("Voice profile is unavailable")
        ref = VoiceRef.from_record(tenant, record)
        key = (tenant, voice_id, ref.revision, ref.profile_sha256)
        self._profiles.forget_voice(tenant, voice_id, keep=key)
        if ref.voice_id != voice_id or not HEX_DIGEST.fullmatch(ref.profile_sha256):
            raise ValueError("Invalid voice profile identity")
        if payload is not None and (
            type(payload.get("voice_revision")) is not int
            or any(payload.get(name) != value for name, value in ref.playback_fields().items())
        ):
            raise ValueError("Queue payload does not identify the active voice profile")
        return ref, record

    async def _profile(
        self, tenant: str, voice_id: str, payload: dict | None = None,
    ) -> tuple[VoiceProfile, bool, VoiceRef]:
        started = time.perf_counter()
        ref, record = await self._active_ref(tenant, voice_id, payload)
        key = (tenant, voice_id, ref.revision, ref.profile_sha256)
        profile = self._profiles.get(key)
        cache_hit = profile is not None
        try:
            if profile is None:
                blob = await _blocking(self.store.get_private, ref.profile_key, PROFILE_MAX_BYTES)
                manifest = await _blocking(self.store.get_private, ref.manifest_key, MANIFEST_MAX_BYTES)
                expected = profile_manifest(self.settings, record, ref.profile_sha256)
                profile = verify_profile(blob, manifest, ref.profile_sha256, expected)
                await self._active_ref(tenant, voice_id, ref.playback_fields())
                self._profiles.put(key, profile)
            return profile, cache_hit, ref
        finally:
            LOGGER.info(
                "clone_profile_cache result=%s duration_ms=%.1f",
                "hit" if cache_hit else "miss", (time.perf_counter() - started) * 1_000,
            )

    async def _enroll(self, stop: asyncio.Event) -> None:
        settings = self.settings
        delay = settings.reconnect_min_ms / 1_000
        sweep_at = 0.0
        while not stop.is_set():
            if not self._ready.is_set():
                await _sleep_or_wake(stop, delay)
                continue
            try:
                now = time.monotonic()
                if now >= sweep_at:
                    await self.registry.sweep()
                    sweep_at = now + settings.heartbeat_ms / 1_000
                claim = await self.registry.claim(
                    settings.worker_id, self._compatibility, settings.clone_lease_ms,
                    settings.clone_max_attempts, settings.block_ms,
                )
            except REDIS_ERRORS:
                self._ready.clear()
                self._wake_heartbeat.set()
                await _sleep_or_wake(stop, delay)
                continue
            if claim is not None:
                await self._process_clone(claim)

    async def _process_clone(self, claim: CloneClaim) -> None:
        settings = self.settings
        lost = asyncio.Event()

        async def renew() -> bool:
            return await self.registry.renew(claim, settings.clone_lease_ms)

        renewer = asyncio.create_task(self._lease(renew, settings.clone_lease_ms, lost))
        try:
            if queued_at := claim.record.get("queued_at_ms"):
                LOGGER.info("clone_phase phase=queue duration_ms=%d", max(0, claim.server_time_ms - int(queued_at)))
            committed = await self._enroll_voice(claim, lost, renew)
            LOGGER.info("clone_result status=%s", "ready" if committed else "fenced")
        except (EnrollmentError, UploadError, EngineUnavailable, S3ConnectionError, HTTPClientError,
                OSError, ValueError, KeyError) as error:
            if isinstance(error, EnrollmentError):
                code, retry = error.code, error.retry
            elif isinstance(error, UploadError):
                code, retry = "profile_upload_failed", error.retry
            elif isinstance(error, EngineUnavailable):
                code, retry = "enrollment_model_unavailable", True
            elif isinstance(error, (S3ConnectionError, HTTPClientError, OSError)):
                code, retry = "enrollment_io_failed", True
            else:
                code, retry = "profile_invalid", False
            saved = await self._until_lost(
                lambda: self.registry.fail(claim, code, retry, settings.clone_max_attempts), lost,
            )
            outcome = "retry" if retry and int(claim.record["attempt"]) < settings.clone_max_attempts else "failed"
            LOGGER.warning("clone_result status=%s code=%s", outcome if saved else "fenced", code)
            if isinstance(error, EngineUnavailable):
                raise
        finally:
            renewer.cancel()
            await asyncio.gather(renewer, return_exceptions=True)

    async def _enroll_voice(
        self, claim: CloneClaim, lost: asyncio.Event, renew: Callable[[], Awaitable[bool]],
    ) -> bool:
        settings = self.settings
        record = claim.record
        if not await self._until_lost(renew, lost):
            return False
        with tempfile.TemporaryDirectory(prefix="tts-enrollment-") as temp:
            reference = Path(temp) / "reference"
            wav = Path(temp) / "reference.wav"
            with _clone_phase("download"):
                await _blocking(self.store.get_reference, record, reference, settings.voice_upload_max_bytes)
            if lost.is_set():
                return False
            with _clone_phase("decode"):
                await _blocking(
                    normalize_reference, reference, wav, record["content_type"],
                    max_seconds=settings.voice_reference_max_seconds, timeout_ms=settings.voice_reference_timeout_ms,
                )
            async with self._engine_lock:
                if not await self._until_lost(renew, lost):
                    return False
                with _clone_phase("enroll"):
                    profile = await _blocking(self.engine.enroll_reference, wav, record["denoise"] == "1")
        blob = serialize_profile(profile)
        checksum = hashlib.sha256(blob).hexdigest()
        manifest = profile_manifest(settings, record, checksum)
        prefix = attempt_prefix(record["reference_key"], int(record["revision"]), claim.token)
        profile_key, manifest_key = f"{prefix}/profile.npz", f"{prefix}/manifest.json"
        if not await self._until_lost(renew, lost):
            return False
        with _clone_phase("upload"):
            await _blocking(self.store.put_private, profile_key, blob, "application/octet-stream")
            if not await self._until_lost(renew, lost):
                return False
            await _blocking(self.store.put_private, manifest_key, manifest, "application/json")
        with _clone_phase("commit"):
            return await self._until_lost(
                lambda: self.registry.finish(claim, profile_key, checksum, manifest_key), lost,
            )

    async def _cleanup(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await self.registry.sweep()
                for cleanup in await self.registry.cleanup_due():
                    if stop.is_set():
                        break
                    try:
                        await _blocking(self.store.delete_private, cleanup.key, cleanup.all_versions)
                    except (ClientError, S3ConnectionError, HTTPClientError, ValueError) as error:
                        LOGGER.warning("voice_cleanup_failed kind=%s", type(error).__name__)
                    else:
                        await self.registry.finish_cleanup(cleanup)
            except REDIS_ERRORS:
                LOGGER.warning("voice_cleanup_redis_unavailable")
            await _sleep_or_wake(stop, self.settings.heartbeat_ms / 1_000)
