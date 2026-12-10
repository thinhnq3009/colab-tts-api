import asyncio
import hashlib
import logging
import tempfile
import time
from collections.abc import Awaitable, Callable
from contextlib import contextmanager
from pathlib import Path

from botocore.exceptions import BotoCoreError, ClientError
from redis.exceptions import RedisError

from shared.voice_registry import CloneClaim
from shared.voices import attempt_prefix

from .enrollment import EnrollmentError, normalize_reference
from .model import EngineUnavailable
from .profile_cache import profile_manifest, serialize_profile
from .storage import UploadError

LOGGER = logging.getLogger(__name__)
REDIS_ERRORS = (RedisError, OSError, TimeoutError)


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


class VoiceEnrollment:
    def __init__(self, settings, registry, store, infer):
        self.settings, self.registry, self.store, self.infer = settings, registry, store, infer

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

    async def process(self, claim: CloneClaim) -> None:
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
        except (EnrollmentError, UploadError, EngineUnavailable, BotoCoreError, ClientError,
                OSError, TimeoutError, ValueError, KeyError) as error:
            if isinstance(error, EnrollmentError):
                code, retry = error.code, error.retry
            elif isinstance(error, UploadError):
                code, retry = "profile_upload_failed", error.retry
            elif isinstance(error, EngineUnavailable):
                code, retry = "enrollment_model_unavailable", True
            elif isinstance(error, ClientError):
                status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
                code, retry = "enrollment_io_failed", status >= 500 or status in {408, 409, 429}
            elif isinstance(error, (BotoCoreError, OSError, TimeoutError)):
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
            if not await self._until_lost(renew, lost):
                return False
            with _clone_phase("enroll"):
                async def renew_for_inference():
                    return await self._until_lost(renew, lost)

                profile = await self.infer(wav, record["denoise"] == "1", renew_for_inference, lost)
            if profile is None:
                return False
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

    async def cleanup(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await self.registry.sweep()
                for cleanup in await self.registry.cleanup_due():
                    if stop.is_set():
                        break
                    try:
                        await _blocking(self.store.delete_private, cleanup.key, cleanup.all_versions)
                    except (ClientError, BotoCoreError, ValueError) as error:
                        LOGGER.warning("voice_cleanup_failed kind=%s", type(error).__name__)
                    else:
                        await self.registry.finish_cleanup(cleanup)
            except REDIS_ERRORS:
                LOGGER.warning("voice_cleanup_redis_unavailable")
            await _sleep_or_wake(stop, self.settings.heartbeat_ms / 1_000)
