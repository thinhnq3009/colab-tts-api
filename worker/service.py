import asyncio
import logging
import re
import tempfile
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Protocol

import numpy as np
from botocore.exceptions import ConnectionError as S3ConnectionError
from botocore.exceptions import HTTPClientError
from redis.exceptions import RedisError

from shared.queue import Claim, Queue

from .audio import SAMPLE_RATE, encode_mp3
from .config import WorkerSettings
from .model import EngineUnavailable
from .storage import UploadError


LOGGER = logging.getLogger(__name__)
REDIS_ERRORS = (RedisError, OSError, TimeoutError)
HEX_ID = re.compile(r"[0-9a-f]{32}")
HEX_DIGEST = re.compile(r"[0-9a-f]{64}")


class Engine(Protocol):
    sample_rate: int

    def synthesize(self, text: str, voice: str) -> np.ndarray: ...


class Store(Protocol):
    def put(self, path: Path, key: str) -> None: ...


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
    def __init__(self, queue: Queue, settings: WorkerSettings, engine: Engine, store: Store) -> None:
        self.queue = queue
        self.settings = settings
        self.engine = engine
        self.store = store
        self._ready = asyncio.Event()
        self._wake_heartbeat = asyncio.Event()
        self._engine_lock = asyncio.Lock()

    async def run(self, stop: asyncio.Event) -> None:
        # Each slot can encode/upload independently while this runtime shares one model.
        slots = self.settings.concurrency
        try:
            async with asyncio.TaskGroup() as group:
                group.create_task(self._heartbeat(stop))
                for _ in range(slots):
                    group.create_task(self._work(stop))
                await stop.wait()
                self._wake_heartbeat.set()
        finally:
            try:
                await self.queue.offline(self.settings.worker_id)
            except REDIS_ERRORS:
                pass  # Redis expires the heartbeat if the connection is unavailable.

    async def _heartbeat(self, stop: asyncio.Event) -> None:
        settings = self.settings
        delay = settings.reconnect_min_ms / 1_000
        while not stop.is_set():
            try:
                if not self._ready.is_set():
                    await self.queue.setup()
                await self.queue.heartbeat(settings.worker_id, settings.heartbeat_ttl_ms)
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
        while not stop.is_set():
            if not self._ready.is_set():
                await _sleep_or_wake(stop, delay)
                continue
            try:
                claim = await self.queue.claim(
                    settings.worker_id, settings.lease_ms, settings.max_attempts, settings.block_ms,
                )
            except REDIS_ERRORS:
                self._ready.clear()
                self._wake_heartbeat.set()
                await _sleep_or_wake(stop, delay)
                continue
            if claim is not None:
                await self._process(claim)

    async def _lease(self, claim: Claim, lost: asyncio.Event) -> None:
        interval = min(self.settings.heartbeat_ms, self.settings.lease_ms / 3) / 1_000
        retry = self.settings.reconnect_min_ms / 1_000
        expires = asyncio.get_running_loop().time() + self.settings.lease_ms / 1_000
        delay = interval
        while not lost.is_set():
            await _sleep_or_wake(lost, delay)
            if lost.is_set():
                break
            started = asyncio.get_running_loop().time()
            try:
                valid = await self.queue.renew(claim, self.settings.lease_ms)
            except REDIS_ERRORS:
                if asyncio.get_running_loop().time() >= expires:
                    lost.set()
                delay = min(retry, interval)
                continue
            if not valid:
                lost.set()
                break
            expires = started + self.settings.lease_ms / 1_000
            delay = interval

    async def _until_lost(self, action: Callable[[], Awaitable[bool]], lost: asyncio.Event) -> bool:
        while not lost.is_set():
            try:
                return await action()
            except REDIS_ERRORS:
                await _sleep_or_wake(lost, self.settings.reconnect_min_ms / 1_000)
        return False

    def _parameters(self, claim: Claim) -> tuple[str, str, float, float, float]:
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
        if not isinstance(voice, str) or voice not in settings.voices:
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
        return text, settings.voices[voice], speed, gain, pitch

    async def warmup(self) -> None:
        settings = self.settings
        started = time.perf_counter()
        samples = await _blocking(self.engine.synthesize, settings.warmup_text, settings.voices["f"])
        with tempfile.TemporaryDirectory(prefix="tts-") as temp:
            await self._encode(samples, Path(temp) / "audio.mp3", speed=1.0, gain=1.0, pitch=1.06)
        LOGGER.info("worker_warmed duration_ms=%.1f", (time.perf_counter() - started) * 1_000)

    async def _encode(self, samples: np.ndarray, path: Path, *, speed: float, gain: float, pitch: float) -> None:
        await _blocking(
            encode_mp3, samples, self.engine.sample_rate, path, speed=speed, gain=gain, pitch=pitch,
            timeout_ms=self.settings.ffmpeg_timeout_ms, max_seconds=self.settings.max_audio_seconds,
            max_bytes=self.settings.max_audio_bytes,
        )

    async def _process(self, claim: Claim) -> None:
        settings = self.settings
        lost = asyncio.Event()
        renewer = asyncio.create_task(self._lease(claim, lost))
        try:
            await self._deliver(claim, lost)
        except Exception as error:
            LOGGER.warning("task_error kind=%s", type(error).__name__)
            retry = isinstance(error, (S3ConnectionError, HTTPClientError, EngineUnavailable))
            if isinstance(error, UploadError):
                retry = error.retry
            await self._until_lost(lambda: self.queue.fail(claim, retry, settings.max_attempts), lost)
            if isinstance(error, EngineUnavailable):
                # Exit the unhealthy runtime so active replicas can handle further jobs.
                raise
        finally:
            renewer.cancel()
            await asyncio.gather(renewer, return_exceptions=True)

    async def _deliver(self, claim: Claim, lost: asyncio.Event) -> None:
        settings = self.settings
        text, voice, speed, gain, pitch = self._parameters(claim)
        async with self._engine_lock:
            if not await self._until_lost(lambda: self.queue.renew(claim, settings.lease_ms), lost):
                return
            started = time.perf_counter()
            samples = await _blocking(self.engine.synthesize, text, voice)
            generated = time.perf_counter()
        # Inference may cross the playback deadline before the next renewal tick.
        if not await self._until_lost(lambda: self.queue.renew(claim, settings.lease_ms), lost):
            return
        with tempfile.TemporaryDirectory(prefix="tts-") as temp:
            path = Path(temp) / "audio.mp3"
            await self._encode(samples, path, speed=speed, gain=gain, pitch=pitch)
            encoded = time.perf_counter()
            if not await self._until_lost(lambda: self.queue.renew(claim, settings.lease_ms), lost):
                return
            # Fenced attempts never overwrite one another. An uncommitted object can expire via S3 lifecycle.
            key = f"{settings.prefix}/{claim.digest}/{claim.token}.mp3"
            await _blocking(self.store.put, path, key)
            uploaded = time.perf_counter()
        if await self._until_lost(lambda: self.queue.finish(claim, key, settings.cache_ttl_ms), lost):
            LOGGER.info(
                "task_succeeded generation_ms=%.1f encode_ms=%.1f upload_ms=%.1f",
                (generated - started) * 1_000, (encoded - generated) * 1_000, (uploaded - encoded) * 1_000,
            )
