"""Local playback fixture. Only the inference engine is replaced with a tone."""

import asyncio
import json
import os
import time
from pathlib import Path

import numpy as np
from redis.asyncio import Redis

from shared.queue import Queue
from worker.config import WorkerSettings
from worker.service import Worker
from worker.storage import S3Store


class StageTimes:
    def __init__(self):
        self.stages = {}

    def finish(self):
        with Path(os.environ["TTS_TEST_METRICS"]).open("a", encoding="utf-8") as output:
            output.write(json.dumps(self.stages) + "\n")
        self.stages.clear()


async def main():
    settings = WorkerSettings.from_env()
    assert settings.redis_url.split("@")[-1].startswith("127.0.0.1:")
    assert settings.s3_endpoint.startswith("http://127.0.0.1:")
    timings = StageTimes()

    class TimedQueue(Queue):
        async def claim(self, *args, **kwargs):
            claim = await super().claim(*args, **kwargs)
            if claim:
                status = await self.status(claim.job_id)
                timings.stages["queue_to_claim_ms"] = time.time() * 1000 - int(status["entry"].split("-")[0])
            return claim

        async def finish(self, *args, **kwargs):
            success = await super().finish(*args, **kwargs)
            if success:
                timings.finish()
            return success

    class Tone:
        sample_rate = 48_000

        def synthesize(self, text, voice):
            started = time.perf_counter()
            waveform = np.sin(2 * np.pi * 440 * np.arange(12_000) / self.sample_rate) * 0.2
            timings.stages["tone_generation_ms"] = 1000 * (time.perf_counter() - started)
            self.generated = time.perf_counter()
            return waveform.astype("float32")

    class TimedStore(S3Store):
        def put(self, path, key):
            start = time.perf_counter()
            timings.stages["postprocess_to_upload_start_ms"] = 1000 * (start - engine.generated)
            super().put(path, key)
            timings.stages["upload_ms"] = 1000 * (time.perf_counter() - start)

    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    engine = Tone()
    store = TimedStore(settings)
    try:
        await Worker(TimedQueue(redis, settings.namespace), settings, engine, store).run(asyncio.Event())
    finally:
        store.close()
        await redis.aclose()


if __name__ == "__main__":
    asyncio.run(main())
