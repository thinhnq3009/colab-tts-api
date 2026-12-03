import asyncio
import logging
import signal
import sys

from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff

from shared.queue import Queue

from .config import WorkerSettings
from .model import EngineUnavailable, VieNeuEngine
from .service import Worker
from .storage import S3Store


LOGGER = logging.getLogger(__name__)


async def serve(settings: WorkerSettings, engine: VieNeuEngine) -> bool:
    timeout = settings.redis_timeout_ms / 1_000
    redis = Redis.from_url(
        settings.redis_url, decode_responses=True, socket_timeout=timeout,
        socket_connect_timeout=timeout, max_connections=settings.concurrency * 2 + 4,
        retry=Retry(NoBackoff(), 0),
    )
    store = None
    try:
        store = S3Store(settings)
        worker = Worker(Queue(redis, settings.namespace), settings, engine, store)
        await worker.warmup()
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        if sys.platform != "win32":
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(sig, stop.set)
        restart = False
        try:
            await worker.run(stop)
        except* EngineUnavailable:
            restart = True
        return restart
    finally:
        await redis.aclose()
        if store is not None:
            store.close()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        settings = WorkerSettings.from_env()
    except ValueError as error:
        LOGGER.error("invalid_worker_configuration %s", error)
        return 1
    engine = None
    try:
        LOGGER.info("loading_model_and_preset_voices")
        engine = VieNeuEngine(settings)
        return 75 if asyncio.run(serve(settings, engine)) else 0
    except KeyboardInterrupt:
        return 130
    except EngineUnavailable as error:
        LOGGER.error("worker_model_unavailable %s", error)
        return 1
    except Exception as error:
        LOGGER.error("worker_stopped kind=%s", type(error).__name__)
        return 1
    finally:
        if engine is not None:
            engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
