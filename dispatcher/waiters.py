import asyncio
from contextlib import suppress
from dataclasses import dataclass

from redis.exceptions import RedisError

from shared.queue import Queue


@dataclass(slots=True)
class JobWaiters:
    changed: asyncio.Event
    watcher: asyncio.Task
    count: int = 0


class Notifications:
    def __init__(self, queue: Queue, redis, reconcile_ms: int, reconnect_ms: int):
        self.queue = queue
        self.redis = redis
        self.reconcile_seconds = reconcile_ms / 1_000
        self.reconnect_seconds = reconnect_ms / 1_000
        self.jobs: dict[str, JobWaiters] = {}
        self.listener: asyncio.Task | None = None

    def start(self) -> None:
        self.listener = asyncio.create_task(self._listen())

    async def close(self) -> None:
        tasks = [group.watcher for group in self.jobs.values()]
        if self.listener is not None:
            tasks.append(self.listener)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _listen(self) -> None:
        while True:
            try:
                async with self.redis.pubsub() as channel:
                    await channel.subscribe(self.queue.channel)
                    while True:
                        # A finite socket read with this API returns None on
                        # idle channels instead of disconnecting the subscriber.
                        message = await channel.get_message(timeout=self.reconnect_seconds)
                        if message is None:
                            continue
                        if message["type"] == "subscribe":
                            for group in self.jobs.values():
                                group.changed.set()
                        if message["type"] == "message":
                            group = self.jobs.get(message["data"])
                            if group is not None:
                                group.changed.set()
            except (RedisError, OSError):
                await asyncio.sleep(self.reconnect_seconds)

    async def _watch(self, job_id: str, changed: asyncio.Event) -> dict[str, str]:
        while True:
            changed.clear()
            status = await self.queue.status(job_id)
            # A cancellation racing a completed redis-py socket write can be
            # consumed by asyncio.wait_for on Python 3.11.
            if asyncio.current_task().cancelling():
                raise asyncio.CancelledError
            if status.get("state") not in {"queued", "running"}:
                return status
            with suppress(TimeoutError):
                async with asyncio.timeout(self.reconcile_seconds):
                    await changed.wait()

    async def wait(self, job_id: str) -> dict[str, str]:
        group = self.jobs.get(job_id)
        if group is None:
            changed = asyncio.Event()
            group = JobWaiters(changed, asyncio.create_task(self._watch(job_id, changed)))
            self.jobs[job_id] = group
        group.count += 1
        try:
            return await asyncio.shield(group.watcher)
        finally:
            group.count -= 1
            if group.count == 0:
                del self.jobs[job_id]
                group.watcher.cancel()
                await asyncio.gather(group.watcher, return_exceptions=True)
