import asyncio
from types import SimpleNamespace

import pytest

from dispatcher.waiters import Notifications


pytestmark = pytest.mark.asyncio


async def test_completion_before_registration_is_read_from_durable_status():
    async def status(job_id):
        assert job_id == "cue"
        return {"state": "succeeded", "object_key": "local/committed.mp3"}

    notifications = Notifications(SimpleNamespace(status=status), None, 100, 100)
    async with asyncio.timeout(1):
        assert (await notifications.wait("cue"))["object_key"] == "local/committed.mp3"
    assert not notifications.jobs


async def test_lost_notice_reconciles_and_cancelling_one_waiter_leaves_other_attached():
    reading = asyncio.Event()
    release = asyncio.Event()
    checks = 0
    state = {"state": "running"}

    async def status(job_id):
        nonlocal checks
        assert job_id == "cue"
        checks += 1
        snapshot = state.copy()
        if checks == 1:
            reading.set()
            await release.wait()
        return snapshot

    notifications = Notifications(SimpleNamespace(status=status), None, 100, 100)
    first = asyncio.create_task(notifications.wait("cue"))
    second = asyncio.create_task(notifications.wait("cue"))
    try:
        async with asyncio.timeout(2):
            await reading.wait()
            assert notifications.jobs["cue"].count == 2
            first.cancel()
            await asyncio.gather(first, return_exceptions=True)
            assert notifications.jobs["cue"].count == 1
            assert checks == 1
            state.update(state="succeeded", object_key="local/committed.mp3")
            release.set()
            assert (await second)["state"] == "succeeded"
        assert not notifications.jobs
        assert checks == 2
    finally:
        first.cancel()
        second.cancel()
        await asyncio.gather(first, second, return_exceptions=True)
