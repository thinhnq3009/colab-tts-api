import asyncio
import threading
from urllib.parse import parse_qs, urlsplit

import pytest

from dispatcher.config import Settings
from dispatcher.signing import S3Signer


@pytest.mark.asyncio
async def test_twenty_signatures_wait_at_capacity_and_cancelled_threads_keep_their_slots(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "local-test-access")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "local-test-secret")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    signer = S3Signer(Settings(bucket="test-bucket", endpoint="http://127.0.0.1:1", s3_addressing_style="path",
                               signing_concurrency=2, signed_url_seconds=25))
    ready = threading.Event()
    release = threading.Event()
    lock = threading.Lock()
    submitted = []
    active = 0
    maximum = 0
    submit = signer.executor.submit
    generate = signer.client.generate_presigned_url

    def counted_submit(*args, **kwargs):
        submitted.append(args[1])
        return submit(*args, **kwargs)

    def delayed_generate(*args, **kwargs):
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
            if active == 2:
                ready.set()
        try:
            assert release.wait(4)
            return generate(*args, **kwargs)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(signer.executor, "submit", counted_submit)
    monkeypatch.setattr(signer.client, "generate_presigned_url", delayed_generate)
    abandoned = [asyncio.create_task(signer(f"abandoned-{i}")) for i in range(2)]
    clients = []
    try:
        assert await asyncio.to_thread(ready.wait, 3)
        for task in abandoned:
            task.cancel()
        await asyncio.gather(*abandoned, return_exceptions=True)
        clients = [asyncio.create_task(signer(f"local/cue-{i}.mp3")) for i in range(20)]
        cancelled_while_queued = asyncio.create_task(signer("queued-cancellation"))
        clients.append(cancelled_while_queued)
        await asyncio.sleep(0)
        assert submitted == ["abandoned-0", "abandoned-1"]
        assert all(not task.done() for task in clients)
        cancelled_while_queued.cancel()
        await asyncio.gather(cancelled_while_queued, return_exceptions=True)
        release.set()
        urls = await asyncio.wait_for(asyncio.gather(*clients[:-1]), 5)
        assert maximum == 2
        assert len(submitted) == 22
        assert "queued-cancellation" not in submitted
        for index, url in enumerate(urls):
            target = urlsplit(url)
            query = parse_qs(target.query)
            assert target.netloc == "127.0.0.1:1"
            assert target.path == f"/test-bucket/local/cue-{index}.mp3"
            assert query["X-Amz-Expires"] == ["25"]
            assert query["X-Amz-Algorithm"] == ["AWS4-HMAC-SHA256"]
            assert query["X-Amz-Signature"][0]
    finally:
        release.set()
        for task in clients + abandoned:
            task.cancel()
        await asyncio.gather(*clients, *abandoned, return_exceptions=True)
        await signer.close()
