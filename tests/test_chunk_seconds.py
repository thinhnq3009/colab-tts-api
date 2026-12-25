from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from dispatcher.config import Settings
from universal.api import checksum, router
from universal.config import chunk_seconds
from universal.pipeline import Pipeline, YIELD


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint,options,expected", [
    ("ocr", {}, {"ocr": 20}),
    ("stt", {}, {"stt": 10}),
    ("ocr", {"ocr_chunk_seconds": 15}, {"ocr": 15}),
    ("stt", {"stt_chunk_seconds": 7}, {"stt": 7}),
    ("video/jobs", {"source_mode": "hybrid", "ocr_chunk_seconds": 12, "stt_chunk_seconds": 5},
     {"ocr": 12, "stt": 5}),
])
async def test_recognition_chunks(endpoint, options, expected):
    app = FastAPI()
    app.include_router(router(Settings(), SimpleNamespace(identify=lambda _: ("tenant", None))))
    media = {"content_type": "video/mp4", "size": 20, "sha256": "a"*64}
    app.state.video_s3 = SimpleNamespace(_run=AsyncMock(return_value={
        "ContentLength": 20, "ContentType": "video/mp4", "ChecksumSHA256": checksum(media["sha256"]), "ETag": "v1",
    }))
    queue = app.state.video_queue = AsyncMock()
    queue.replay.return_value = None
    queue.submit.return_value = ("created", "a"*32)
    queue.workers.return_value = {}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test",
                                 headers={"Idempotency-Key": "sample"}) as client:
        result = await client.post("/v1/"+endpoint, json={"media": media, **options})
        assert result.status_code == 202, result.text
        spec = queue.submit.await_args.args[2]
        for kind, seconds in expected.items():
            assert spec[kind+"_chunk_seconds"] == seconds
        job = {"state": "QUEUED", "deadline": 1, "spec": spec}
        queue.status.return_value = (job, {k: {"state": "READY"} for k in expected}, True)
        status = await client.get("/v1/jobs/"+result.json()["id"])
        assert {k: v["chunk_seconds"] for k, v in status.json()["stages"].items()} == expected
        for invalid in (0, 31, 1.5, True):
            bad = {"media": media, **options, next(iter(expected))+"_chunk_seconds": invalid}
            assert (await client.post("/v1/"+endpoint, json=bad)).status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,seconds", [("ocr", 20), ("stt", 10), ("ocr", 15), ("stt", 7)])
async def test_resume_final_chunk(kind, seconds, tmp_path, monkeypatch):
    assert chunk_seconds({}, kind) == (2 if kind == "ocr" else 8)
    spec = {kind+"_chunk_seconds": seconds, "media": {}, "roi": [0, 0, 1, 1], "source_language": "auto"}
    claim = SimpleNamespace(inputs={"prepare": {}}, stage={"checkpoints": {"0": {}}}, job={"spec": spec})
    media = SimpleNamespace(get=lambda _: AsyncMock())
    pipeline = Pipeline(None, None, media, None, None, {})
    start = seconds*1000
    pipeline.read = AsyncMock(return_value={"duration": start+400, "video": {}})
    pipeline.output = AsyncMock()
    pipeline.checkpoint = AsyncMock()
    monkeypatch.setattr("universal.pipeline.video_ocr_geometry", lambda *_: {})
    extract = AsyncMock(return_value=[tmp_path] if kind == "ocr" else tmp_path)
    monkeypatch.setattr("universal.pipeline.blocking", extract)
    model = SimpleNamespace(run=AsyncMock(return_value=[[]] if kind == "ocr" else [{"text": ""}]))
    assert await pipeline.source(claim, tmp_path, model, 2, ocr=kind == "ocr") is YIELD
    assert extract.await_args.args[3:5] == (start, 400)
    assert pipeline.checkpoint.await_args.args[1] == str(start)
