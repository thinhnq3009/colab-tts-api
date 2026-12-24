import hashlib
import json
import shutil
import zipfile
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest

from dispatcher.app import create_app
from dispatcher.config import Settings
from universal import review
from universal.engine_child import TTSEngine
from worker.model import _VieNeuModel


def test_review_cache(tmp_path, monkeypatch):
    package = tmp_path / "mock.zip"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("update/model.safetensors", b"checkpoint")
        archive.writestr("update/tokenizer_config.json", json.dumps(
            {"tokenizer_class": "TokenizersBackend", "extra_special_tokens": ["<|style_0|>"]}))
        archive.writestr("voices_v3_turbo.json", json.dumps(
            {"presets": {review.PRESET: {"speaker_emb": [0] * 192}}}))
    monkeypatch.setattr(review, "SHA256", hashlib.sha256(package.read_bytes()).hexdigest())
    monkeypatch.setenv("S3_BUCKET", "review-bucket")
    s3 = Mock()
    monkeypatch.setattr("boto3.client", lambda *a, **kw: s3)
    s3.download_file.side_effect = lambda bucket, key, dest: shutil.copyfile(package, dest)
    drive = tmp_path / "drive"
    for i in range(2):
        dest = tmp_path / f"ssd-{i}"
        review.prepare(drive, dest)
        assert (dest / "update/model.safetensors").read_bytes() == b"checkpoint"
        config = json.loads((dest / "update/tokenizer_config.json").read_text())
        assert config == {"tokenizer_class": "PreTrainedTokenizerFast", "additional_special_tokens": ["<|style_0|>"]}
    s3.download_file.assert_called_once()
    assert s3.download_file.call_args.args[:2] == ("review-bucket", review.KEY)
    (drive / "review-merged.zip").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        review.prepare(drive, tmp_path / "broken")
    assert not (tmp_path / "broken").exists()


def test_review_engine_isolated(monkeypatch):
    monkeypatch.setenv("UAI_DEVICE", "cuda")
    monkeypatch.setenv("UAI_REVIEW_MODEL", "/model")
    samples = np.ones(4800)
    loaded = Mock(sample_rate=48000)
    loaded.list_preset_voices.return_value = [("Huyền", review.PRESET)]
    loaded.infer.return_value = samples
    load = Mock(return_value=loaded)
    monkeypatch.setattr(_VieNeuModel, "_load_cuda", load)
    mp3 = Mock()
    monkeypatch.setattr("worker.audio.encode_mp3", mp3)
    engine = TTSEngine.__new__(TTSEngine)
    engine.settings = SimpleNamespace(voices={"ngoc-huyen": "Ngọc Huyền"}, max_new_frames=300,
                                      max_chunk_chars=256, ffmpeg_timeout_ms=5000)
    engine.model = Mock(sample_rate=48000)
    engine.model.synthesize.return_value = samples
    cue = [{"text": "Xin chào.", "path": "sample.mp3"}]
    for voice in [review.SLUG, "ngoc-huyen", review.SLUG]:
        assert engine.run(cue, voice) == [100]
    load.assert_called_once_with(engine.settings, "/model")
    assert loaded.infer.call_args.kwargs["voice"] == review.PRESET
    assert loaded.infer.call_args.kwargs["temperature"] == .75
    engine.model.synthesize.assert_called_once_with("Xin chào.", "Ngọc Huyền")
    assert [call.kwargs["pitch"] for call in mp3.call_args_list] == [1, 1.06, 1]


@pytest.mark.asyncio
async def test_review_batch_only(redis_url, monkeypatch):
    import moto
    import boto3

    with moto.mock_aws():
        boto3.client("s3", region_name="us-east-1").create_bucket(Bucket="review-test")
        app = create_app(Settings(redis_url=redis_url, region="us-east-1", bucket="review-test",
                                  universal_video_enabled=True, api_key="local-only"))
        headers = {"Authorization": "Bearer local-only", "Idempotency-Key": "review-test"}
        payload = {"voice": review.SLUG, "text": "Chuyện bắt đầu vào một đêm mưa."}
        async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            queue = app.state.video_queue
            assert (await client.post("/v1/tts", headers=headers, json=payload)).status_code == 422
            for worker, sha in [("cpu", ""), ("gpu", review.SHA256)]:
                await queue.runtime(worker, 45000)
                await queue.run("advertise", worker, 30000, json.dumps({"configured": ["tts"], "review_model": sha}))
            for path, expected in [("/v1/voices", True), ("/api/tts/voices", False)]:
                voices = (await client.get(path)).json()["voices"]
                assert (review.SLUG in {v["slug"] for v in voices}) == expected
            result = await client.post("/v1/tts", headers=headers, json=payload)
            assert result.status_code == 202, result.text
            jid = result.json()["id"]
            job, _, _ = await queue.status(jid, "default")
            assert job["spec"]["voice"]["model"] == review.SHA256
            assert job["spec"]["tts_options"]["pitch"] == 1
            monkeypatch.setenv("UAI_REVIEW_MODEL", "/model")
            for device in ["cpu", "cuda"]:
                monkeypatch.setenv("UAI_DEVICE", device)
                assert (jid in {item.job_id for item in await queue.ready()}) == (device == "cuda")


def test_legacy_worker_blocks_review_and_allowlist(monkeypatch):
    gpu = {"configured": ["tts"], "review_model": review.SHA256}
    assert not review.available({"gpu": gpu, "legacy": {"configured": ["tts"]}})
    assert review.available({"gpu": gpu, "legacy": {"configured": ["ocr"]}})
    monkeypatch.setenv("TTS_ENABLED_VOICES", "f,ngoc-huyen")
    assert not Settings.from_env().review_enabled
    monkeypatch.setenv("TTS_ENABLED_VOICES", "f, huyen-review")
    cfg = Settings.from_env()
    assert cfg.review_enabled and cfg.enabled_voices == {"f"}
