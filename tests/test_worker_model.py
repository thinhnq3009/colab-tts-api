import threading
import time
from dataclasses import replace

import pytest

from worker import model
from worker.config import ONNX_CODEC_REVISION, ONNX_VOICE_PROFILE, WorkerSettings


def _stalled_model(pipe, settings):
    pipe.send(("ready", 24_000))
    pipe.recv()
    threading.Event().wait(30)


def test_cpu_worker_requires_independent_namespace_and_profile():
    with pytest.raises(ValueError, match="namespace"):
        WorkerSettings(redis_url="redis://unused", bucket="test-bucket", model_device="cpu")
    settings = WorkerSettings(
        redis_url="redis://unused", bucket="test-bucket", model_device="cpu", namespace="tts:staging:cpu",
        prefix="tts/staging/audio/cpu", voice_profile_version=ONNX_VOICE_PROFILE, codec_revision=ONNX_CODEC_REVISION,
    )
    assert settings.onnx_threads == 2
    with pytest.raises(ValueError, match="codec"):
        replace(settings, codec_revision="0" * 40)
    with pytest.raises(ValueError, match="profile"):
        replace(settings, voice_profile_version="vi-presets-v1")
    with pytest.raises(ValueError, match="CUDA"):
        WorkerSettings(redis_url="redis://unused", bucket="test-bucket", namespace=settings.namespace)


def test_model_inference_is_killed_when_hard_timeout_expires(monkeypatch):
    monkeypatch.setattr(model, "_model_server", _stalled_model)
    settings = WorkerSettings(redis_url="redis://127.0.0.1:1", bucket="test-bucket", model_startup_ms=10_000,
                              inference_timeout_ms=120, model_shutdown_ms=500)
    engine = model.VieNeuEngine(settings)
    try:
        assert engine.sample_rate == 24_000
        assert engine._process.is_alive()
        started = time.monotonic()
        with pytest.raises(model.EngineUnavailable):
            engine.synthesize("synthetic timeout test", "synthetic preset")
        assert time.monotonic() - started < 2
        assert not engine._process.is_alive()
    finally:
        engine.close()
