import hashlib
import io
import shutil
import subprocess
import threading
import time
import wave
from dataclasses import replace

import numpy as np
import pytest

from worker import model
from worker.config import ONNX_CODEC_REVISION, ONNX_VOICE_PROFILE, WorkerSettings
from worker.enrollment import EnrollmentError, normalize_reference
from worker.profile_cache import (
    PROFILE_MAX_BYTES,
    ProfileCache,
    deserialize_profile,
    profile_manifest,
    serialize_profile,
    verify_profile,
)


@pytest.fixture
def ffmpeg_tools():
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("Install FFmpeg and ffprobe to test worker audio input")


def audio_samples(rate=48_000, seconds=0.5):
    return (0.25 * np.sin(np.arange(int(rate * seconds)) * (2 * np.pi * 440 / rate))).astype("float32")


def write_reference(path, *, rate=16_000, seconds=0.75, channels=1, signal="tone"):
    samples = audio_samples(rate, seconds)
    if signal == "silent":
        samples.fill(0)
    if signal == "clipped":
        samples = np.sign(samples)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((channels, 2, rate, 0, "NONE", ""))
        stream.writeframes(np.repeat(np.rint(samples * 32_767).astype("<i2"), channels).tobytes())


def reference_profile():
    return {
        "speaker_emb": np.linspace(0.01, 0.99, 192, dtype="<f4"),
        "codes": np.arange(80, dtype="<i8").reshape(5, 16),
    }


def test_profile_roundtrip_and_manifest_identity():
    settings = WorkerSettings(redis_url="redis://127.0.0.1:1", bucket="test-bucket")
    profile = reference_profile()
    blob = serialize_profile(profile)
    checksum = hashlib.sha256(blob).hexdigest()
    record = {
        "id": "clone-5352d9e3-6b0c-4b81-a908-490778857e4e", "revision": "1",
        "sha256": "a" * 64, "denoise": "1", "compatibility": "b" * 64,
    }
    manifest = profile_manifest(settings, record, checksum)
    decoded = verify_profile(blob, manifest, checksum, manifest)
    for key in profile:
        assert decoded[key].shape == profile[key].shape and decoded[key].dtype == profile[key].dtype
        np.testing.assert_array_equal(decoded[key], profile[key])
    with pytest.raises(ValueError, match="integrity"):
        verify_profile(blob + b"\x00", manifest, checksum, manifest)
    for changed in (
        profile_manifest(settings, {**record, "revision": "2"}, checksum),
        profile_manifest(settings, {**record, "denoise": "0"}, checksum),
        profile_manifest(replace(settings, codec_revision="c" * 40), record, checksum),
    ):
        with pytest.raises(ValueError, match="manifest"):
            verify_profile(blob, changed, checksum, manifest)


@pytest.mark.parametrize("field,value", [
    ("speaker_emb", np.full(192, np.nan, dtype="<f4")),
    ("speaker_emb", np.zeros(192, dtype="<f4")),
    ("speaker_emb", np.full(192, "text", dtype=object)),
    ("speaker_emb", np.ones((1, 192), dtype="<f4")),
    ("codes", np.full((5, 16), 1024, dtype="<i8")),
    ("codes", np.zeros((5, 16), dtype="<i4")),
    ("codes", np.zeros((101, 16), dtype="<i8")),
    ("codes", np.zeros((0, 16), dtype="<i8")),
])
def test_profile_rejects_untrusted_npz_types_shape_and_values(field, value):
    invalid = {**reference_profile(), field: value}
    output = io.BytesIO()
    np.savez_compressed(output, **invalid)
    with pytest.raises(ValueError):
        serialize_profile(invalid)
    with pytest.raises(ValueError):
        deserialize_profile(output.getvalue())


def test_profile_cache_is_lru_and_scopes_revisions_and_bytes():
    profile = reference_profile()
    profile_size = sum(array.nbytes for array in profile.values())
    cache = ProfileCache(max_entries=2, max_bytes=2 * profile_size)
    a = ("tenant-a", "voice", 1, "a" * 64)
    b = ("tenant-b", "voice", 1, "a" * 64)
    c = ("tenant-c", "voice", 1, "a" * 64)
    revised = ("tenant-a", "voice", 2, "b" * 64)
    cache.put(a, profile)
    cache.put(b, profile)
    assert cache.get(a) is profile
    cache.put(c, profile)
    assert cache.get(b) is None and cache.get(c) is profile
    cache.put(revised, profile)
    assert cache.get(a) is None and cache.get(revised) is profile
    cache.forget_voice(*revised[:2])
    assert cache.get(revised) is None and cache.get(c) is profile
    small = ProfileCache(max_entries=64, max_bytes=profile_size - 1)
    small.put(a, profile)
    assert small.get(a) is None
    with pytest.raises(ValueError):
        deserialize_profile(b"X" * (PROFILE_MAX_BYTES + 1))


def test_decode_valid_wav_and_mp3(ffmpeg_tools, tmp_path):
    source = tmp_path / "reference.wav"
    mp3 = tmp_path / "reference.mp3"
    output = tmp_path / "mono.wav"
    write_reference(source, rate=22_050, channels=2)
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(source), str(mp3)],
                   check=True, timeout=5)
    for path, content_type in ((source, "audio/wav"), (mp3, "audio/mpeg")):
        normalize_reference(path, output, content_type, max_seconds=2, timeout_ms=5_000)
        with wave.open(str(output), "rb") as stream:
            assert (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) == (48_000, 1, 2)
            # MP3 decoding can include a partial coded frame of encoder padding.
            assert stream.getnframes() == pytest.approx(36_000, abs=1_728 if path == mp3 else 2)
    with pytest.raises(EnrollmentError, match="reference_invalid_audio"):
        normalize_reference(mp3, output, "audio/wav", max_seconds=2, timeout_ms=5_000)


@pytest.mark.parametrize("options,error", [
    ({"signal": "silent"}, "reference_silent"),
    ({"signal": "clipped"}, "reference_clipping"),
    ({"channels": 4}, "reference_unsupported_audio"),
    ({"rate": 192_000}, "reference_unsupported_audio"),
    ({"seconds": 0.25}, "reference_too_short"),
    ({"seconds": 2.02}, "reference_too_long"),
])
def test_decode_rejects_out_of_policy_waveforms(ffmpeg_tools, tmp_path, options, error):
    source = tmp_path / "reference.wav"
    target = tmp_path / "output.wav"
    write_reference(source, **options)
    with pytest.raises(EnrollmentError, match=error):
        normalize_reference(source, target, "audio/wav", max_seconds=2, timeout_ms=5_000)
    assert not target.exists()


def test_decode_rejects_invalid_content_and_bounds_ffmpeg(ffmpeg_tools, tmp_path, monkeypatch):
    source = tmp_path / "reference.wav"
    target = tmp_path / "output.wav"
    source.write_bytes(b"invalid WAV data")
    with pytest.raises(EnrollmentError, match="reference_invalid_audio"):
        normalize_reference(source, target, "audio/wav", max_seconds=2, timeout_ms=5_000)
    write_reference(source)

    def timed_out(command, *, timeout, **kwargs):
        assert 0 < timeout <= 0.021
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(subprocess, "run", timed_out)
    with pytest.raises(EnrollmentError, match="reference_decode_timeout"):
        normalize_reference(source, target, "audio/wav", max_seconds=2, timeout_ms=20)


def _stalled_enrollment(pipe, settings):
    pipe.send(("ready", 48_000))
    request = pipe.recv()
    assert isinstance(request, model._EnrollRequest)
    threading.Event().wait(30)


def _healthy_model(pipe, settings):
    pipe.send(("ready", 48_000))
    while (request := pipe.recv()) is not None:
        if isinstance(request, model._EnrollRequest):
            assert type(request.denoise) is bool
            pipe.send(("profile", reference_profile()))
        else:
            assert isinstance(request, model._SynthesizeRequest)
            if isinstance(request.voice, str):
                assert request.voice == "preset"
            else:
                assert request.voice["codes"].shape == (5, 16)
            pipe.send(("audio", audio_samples()))


def test_enrollment_uses_distinct_hard_timeout_and_model_restarts(tmp_path, monkeypatch):
    settings = WorkerSettings(
        redis_url="redis://127.0.0.1:1", bucket="test-bucket", enable_enrollment=True,
        clone_timeout_ms=120, inference_timeout_ms=10_000, model_startup_ms=10_000, model_shutdown_ms=500,
    )
    monkeypatch.setattr(model, "_model_server", _stalled_enrollment)
    engine = model.VieNeuEngine(settings)
    try:
        started = time.monotonic()
        with pytest.raises(model.EngineUnavailable):
            engine.enroll_reference(tmp_path / "reference.wav", True)
        assert time.monotonic() - started < 2
        assert not engine._process.is_alive()
    finally:
        engine.close()

    monkeypatch.setattr(model, "_model_server", _healthy_model)
    restarted = model.VieNeuEngine(replace(settings, clone_timeout_ms=2_000))
    try:
        profile = restarted.enroll_reference(tmp_path / "reference.wav", False)
        np.testing.assert_array_equal(profile["codes"], reference_profile()["codes"])
        assert restarted.synthesize("cloned cue", profile).ndim == 1
        assert restarted.synthesize("preset cue", "preset").ndim == 1
    finally:
        restarted.close()


def test_cpu_cannot_advertise_clone_capabilities():
    cpu = WorkerSettings(
        redis_url="redis://127.0.0.1:1", bucket="test-bucket", model_device="cpu", namespace="staging:cpu",
        prefix="tts/staging/audio/cpu", voice_profile_version=ONNX_VOICE_PROFILE, codec_revision=ONNX_CODEC_REVISION,
    )
    for capability in ("enable_enrollment", "enable_clone_playback"):
        with pytest.raises(ValueError, match="CUDA"):
            replace(cpu, **{capability: True})
