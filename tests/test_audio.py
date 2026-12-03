import json
import shutil
import subprocess

import numpy as np
import pytest

from worker.audio import AudioError, encode_mp3


SOURCE_RATE = 24_000


def tone(amplitude=0.2, seconds=2):
    return amplitude * np.sin(2 * np.pi * 440 * np.arange(seconds * SOURCE_RATE) / SOURCE_RATE)


def encode(samples, path, **settings):
    defaults = {"speed": 1.0, "gain": 1.0, "pitch": 1.0, "max_seconds": 4,
                "max_bytes": 100_000, "timeout_ms": 3_000}
    encode_mp3(samples, SOURCE_RATE, path, **(defaults | settings))


@pytest.fixture
def ffmpeg_tools():
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("Install FFmpeg and FFprobe to run media tests")


def test_worker_media_codec_speed_gain_and_pitch(tmp_path, ffmpeg_tools):
    baseline = tmp_path / "baseline.mp3"
    processed = tmp_path / "processed.mp3"
    wave = tone()
    encode(wave, baseline)
    encode(wave, processed, speed=1.5, gain=1.4, pitch=1.06)
    metadata = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "stream=codec_name,channels,sample_rate,bit_rate",
        "-of", "json", str(processed),
    ], timeout=5))
    assert metadata["streams"] == [{"codec_name": "mp3", "channels": 1, "sample_rate": "24000", "bit_rate": "96000"}]

    def decode(path):
        audio = subprocess.check_output([
            "ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-",
        ], timeout=5)
        return np.frombuffer(audio, dtype="<f4")

    raw = decode(baseline)
    output = decode(processed)
    assert len(raw) / len(output) == pytest.approx(1.5, rel=0.07)
    assert np.std(output) / np.std(raw) == pytest.approx(1.4, rel=0.08)
    frequencies = np.fft.rfftfreq(len(output), d=1 / SOURCE_RATE)
    peak = frequencies[np.argmax(np.abs(np.fft.rfft(output)))]
    assert peak == pytest.approx(440 * 1.06, abs=4)


def test_worker_limits_volume_and_encoded_size(tmp_path, ffmpeg_tools):
    loud = tmp_path / "loud.mp3"
    encode(tone(amplitude=0.95), loud, gain=1.4)
    audio = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(loud), "-f", "f32le", "-"], timeout=5)
    assert np.max(np.abs(np.frombuffer(audio, dtype="<f4"))) < 1
    with pytest.raises(AudioError):
        encode(tone(), tmp_path / "oversized.mp3", max_bytes=50)


@pytest.mark.parametrize("kind", ["silent", "non-finite", "stereo", "too long"])
def test_invalid_waveforms_fail_before_encoding(tmp_path, monkeypatch, kind):
    invalid = {
        "silent": np.zeros(24),
        "non-finite": np.array([0, np.nan]),
        "stereo": np.ones((2, 24)),
        "too long": np.ones(4 * SOURCE_RATE + 1),
    }
    monkeypatch.setattr("worker.audio.subprocess.run", lambda *args, **kwargs: pytest.fail("started FFmpeg"))
    with pytest.raises(AudioError):
        encode(invalid[kind], tmp_path / "invalid.mp3")
