import sys
from types import SimpleNamespace

import numpy as np
import pytest

from universal.speech import IncompleteSpeech, split_point, synthesize_text


def test_standalone_tts_splits_only_at_boundaries_and_recovers_cap(monkeypatch):
    calls = []

    def speak(text, voice):
        calls.append(text)
        return np.ones(24000 if text == "Một câu, hai câu." else 1000)

    core = SimpleNamespace(gaps_to_silence=lambda gaps: [0] * len(gaps),
                           max_expected_frames=lambda text: 999,
                           join_audio_chunks=lambda clips, *args, **kw: np.concatenate(clips))
    phone = SimpleNamespace(normalize_to_chunks_v3_with_gaps=lambda text, **kw: ([text], []),
                            phonemize_text_with_emotions=lambda text: text)
    monkeypatch.setitem(sys.modules, "vieneu_utils.core_utils", core)
    monkeypatch.setitem(sys.modules, "vieneu_utils.phonemize_text", phone)
    model = SimpleNamespace(settings=SimpleNamespace(max_new_frames=300, max_chunk_chars=256),
                            sample_rate=1000, synthesize=speak)
    waveform, parts = synthesize_text(model, "Một câu, hai câu.", "test")
    assert calls == ["Một câu, hai câu.", "Một câu,", "hai câu."]
    assert parts == 2 and len(waveform) == 2000
    calls.clear()
    assert synthesize_text(model, "Xin chào!", "test")[1] == 1
    assert calls == ["Xin chào!"]
    assert split_point("3.14159265") is None
    assert split_point("你好。再见。") == 3
    assert split_point("[thở dài]") is None
    phone.normalize_to_chunks_v3_with_gaps = lambda text, max_chars: (
        [text[i:i + max_chars] for i in range(0, len(text), max_chars)], [])
    for size in (255, 256, 257):
        calls.clear()
        phrase = "a" * 126 + ", " + "b" * (size - 128)
        assert synthesize_text(model, phrase, "test")[1] == (1 if size <= 256 else 2)
        assert " ".join(calls) == phrase
    model.synthesize = lambda *args: np.zeros(1000)
    with pytest.raises(IncompleteSpeech):
        synthesize_text(model, "Im lặng", "test")
    model.synthesize = lambda *args: np.ones(24000)
    with pytest.raises(IncompleteSpeech):
        synthesize_text(model, "Không", "test")


def test_batch_mp3_encoder_preserves_more_than_45_seconds(monkeypatch, tmp_path):
    import shutil
    from universal.engine_child import TTSEngine
    from universal.media import probe
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg required")
    engine = TTSEngine.__new__(TTSEngine)
    engine.model = SimpleNamespace(sample_rate=24000)
    engine.settings = SimpleNamespace(voices={"preset": "test"}, ffmpeg_timeout_ms=3000)
    audio = np.sin(np.arange(24000 * 48) / 20).astype("float32")
    monkeypatch.setattr("universal.speech.synthesize_text", lambda *args: (audio, 3))
    path = tmp_path / "speech.mp3"
    report = engine.run([{"text": "Một đoạn dài.", "path": str(path)}], "preset", standalone=True)
    assert report == {"parts": 3}
    assert 47500 <= probe(path)["duration"] <= 48500
