"""Tail protection for the standalone batch /v1/tts path only."""
import re

import numpy as np


class IncompleteSpeech(ValueError):
    pass


def split_point(text):
    """Prefer a nearby paragraph or clause boundary. Never slice a number or a word."""
    fallback = None
    for pattern in (r"\n+", r"(?<=[.!?])\s+|(?<=[。！？])", r"(?<=[,:;])\s+|(?<=[，；：])", r"\s+"):
        candidates = [m.start() for m in re.finditer(pattern, text)
                      if 0 < m.start() < len(text)
                      and text.rfind("[", 0, m.start()) <= text.rfind("]", 0, m.start())]
        if candidates:
            point = min(candidates, key=lambda i: abs(i - len(text) / 2))
            if len(text) * .2 <= point <= len(text) * .8:
                return point
            fallback = fallback or point
    return fallback


def synthesize_text(model, text, voice):
    from vieneu_utils.core_utils import gaps_to_silence, join_audio_chunks, max_expected_frames
    from vieneu_utils.phonemize_text import normalize_to_chunks_v3_with_gaps, phonemize_text_with_emotions

    rate = model.sample_rate
    max_frames = model.settings.max_new_frames
    clips, gaps = [], []

    def render(raw, depth):
        if depth > 8 or len(clips) >= 64:
            raise IncompleteSpeech()
        chunks, _ = normalize_to_chunks_v3_with_gaps(raw, max_chars=model.settings.max_chunk_chars)
        if not chunks:
            raise IncompleteSpeech()
        # The pinned SDK returns only the combined waveform, not each stop reason.
        # Measure one decoder budget at a time so a truncated middle part isn't hidden.
        if len(chunks) == 1:
            cap = min(max_frames, max_expected_frames(phonemize_text_with_emotions(chunks[0])))
            waveform = model.synthesize(raw, voice)
            if not waveform.size or not np.isfinite(waveform).all() or not waveform.any():
                raise IncompleteSpeech()
            # MOSS decodes 3,840 samples/frame at 48 kHz. VieNeu's short
            # utterance guard (13–28 frames) is distinct from a long text cutoff.
            frames = round(len(waveform) * 12.5 / rate)
            if frames < cap - 1 or (cap < max_frames and cap <= 28):
                clips.append(waveform)
                return
        point = split_point(raw)
        if point is None:
            raise IncompleteSpeech()
        left = raw[:point].rstrip()
        render(left, depth + 1)
        gaps.append("para" if raw[point] == "\n" else
                    "sentence" if left.endswith((".", "!", "?", "。", "！", "？")) else "minor")
        render(raw[point:].lstrip(), depth + 1)

    render(text.strip(), 0)
    return join_audio_chunks(clips, rate, silence_ps=gaps_to_silence(gaps)), len(clips)
