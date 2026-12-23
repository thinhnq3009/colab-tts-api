"""Long STT only. Times outside the model subprocess are absolute milliseconds."""
import wave
from pathlib import Path

from .config import ALIGNER_REPO, ALIGNER_REVISION, qwen_options

WINDOW_MS = 60_000
CONTEXT_MS = 1_000
RATE = 16_000


def timed_words(text, items, start, end, partial=None):
    """Map the aligner's punctuation-free units back to exact transcript spans."""
    positions = [i for i, char in enumerate(text) if char.isalnum() or char == "'"]
    plain = "".join(text[i] for i in positions)
    words, cursor, valid = [], 0, True
    for item in items:
        label = item.text
        if not label or not plain.startswith(label, cursor):
            valid = False
            break
        left = positions[cursor]
        cursor += len(label)
        right = positions[cursor - 1] + 1
        begin = max(start, start + round(item.start_time * 1000))
        stop = min(end, start + round(item.end_time * 1000))
        if stop <= begin or (words and begin < words[-1]["end_ms"]):
            valid = False
            continue
        words.append({"text": text[left:right], "start_ms": begin, "end_ms": stop,
                      "left": left, "right": right})
    if valid and cursor == len(plain):
        return words
    if partial is not None and len(words) > len(partial):
        partial[:] = words
    return []


def subtitle_rows(text, words, start, end, language):
    if not words:
        return [dict(start_ms=start, end_ms=end, language=language, text=text, tokens=[])]
    result, first, left = [], 0, 0
    for i, word in enumerate(words):
        following = words[i + 1] if i + 1 < len(words) else None
        right = following["left"] if following else len(text)
        punctuation = text[word["right"]:right]
        if following and (following["start_ms"] - word["end_ms"] < 450
                          and not any(mark in punctuation for mark in "。！？!?；;…")
                          and right - left < 28 and word["end_ms"] - words[first]["start_ms"] < 6000):
            continue
        tokens = [{k: t[k] for k in ("text", "start_ms", "end_ms")} for t in words[first:i+1]]
        result.append(dict(start_ms=tokens[0]["start_ms"], end_ms=tokens[-1]["end_ms"],
                           language=language, text=text[left:right].strip(), tokens=tokens))
        first, left = i + 1, right
    return result


def _mid(token):
    return (token["start_ms"] + token["end_ms"]) // 2


def trim_context(text, words, begin, end):
    # Adjacent windows both hear boundary speech. Only the core owns a token.
    owned = [w for w in words if begin <= _mid(w) < end]
    if not owned:
        return "", []
    left = 0 if owned[0] is words[0] else owned[0]["left"]
    last = words.index(owned[-1])
    right = words[last + 1]["left"] if last + 1 < len(words) else len(text)
    return text[left:right], [dict(w, left=w["left"] - left, right=w["right"] - left) for w in owned]


def merge_windows(pages):
    """Resolve rounding differences at a seam, never dedup by text alone."""
    rows = []
    for page in pages:
        if page and rows:
            prev, curr = rows[-1], page[0]
            a, b = prev["tokens"], curr["tokens"]
            if (a and b and not prev.get("partial") and not curr.get("partial")
                    and a[-1]["text"] == b[0]["text"]):
                overlap = min(a[-1]["end_ms"], b[0]["end_ms"]) - max(a[-1]["start_ms"], b[0]["start_ms"])
                shortest = min(t["end_ms"] - t["start_ms"] for t in (a[-1], b[0]))
                if overlap * 2 >= shortest:
                    if len(b) == 1:
                        page = page[1:]
                    else:
                        pos = curr["text"].find(b[1]["text"], len(b[0]["text"]))
                        if pos >= 0:
                            page = [dict(curr, tokens=b[1:], start_ms=b[1]["start_ms"],
                                         text=curr["text"][pos:]), *page[1:]]
        rows.extend(page)
    return rows


def context_spans(spans, samples):
    """Give adjacent forced VAD cuts context while retaining disjoint ownership."""
    for i, (start, end) in enumerate(spans):
        left, right = start, end
        if i and start - spans[i-1][1] < RATE // 10:
            left = max(0, start - RATE // 2)
        if i + 1 < len(spans) and spans[i+1][0] - end < RATE // 10:
            right = min(samples, end + RATE // 2)
        yield (left, right), (start, end)


def _read(path):
    import numpy as np
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("invalid_pcm")
        return np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype("float32") / 32768


class ChineseSpeech:
    """Loaded lazily in the isolated ASR environment, never in the dispatcher."""
    def __init__(self, asr, cache):
        import torch
        from qwen_asr import Qwen3ForcedAligner
        from silero_vad import load_silero_vad

        self.asr = asr
        self.vad = load_silero_vad()
        path = cache.hf(ALIGNER_REPO, ALIGNER_REVISION, ["*.json", "*.txt", "*.safetensors"])
        self.aligner = Qwen3ForcedAligner.from_pretrained(
            str(path), **qwen_options(torch))

    def align(self, audio, start, end, text, language, partial=None, *, pads=(0, 160)):
        if not any(ch.isalnum() for ch in text):
            return []
        for pad in pads:
            try:
                if pad:
                    import numpy as np
                    clip = np.pad(audio, pad * 16)
                else:
                    clip = audio
                result, = self.aligner.align(audio=(clip, RATE), text=text, language=language)
                aligned = timed_words(text, result, start - pad, end, partial)
                if aligned and aligned[0]["start_ms"] >= start:
                    return aligned
            except (ValueError, IndexError, OverflowError):
                # Bad timestamp predictions are recoverable. Never swallow CUDA/OOM errors.
                continue
        return []

    def transcribe(self, clips, language):
        return self.asr.transcribe(audio=[(clip, RATE) for clip in clips], language=language)

    def recognize(self, audio, span, result, language, offset, core_start, core_end, depth=0):
        start, end = span
        text = result.text.strip()
        if not text:
            retried, = self.transcribe([audio[start:end]], language)
            result = retried
            text = retried.text.strip()
            if not text:
                return []
        # A token ceiling can end generation without an error. Retry smaller spans.
        if len(self.asr.processor.tokenizer.encode(text)) >= 240:
            if depth >= 3 or end - start < RATE:
                raise ValueError("asr_token_limit")
            mid = (start + end) // 2
            extra = min(RATE // 2, (end - start) // 8)
            parts = [(start, mid + extra), (mid - extra, end)]
            boundary = offset + mid // 16
            cores = [(core_start, min(boundary, core_end)), (max(boundary, core_start), core_end)]
            results = self.transcribe([audio[a:b] for a, b in parts], language)
            return merge_windows([self.recognize(audio, part, item, language, offset, a, b, depth + 1)
                                  for part, item, (a, b) in zip(parts, results, cores, strict=True) if a < b])
        begin, stop = offset + start // 16, offset + end // 16
        lang = result.language or language or "Chinese"
        partial = []
        words = self.align(audio[start:end], begin, stop, text, lang, partial)
        if words:
            text, words = trim_context(text, words, core_start, core_end)
            if not words:
                return []
        elif begin < core_start or stop > core_end:
            # No word times: transcribe just the owned audio, not both copies of the overlap.
            begin, stop = max(core_start, begin), min(core_end, stop)
            if begin >= stop:
                return []
            clip = audio[(begin-offset)*16:(stop-offset)*16]
            cropped, = self.transcribe([clip], language)
            return self.recognize(clip, (0, len(clip)), cropped, language, begin, begin, stop, depth)
        if not words and partial:
            tokens = [{k: t[k] for k in ("text", "start_ms", "end_ms")} for t in partial
                      if begin <= t["start_ms"] < t["end_ms"] <= stop]
            return [dict(start_ms=begin, end_ms=stop, language=lang, text=text,
                         tokens=tokens, partial=bool(tokens))]
        return subtitle_rows(text, words, begin, stop, lang)

    def run(self, path, offset, core_start, core_end, language, batch, repairs=None):
        audio = _read(Path(path))
        if repairs is not None:
            result = {}
            for cue in repairs:
                begin, stop = cue["start_ms"], cue["end_ms"]
                # Use different padding from the automatic attempts. Replaying an
                # identical deterministic alignment would reproduce the same gap.
                words = self.align(audio[(begin-offset)*16:(stop-offset)*16], begin, stop,
                                   cue["text"], cue["language"], pads=(80, 320, 480))
                result[cue["id"]] = [{k: w[k] for k in ("text", "start_ms", "end_ms")} for w in words]
            return result

        import torch
        from silero_vad import get_speech_timestamps
        spans = get_speech_timestamps(torch.from_numpy(audio), self.vad, sampling_rate=RATE,
                                      min_speech_duration_ms=100, min_silence_duration_ms=300,
                                      speech_pad_ms=80, max_speech_duration_s=12)
        spans = [(s["start"], s["end"]) for s in spans
                 if offset + s["end"] // 16 > core_start and offset + s["start"] // 16 < core_end]
        spans = list(context_spans(spans, len(audio)))
        pages = []
        for i in range(0, len(spans), batch):
            subset = spans[i:i+batch]
            results = self.transcribe([audio[a:b] for (a, b), _ in subset], language)
            for (span, (a, b)), result in zip(subset, results, strict=True):
                pages.append(self.recognize(audio, span, result, language, offset,
                                            max(core_start, offset + a // 16),
                                            min(core_end, offset + b // 16)))
        return {"rows": merge_windows(pages), "speech_detected": bool(spans)}
