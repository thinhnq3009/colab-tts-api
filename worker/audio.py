import json
import subprocess
from pathlib import Path

import numpy as np


SAMPLE_RATE = 24_000


class AudioError(ValueError):
    """The waveform or encoded media failed validation."""


class AudioProcessError(AudioError):
    """Encoder or filesystem failure. The same input may succeed on retry."""


def _tempo_filters(factor: float) -> list[str]:
    filters = []
    while factor < 0.5:
        filters.append("atempo=0.5")
        factor /= 0.5
    while factor > 2.0:
        filters.append("atempo=2")
        factor /= 2
    return [*filters, f"atempo={factor:.8f}"]


def encode_mp3(
    samples: np.ndarray,
    source_rate: int,
    path: Path,
    *,
    speed: float,
    gain: float,
    pitch: float,
    timeout_ms: int,
    max_seconds: int,
    max_bytes: int,
) -> None:
    wav = np.asarray(samples, dtype="<f4")
    if wav.ndim != 1 or not source_rate > 0 or not 0 < wav.size <= max_seconds * source_rate:
        raise AudioError("Invalid waveform shape or duration")
    if not np.isfinite(wav).all() or not np.any(wav):
        raise AudioError("Silent or non-finite waveform")
    if not (0.5 <= speed <= 1.5 and 0 <= gain <= 1.4 and 0.5 <= pitch <= 2):
        raise AudioError("Invalid speed, gain or pitch")

    pitched_rate = round(source_rate * pitch)
    tempo = speed / (pitched_rate / source_rate)
    filters = ",".join([
        f"asetrate={pitched_rate}", f"aresample={SAMPLE_RATE}", *_tempo_filters(tempo),
        f"volume={gain:.4f}", "alimiter=limit=0.95:level=false:latency=true",
    ])
    timeout = timeout_ms / 1_000
    try:
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                "-filter_threads", "1", "-f", "f32le", "-ar", str(source_rate), "-ac", "1",
                "-i", "pipe:0", "-af", filters, "-c:a", "libmp3lame", "-b:a", "96k",
                "-ar", str(SAMPLE_RATE), "-ac", "1", "-threads", "1", "-map_metadata", "-1",
                "-fs", str(max_bytes + 1), str(path),
            ],
            input=wav.tobytes(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            check=True, timeout=timeout,
        )
        if not 0 < path.stat().st_size <= max_bytes:
            raise AudioError("Encoded MP3 size out of range")
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                "stream=codec_name,sample_rate,channels:format=duration", "-of", "json", str(path),
            ],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=timeout,
        )
        metadata = json.loads(probe.stdout)
        stream, = metadata["streams"]
        duration = float(metadata["format"]["duration"])
        if (
            stream["codec_name"] != "mp3" or int(stream["sample_rate"]) != SAMPLE_RATE
            or stream["channels"] != 1 or not 0 < duration <= max_seconds
        ):
            raise AudioError("Encoded MP3 format or duration out of range")
    except (OSError, subprocess.SubprocessError) as error:
        raise AudioProcessError("MP3 processing failed") from error
    except (KeyError, ValueError) as error:
        if isinstance(error, AudioError):
            raise
        raise AudioError("MP3 encoding or validation failed") from None
