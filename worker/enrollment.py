import json
import subprocess
import time
import wave
from pathlib import Path

import numpy as np


REFERENCE_RATE = 48_000
MIN_REFERENCE_SECONDS = 0.5
_FORMATS = {"audio/wav": "wav", "audio/mpeg": "mp3"}


class EnrollmentError(ValueError):
    def __init__(self, code: str, *, retry: bool = False) -> None:
        super().__init__(code)
        self.code = code
        self.retry = retry


def _decode_command(args: list[str], deadline: float) -> bytes:
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        return subprocess.run(
            args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            check=True, timeout=remaining,
        ).stdout
    except (subprocess.TimeoutExpired, TimeoutError):
        raise EnrollmentError("reference_decode_timeout") from None
    except subprocess.CalledProcessError:
        raise EnrollmentError("reference_invalid_audio") from None
    except OSError:
        raise EnrollmentError("reference_decoder_unavailable", retry=True) from None


def normalize_reference(
    source: Path, target: Path, content_type: str, *, max_seconds: int, timeout_ms: int,
) -> None:
    format_name = _FORMATS.get(content_type)
    if format_name is None:
        raise EnrollmentError("reference_invalid_type")
    deadline = time.monotonic() + timeout_ms / 1_000
    # A forced demuxer and protocol whitelist exclude URL inputs and playlist/concat handlers.
    media = ["-protocol_whitelist", "file,pipe", "-f", format_name, "-i", str(source)]
    raw_metadata = _decode_command([
        "ffprobe", "-v", "error", "-max_alloc", "67108864", *media, "-select_streams", "a",
        "-show_entries", "stream=codec_name,sample_rate,channels", "-of", "json",
    ], deadline)
    try:
        [stream] = json.loads(raw_metadata)["streams"]
        codec = stream["codec_name"]
        rate = int(stream["sample_rate"])
        channels = int(stream["channels"])
    except (ValueError, KeyError, TypeError):
        raise EnrollmentError("reference_invalid_audio") from None
    if (format_name == "mp3" and codec != "mp3") or (format_name == "wav" and not codec.startswith("pcm_")):
        raise EnrollmentError("reference_invalid_type")
    if not 8_000 <= rate <= 96_000 or channels not in {1, 2}:
        raise EnrollmentError("reference_unsupported_audio")

    # Decode slightly beyond the cap to distinguish an overlong recording from a valid max-length one.
    # The output cap bounds memory even when source container metadata is missing or incorrect.
    cap = max_seconds * REFERENCE_RATE
    raw_audio = _decode_command([
        "ffmpeg", "-v", "error", "-xerror", "-nostdin", "-max_alloc", "67108864", *media,
        "-map", "0:a:0", "-vn", "-sn", "-dn", "-threads", "1", "-ar", str(REFERENCE_RATE),
        "-af", "asetpts=N/SR/TB",
        "-t", str(max_seconds + 0.02), "-f", "f32le", "pipe:1",
    ], deadline)
    if len(raw_audio) % (4 * channels):
        raise EnrollmentError("reference_invalid_audio")
    frames = len(raw_audio) // (4 * channels)
    if frames > cap:
        raise EnrollmentError("reference_too_long")
    if frames < REFERENCE_RATE * MIN_REFERENCE_SECONDS:
        raise EnrollmentError("reference_too_short")
    samples = np.frombuffer(raw_audio, dtype="<f4").reshape(-1, channels)
    if not np.isfinite(samples).all():
        raise EnrollmentError("reference_invalid_audio")
    if np.count_nonzero(np.abs(samples) >= 0.999) / samples.size >= 0.01:
        raise EnrollmentError("reference_clipping")
    mono = np.mean(samples, axis=1)
    centered = mono - np.mean(mono)
    if np.sqrt(np.mean(centered * centered)) < 0.002:
        raise EnrollmentError("reference_silent")
    with wave.open(str(target), "wb") as wav:
        wav.setparams((1, 2, REFERENCE_RATE, 0, "NONE", ""))
        wav.writeframes(np.rint(np.clip(mono, -1, 1) * 32_767).astype("<i2").tobytes())
