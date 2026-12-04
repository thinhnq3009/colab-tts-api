"""Exercise pinned CUDA enrollment and restarted inference with an authorized WAV/MP3."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.voices import compatibility
from worker.audio import encode_mp3
from worker.config import WorkerSettings
from worker.enrollment import normalize_reference
from worker.model import VieNeuEngine
from worker.profile_cache import profile_manifest, serialize_profile, verify_profile


SCRIPT_TEXT = "Xin chào các bạn! Hôm nay chúng ta cùng bắt đầu một cuộc đua thật vui nhé."
VOICE_ID = "clone-00000000-0000-4000-8000-000000000001"
CASES = {False: "original", True: "denoised"}


def sample_gpu(stop: threading.Event, readings: list[dict]) -> None:
    while not stop.is_set():
        try:
            result = subprocess.check_output([
                "nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ], text=True, timeout=4)
            name, memory, total, utilization = [part.strip() for part in result.splitlines()[0].split(",")]
            readings.append({
                "name": name, "memory_used_mib": int(memory), "memory_total_mib": int(total),
                "utilization_percent": int(utilization),
            })
        except (OSError, subprocess.SubprocessError, IndexError, ValueError):
            pass
        stop.wait(1)


def run(reference: Path, output: Path) -> None:
    media_type = {".wav": "audio/wav", ".mp3": "audio/mpeg"}.get(reference.suffix.lower())
    if media_type is None:
        raise ValueError("Use an authorized WAV or MP3 reference")
    output.mkdir(parents=True, exist_ok=True)
    for filename in ("original.mp3", "denoised.mp3", "metrics.json"):
        if (output / filename).exists():
            raise FileExistsError(output / filename)
    settings = WorkerSettings(redis_url="redis://unused", bucket="unused", enable_enrollment=True)
    with reference.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
    compat = compatibility(
        settings.model, settings.model_revision, settings.runtime_revision,
        settings.codec_revision, settings.voice_profile_version,
    )
    metrics: dict = {
        "model": settings.model, "model_revision": settings.model_revision,
        "runtime_revision": settings.runtime_revision, "codec_revision": settings.codec_revision,
        "variants": {},
    }
    gpu: list[dict] = []
    stop = threading.Event()
    sampler = threading.Thread(target=sample_gpu, args=(stop, gpu), daemon=True)
    sampler.start()
    try:
        with tempfile.TemporaryDirectory(prefix="tts-cuda-smoke-") as folder:
            temp = Path(folder)
            normalized = temp / "reference.wav"
            normalize_reference(
                reference, normalized, media_type,
                max_seconds=settings.voice_reference_max_seconds, timeout_ms=settings.voice_reference_timeout_ms,
            )
            records: dict[str, dict[str, str]] = {}
            hashes: dict[str, str] = {}
            then = time.perf_counter()
            engine = VieNeuEngine(settings)
            metrics["enrollment_startup_ms"] = (time.perf_counter() - then) * 1_000
            try:
                for denoise, label in CASES.items():
                    record = {
                        "id": VOICE_ID, "revision": "1", "sha256": checksum,
                        "denoise": "1" if denoise else "0", "compatibility": compat,
                    }
                    then = time.perf_counter()
                    profile = engine.enroll_reference(normalized, denoise)
                    metrics["variants"][label] = {
                        "denoise": denoise, "enrollment_ms": (time.perf_counter() - then) * 1_000,
                        "codes_shape": list(profile["codes"].shape),
                        "speaker_emb_shape": list(profile["speaker_emb"].shape),
                    }
                    blob = serialize_profile(profile)
                    digest = hashlib.sha256(blob).hexdigest()
                    (temp / f"{label}.npz").write_bytes(blob)
                    (temp / f"{label}.json").write_bytes(profile_manifest(settings, record, digest))
                    records[label], hashes[label] = record, digest
                    del profile, blob
            finally:
                engine.close()
            normalized.unlink()
            then = time.perf_counter()
            engine = VieNeuEngine(settings)
            metrics["inference_restart_ms"] = (time.perf_counter() - then) * 1_000
            try:
                engine.synthesize(settings.warmup_text, settings.voices["f"])
                for label in CASES.values():
                    then = time.perf_counter()
                    profile = verify_profile(
                        (temp / f"{label}.npz").read_bytes(), (temp / f"{label}.json").read_bytes(),
                        hashes[label], profile_manifest(settings, records[label], hashes[label]),
                    )
                    loaded = time.perf_counter()
                    samples = engine.synthesize(SCRIPT_TEXT, profile)
                    generated = time.perf_counter()
                    encode_mp3(
                        samples, engine.sample_rate, output / f"{label}.mp3",
                        speed=1.0, gain=1.0, pitch=1.06, timeout_ms=settings.ffmpeg_timeout_ms,
                        max_seconds=settings.max_audio_seconds, max_bytes=settings.max_audio_bytes,
                    )
                    metrics["variants"][label].update(
                        profile_load_ms=(loaded - then) * 1_000, inference_ms=(generated - loaded) * 1_000,
                        audio_seconds=samples.size / engine.sample_rate,
                    )
            finally:
                engine.close()
    finally:
        stop.set()
        sampler.join(timeout=5)
    if gpu:
        metrics["gpu"] = {
            "name": gpu[0]["name"], "memory_total_mib": gpu[0]["memory_total_mib"],
            "peak_memory_used_mib": max(sample["memory_used_mib"] for sample in gpu),
            "peak_utilization_percent": max(sample["utilization_percent"] for sample in gpu),
            "sample_count": len(gpu),
        }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.reference, args.output_dir)
