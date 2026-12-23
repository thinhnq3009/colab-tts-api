"""Prepare immutable, isolated VieNeu ONNX assets for an offline model child."""

import os
import tempfile
from pathlib import Path

from .config import DEFAULT_MODEL, DEFAULT_MODEL_REVISION, ONNX_CODEC_REVISION


ONNX_MODEL_SUBDIR = "onnx_update"
ONNX_CODEC_REPO = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX"
ONNX_CODEC_FILES = (
    "moss_audio_tokenizer_decode_full.onnx", "moss_audio_tokenizer_decode_shared.data",
    "moss_audio_tokenizer_decode_step.onnx", "codec_browser_onnx_meta.json",
    "moss_audio_tokenizer_encode.onnx", "moss_audio_tokenizer_encode.data",
)


def cache_dir() -> Path:
    path = os.getenv("VIENEU_ONNX_CACHE")
    if not path:
        raise ValueError("VIENEU_ONNX_CACHE is required for the CPU profile")
    return Path(path).expanduser().resolve()


def pinned_model(cache: Path, model: str, revision: str) -> Path:
    from huggingface_hub import snapshot_download

    path = snapshot_download(model, revision=revision, cache_dir=cache, local_files_only=True)
    return Path(path)


def prepare(model_cache=None) -> None:
    from huggingface_hub import snapshot_download

    cache = cache_dir()
    model = os.getenv("VIENEU_MODEL", DEFAULT_MODEL)
    revision = os.getenv("VIENEU_REVISION", DEFAULT_MODEL_REVISION)
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision.lower()):
        raise ValueError("VIENEU_REVISION must be an immutable Git commit")
    revision = revision.lower()

    def snapshot(repo, pin, files):
        if model_cache is not None:
            return model_cache.hf(repo, pin, list(files))
        return Path(snapshot_download(repo, revision=pin, cache_dir=cache, allow_patterns=files))

    model_path = snapshot(model, revision, [
        f"{ONNX_MODEL_SUBDIR}/*", "voices_v3_turbo.json", "speaker_encoder.onnx", "denoiser.onnx",
    ])
    if not (model_path / ONNX_MODEL_SUBDIR / "vieneu_backbone_shared.data").is_file():
        raise RuntimeError("Pinned model does not have the FP32 ONNX export")
    codec_path = snapshot(ONNX_CODEC_REPO, ONNX_CODEC_REVISION, ONNX_CODEC_FILES)
    if not all((codec_path / name).is_file() for name in ONNX_CODEC_FILES):
        raise RuntimeError("Pinned ONNX codec files are missing")

    # The pinned upstream engine only calls the cache's default-ref lookup for its codec.
    # No download resolves this alias. On initialization the offline child verifies
    # every resolved file is in the explicit immutable snapshot before loading Vieneu.
    refs = codec_path.parent.parent / "refs"
    refs.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=refs, delete=False, encoding="ascii") as ref:
        ref.write(ONNX_CODEC_REVISION)
    Path(ref.name).replace(refs / "main")
    print(f"Prepared ONNX FP32 model {revision} and codec {ONNX_CODEC_REVISION}")


def verify_pinned_codec(cache: Path) -> None:
    from huggingface_hub import hf_hub_download

    for name in ONNX_CODEC_FILES:
        explicit = hf_hub_download(ONNX_CODEC_REPO, name, revision=ONNX_CODEC_REVISION,
                                   cache_dir=cache, local_files_only=True)
        implicit = hf_hub_download(ONNX_CODEC_REPO, name, cache_dir=cache, local_files_only=True)
        if implicit != explicit:
            raise RuntimeError("CPU codec cache does not point to the configured immutable snapshot")


if __name__ == "__main__":
    prepare()
