"""Batch-only merged VieNeu checkpoints. Only the bootstrap process needs S3."""
import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

from shared.voices import PRESETS, LEGACY_PRESETS


def read_catalog(path):
    voices = json.loads(path.read_text(encoding="utf-8"))
    for slug, info in voices.items():
        if (not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", slug) or slug.startswith("clone-")
                or slug in PRESETS or slug in LEGACY_PRESETS or slug in {"en", "enm"}
                or not re.fullmatch("[0-9a-f]{64}", info["sha256"])
                or not info["key"].endswith(".zip") or not info["preset"] or not info["name"]
                or not 0.5 <= info["pitch"] <= 2 or not 0 < info["temperature"] <= 2):
            raise ValueError(f"Invalid fine-tuned voice: {slug}")
    return voices


VOICES = read_catalog(Path(__file__).with_name("voices.json"))
SLUG = "huyen-review"  # Also supported by the previous batch protocol.


def model_path(slug):
    if os.getenv("UAI_DEVICE") != "cuda":
        return None
    if root := os.getenv("UAI_VOICE_DIR"):
        path = Path(root) / slug
        return str(path) if path.is_dir() else None
    return os.getenv("UAI_REVIEW_MODEL") if slug == SLUG else None


def available(workers, slug=SLUG):
    pool = [w for w in workers.values() if "tts" in w.get("configured", ())]
    # Older workers must not pick up requests for unfamiliar checkpoints.
    if not all("voice_models" in w or (slug == SLUG and "review_model" in w) for w in pool):
        return False
    return any(w.get("voice_models", {SLUG: w.get("review_model")}).get(slug) == VOICES[slug]["sha256"]
               for w in pool)


def prepare(drive, destination, slug=SLUG):
    info = VOICES[slug]
    import boto3
    drive.mkdir(parents=True, exist_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    archive = drive / Path(info["key"]).name
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        local = Path(tmp) / "review.zip"
        if archive.is_file():
            shutil.copyfile(archive, local)
        else:
            client = boto3.client("s3", region_name=os.getenv("S3_REGION"),
                                  endpoint_url=os.getenv("S3_ENDPOINT_URL") or None)
            client.download_file(os.environ["S3_BUCKET"], info["key"], str(local))
        with local.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != info["sha256"]:
                raise ValueError("Wrong model archive checksum")
        if not archive.exists():
            with tempfile.NamedTemporaryFile(dir=drive, delete=False) as f:
                staged = Path(f.name)
            try:
                shutil.copyfile(local, staged)
                staged.replace(archive)
            finally:
                staged.unlink(missing_ok=True)
        model = Path(tmp) / "model"
        with zipfile.ZipFile(local) as z:
            z.extractall(model)
        voice = json.loads((model / "voices_v3_turbo.json").read_text())["presets"][info["preset"]]
        if len(voice["speaker_emb"]) != 192 or not (model / "update/model.safetensors").is_file():
            raise ValueError("Invalid review model")
        # Transformers 5 exported a generic fast tokenizer. The pinned 4.57
        # SDK uses different class and special-token field names.
        config = model / "update/tokenizer_config.json"
        tokenizer = json.loads(config.read_text())
        if tokenizer.get("tokenizer_class") == "TokenizersBackend":
            tokenizer["tokenizer_class"] = "PreTrainedTokenizerFast"
            tokenizer["additional_special_tokens"] = tokenizer.pop("extra_special_tokens", tokenizer.get("additional_special_tokens", []))
            config.write_text(json.dumps(tokenizer))
        model.rename(destination)


if __name__ == "__main__":
    for slug in VOICES:
        if slug == SLUG and os.getenv("UAI_SKIP_REVIEW") == "1":
            continue
        try:
            prepare(Path(os.environ["UAI_DRIVE_CACHE"]) / slug, Path(os.environ["UAI_VOICE_DIR"]) / slug, slug)
            print(f"Checkpoint verified: {slug}")
        except Exception as exc:
            print(f"Checkpoint unavailable: {slug} ({type(exc).__name__}). Check S3, cache and SHA-256.")
