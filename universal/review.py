"""Pinned, batch-only VieNeu checkpoint 51. Only the bootstrap process needs S3."""
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

SLUG = "huyen-review"
PRESET = "Giọng Review"
SHA256 = "4135a182accc5fcf3c5fa1f6a8c438090f9b90702a6780f81ad6278f40213403"
KEY = "tts/lora/review/20261224-0923/review-merged.zip"


def enabled():
    return os.getenv("UAI_DEVICE") == "cuda" and bool(os.getenv("UAI_REVIEW_MODEL"))


def available(workers):
    # Older workers don't filter the shared TTS queue.
    pool = [w for w in workers.values() if "tts" in w.get("configured", ())]
    return (all("review_model" in w for w in pool)
            and any(w.get("review_model") == SHA256 for w in pool))


def prepare(drive, destination):
    import boto3
    drive.mkdir(parents=True, exist_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    archive = drive / "review-merged.zip"
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        local = Path(tmp) / "review.zip"
        if archive.is_file():
            shutil.copyfile(archive, local)
        else:
            client = boto3.client("s3", region_name=os.getenv("S3_REGION"),
                                  endpoint_url=os.getenv("S3_ENDPOINT_URL") or None)
            client.download_file(os.environ["S3_BUCKET"], KEY, str(local))
        with local.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
                raise ValueError("Wrong review-merged.zip checksum")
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
        voice = json.loads((model / "voices_v3_turbo.json").read_text())["presets"][PRESET]
        if len(voice["speaker_emb"]) != 192 or not (model / "update/model.safetensors").is_file():
            raise ValueError("Invalid review model")
        # Transformers 5 exported a generic fast tokenizer. The pinned 4.57
        # SDK uses different class and special-token field names.
        config = model / "update/tokenizer_config.json"
        tokenizer = json.loads(config.read_text())
        if tokenizer.get("tokenizer_class") == "TokenizersBackend":
            tokenizer["tokenizer_class"] = "PreTrainedTokenizerFast"
            tokenizer["additional_special_tokens"] = tokenizer.pop("extra_special_tokens")
            config.write_text(json.dumps(tokenizer))
        model.rename(destination)


if __name__ == "__main__":
    prepare(Path(os.environ["UAI_DRIVE_CACHE"]) / "huyen-review", Path(os.environ["UAI_REVIEW_MODEL"]))
