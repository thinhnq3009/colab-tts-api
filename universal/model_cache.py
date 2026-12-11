"""Materialize revision-pinned weights on the Colab SSD before startup."""
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from .storage import digest

COMMIT = re.compile(r"[0-9a-f]{40}")


def verify(directory, manifest):
    for name, sha in manifest.items():
        path = directory / name
        if Path(name).is_absolute() or not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError("invalid_model_cache_path")
        if not path.is_file() or digest(path) != sha:
            raise ValueError("model_cache_checksum")


def install_snapshot(source, target, manifest):
    if target.is_dir():
        verify(target, manifest)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / "snapshot"
        staged.mkdir()
        for name in manifest:
            path = staged / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, path)
        verify(staged, manifest)
        staged.replace(target)
    return target


class ModelCache:
    def __init__(self):
        self.drive = Path(os.environ["UAI_DRIVE_CACHE"])
        self.local = Path(os.environ["UAI_LOCAL_CACHE"])

    def hf(self, repo, revision, patterns=None):
        from huggingface_hub import HfApi, snapshot_download
        from huggingface_hub.file_download import repo_folder_name
        from huggingface_hub.utils import filter_repo_objects

        if not COMMIT.fullmatch(revision):
            raise ValueError("model_revision_must_be_commit")
        folder = repo_folder_name(repo_id=repo, repo_type="model")
        token = hashlib.sha256(json.dumps(patterns, sort_keys=True).encode()).hexdigest()[:12]
        persistent = self.drive / "hf"
        manifest_file = persistent / folder / f"{revision}-{token}.json"
        target = self.local / "hf" / folder / "snapshots" / revision
        if manifest_file.is_file():
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            if not manifest:
                raise ValueError("model_cache_incomplete")
            if target.is_dir():
                verify(target, manifest)
                return target
            source = persistent / folder / "snapshots" / revision
            for name in manifest:
                relative = Path(name)
                if relative.anchor or ".." in relative.parts:
                    raise ValueError("invalid_model_cache_path")
            missing = [name for name in manifest if not (source / name).is_file()]
            if missing:
                # Drive can retain snapshot symlinks after their blobs are lost.
                # Reuse the original manifest to verify recovered files on the SSD.
                source = Path(snapshot_download(repo, revision=revision, cache_dir=persistent,
                                                allow_patterns=missing))
        else:
            info = HfApi().model_info(repo, revision=revision, files_metadata=True)
            if info.sha != revision:
                raise ValueError("model_revision_mismatch")
            source = Path(snapshot_download(repo, revision=revision, cache_dir=persistent,
                                            allow_patterns=patterns))
            selected = set(filter_repo_objects([item.rfilename for item in info.siblings], allow_patterns=patterns))
            manifest = {}
            for item in info.siblings:
                name = item.rfilename
                if name not in selected:
                    continue
                path = source / name
                sha = digest(path)
                if item.lfs is not None:
                    if sha != item.lfs.sha256:
                        raise ValueError("model_lfs_checksum")
                else:
                    blob = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
                    with path.open("rb") as stream:
                        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                            blob.update(chunk)
                    if blob.hexdigest() != item.blob_id:
                        raise ValueError("model_git_checksum")
                manifest[name] = sha
            if not manifest:
                raise ValueError("model_cache_empty")
            temporary = manifest_file.with_suffix(".tmp")
            temporary.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
            temporary.replace(manifest_file)
        # HF uses symlinks to blobs in Drive caches. Verify the bytes after copying to SSD.
        return install_snapshot(source, target, manifest)

    def ocr(self, revision):
        det, rec = revision.split(".")
        files = ["config.json", "inference.json", "inference.pdiparams", "inference.yml"]
        return (self.hf("PaddlePaddle/PP-OCRv5_server_det", det, files),
                self.hf("PaddlePaddle/PP-OCRv5_server_rec", rec, files))
