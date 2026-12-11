import hashlib
import json
import sys
from types import ModuleType

import pytest

from universal.model_cache import ModelCache


@pytest.mark.parametrize("restored_weights", [b"pinned weights", b"wrong weights"])
def test_missing_drive_weights_are_restored_and_verified(tmp_path, monkeypatch, restored_weights):
    repo = "Qwen/Qwen3-ASR-0.6B"
    folder = "models--Qwen--Qwen3-ASR-0.6B"
    revision = "a" * 40
    patterns = ["*.json", "*.safetensors"]
    token = hashlib.sha256(json.dumps(patterns, sort_keys=True).encode()).hexdigest()[:12]
    drive, local = tmp_path / "drive", tmp_path / "ssd"
    persistent = drive / "hf"
    source = persistent / folder / "snapshots" / revision
    target = local / "hf" / folder / "snapshots" / revision
    source.mkdir(parents=True)
    files = {"config.json": b"{}", "model.safetensors": b"pinned weights"}
    manifest = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    manifest_file = persistent / folder / f"{revision}-{token}.json"
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    (source / "config.json").write_bytes(files["config.json"])
    downloads = []

    def snapshot_download(repo_id, *, revision, cache_dir, allow_patterns):
        downloads.append((repo_id, revision, cache_dir, allow_patterns))
        (source / "model.safetensors").write_bytes(restored_weights)
        return source

    hub = ModuleType("huggingface_hub")
    hub.HfApi = pytest.fail
    hub.snapshot_download = snapshot_download
    file_download = ModuleType("huggingface_hub.file_download")
    file_download.repo_folder_name = lambda **kwargs: folder
    utils = ModuleType("huggingface_hub.utils")
    utils.filter_repo_objects = pytest.fail
    monkeypatch.setitem(sys.modules, hub.__name__, hub)
    monkeypatch.setitem(sys.modules, file_download.__name__, file_download)
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    monkeypatch.setenv("UAI_DRIVE_CACHE", str(drive))
    monkeypatch.setenv("UAI_LOCAL_CACHE", str(local))

    cache = ModelCache()
    if restored_weights == files["model.safetensors"]:
        assert cache.hf(repo, revision, patterns) == target
        assert (target / "model.safetensors").read_bytes() == restored_weights
        (source / "model.safetensors").unlink()
        assert cache.hf(repo, revision, patterns) == target
    else:
        with pytest.raises(ValueError, match="model_cache_checksum"):
            cache.hf(repo, revision, patterns)
        assert not target.exists()

    assert downloads == [(repo, revision, persistent, ["model.safetensors"])]
    assert json.loads(manifest_file.read_text(encoding="utf-8")) == manifest
