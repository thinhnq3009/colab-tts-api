import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from urllib.parse import urlsplit

import nbformat
import pytest

from universal import scheduler
from universal.__main__ import configuration
from universal.config import qwen_options
from worker.config import WorkerSettings

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = json.loads((ROOT / "notebooks/Universal_AI_Worker.ipynb").read_text())


def cell(number):
    entry = next(c for c in NOTEBOOK["cells"] if c["id"] == f"uai-{number}")
    return "".join(entry["source"])


def test_notebook_syntax():
    nbformat.validate(NOTEBOOK)
    for c in NOTEBOOK["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), c["id"], "exec")


def test_session_upload_first(monkeypatch):
    first = NOTEBOOK["cells"][0]
    assert first["cell_type"] == "code" and "cellView" not in first["metadata"]
    assert "drive.mount" not in str(NOTEBOOK) and "/content/drive" not in str(NOTEBOOK)
    upload = Mock(return_value={"session.json": b"{}"})
    colab = SimpleNamespace(files=SimpleNamespace(upload=upload))
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    ns = {}
    exec("".join(first["source"]), ns)
    assert ns["uploaded"] == upload.return_value
    with pytest.raises(ValueError, match="Missing session fields"):
        exec("".join(NOTEBOOK["cells"][1]["source"]), ns)
    upload.assert_called_once()
    assert not Path(upload.call_args.kwargs["target_dir"]).exists()


@pytest.mark.parametrize("gpu,device", [(None, "cpu"), ("Tesla T4, 15360 MiB, 570", "cuda"),
                                        ("NVIDIA T4, 15360 MiB, 570", "cuda"), ("NVIDIA A100", None)])
@pytest.mark.parametrize("mode", ["live", "batch"])
def test_notebook_bootstrap(monkeypatch, tmp_path, gpu, device, mode):
    monkeypatch.setattr(shutil, "which", lambda name: gpu if name == "nvidia-smi" else name)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=1 << 35))
    run = Mock(return_value=SimpleNamespace(returncode=0, stdout=gpu))
    monkeypatch.setattr(subprocess, "run", run)
    ns = {}
    if device is None:
        with pytest.raises(RuntimeError, match="T4"):
            exec(cell(2), ns)
        return
    exec(cell(2), ns)
    assert ns["DEVICE"] == device
    account = "worker" if mode == "live" else "video-worker"
    ns.update(source=ROOT, hashlib=hashlib, worker_session=None, urlsplit=urlsplit,
              secret=lambda key: f"rediss://{account}@host" if key == "REDIS_URL" else "value")
    exec(cell(6).replace("/content/uai-env", str(tmp_path)), ns)
    exec(cell(10).replace("/content", str(tmp_path)), ns)
    for i in (12, 14, 18, 20):
        exec(cell(i), ns)
    env = ns["env"]
    assert env["UAI_DEVICE"] == device
    assert env["WORKER_MODE"] == mode
    commands = " ".join(str(call.args[0]) for call in run.call_args_list)
    if mode == "live":
        assert "paddlepaddle" not in commands and "requirements-asr" not in commands
        assert ("worker.onnx_assets" in commands) == (device == "cpu")
        assert ("torch==2.8.0+cu128" in commands) == (device == "cuda")
        return
    assert Path(env["UAI_DRIVE_CACHE"]) == tmp_path / "uai-downloads"
    assert Path(env["UAI_DRIVE_CACHE"]).is_dir()
    assert env["UAI_DRIVE_CACHE"] != env["UAI_LOCAL_CACHE"]
    if device == "cpu":
        assert "nvidia-smi" not in commands and "cu128" not in commands and "paddlepaddle_gpu" not in commands
        assert "paddlepaddle==3.2.2" in commands and "torch==2.8.0+cpu" in commands
        assert "requirements-cpu.txt" in commands
        assert env["UAI_STT_MIB"] == "9216"
        assert env["SCHEDULER_MODE"] == "sequential" and env["UAI_GPU_SLOTS"] == "1"
        assert all(env[f"UAI_{kind}_BATCH"] == "1" for kind in ("OCR", "STT", "TTS"))
    else:
        assert "paddlepaddle_gpu-3.2.2" in commands and "torch==2.8.0+cu128" in commands
        assert "requirements-cpu.txt" not in commands
        assert env["UAI_STT_MIB"] == "6500"
        assert env["SCHEDULER_MODE"] == "parallel" and env["UAI_GPU_SLOTS"] == "3"


def test_cpu_and_t4_share_pins(monkeypatch):
    for name in ("UAI_WORKER_ENABLED", "UAI_ENABLE_TTS", "UAI_ENABLE_STT", "UAI_ENABLE_OCR",
                 "TTS_WORKER_ENABLE_CLONE_PLAYBACK"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("REDIS_URL", "redis://localhost")
    monkeypatch.setenv("S3_BUCKET", "test")
    torch = SimpleNamespace(float32="fp32", float16="fp16")
    monkeypatch.setenv("UAI_DEVICE", "cuda")
    t4, pins, enabled = configuration()
    assert t4.model_device == "cuda" and not t4.universal_cpu
    assert qwen_options(torch) == dict(dtype="fp16", device_map="cuda:0", attn_implementation="sdpa")
    monkeypatch.setenv("UAI_DEVICE", "cpu")
    cpu, cpu_pins, cpu_enabled = configuration()
    assert cpu.model_device == "cpu" and cpu.universal_cpu and cpu.enable_clone_playback
    assert qwen_options(torch) == dict(dtype="fp32", device_map="cpu", attn_implementation="sdpa")
    assert (pins, enabled) == (cpu_pins, cpu_enabled)
    assert (cpu.namespace, cpu.prefix, cpu.voices) == (t4.namespace, t4.prefix, t4.voices)
    monkeypatch.setenv("VIENEU_REVISION", "f" * 40)
    with pytest.raises(ValueError, match="pinned"):
        WorkerSettings.from_env()


@pytest.mark.asyncio
async def test_cpu_scheduler_reclaims_ram_without_gpu(monkeypatch, tmp_path):
    monkeypatch.setenv("UAI_DEVICE", "cpu")
    monkeypatch.setattr(scheduler, "command", Mock(side_effect=AssertionError("GPU probe")))
    model = SimpleNamespace(process=object(), close=AsyncMock())
    models = {"tts": model, "stt": SimpleNamespace(process=None)}
    sched = scheduler.Scheduler("sequential", models, None, {"stt": 6500}, (), tmp_path)
    ram = SimpleNamespace(available=2 << 30, used=1 << 30)
    monkeypatch.setattr(scheduler.psutil, "virtual_memory", lambda: ram)
    assert await sched.assign("stt", {"tts": object()}) is None
    model.close.assert_not_awaited()
    assert await sched.assign("stt", {}) is None
    model.close.assert_awaited_once()
    model.process = None
    ram.available = 10 << 30
    sched.sampled_at = 0
    assert await sched.assign("stt", {}) == "stt"
    assert sched.resources.total == 0 and sched.batch("stt") == 1
