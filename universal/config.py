import hashlib
import json
import os
from pathlib import Path

from .queue import GPU, encode

PIPELINE = "video-v1"
ALIGNER_REPO = "Qwen/Qwen3-ForcedAligner-0.6B"
ALIGNER_REVISION = "c7cbfc2048c462b0d63a45797104fc9db3ad62b7"
MAX_BYTES = 512 * 1024 * 1024
MAX_SECONDS = 1800
OCR_CHUNK_SECONDS = 20
STT_CHUNK_SECONDS = 10


def chunk_seconds(spec, kind):
    # Jobs persisted before configurable chunks must resume at their original offsets.
    return spec.get(f"{kind}_chunk_seconds", 2 if kind == "ocr" else 8)

DEFAULT_ASR_REPO = "Qwen/Qwen3-ASR-0.6B"
DEFAULT_ASR_REVISION = "5eb144179a02acc5e5ba31e748d22b0cf3e303b0"
DEFAULT_OCR_REVISION = "ca867c897ecbca8873081573a802ad70d499cb94.b26c3587fda8da3c8ec0ce357214b4d661ff1558"


def cpu_runtime():
    return os.getenv("UAI_DEVICE") == "cpu"


def qwen_options(torch):
    cpu = cpu_runtime()
    return dict(dtype=torch.float32 if cpu else torch.float16,
                device_map="cpu" if cpu else "cuda:0", attn_implementation="sdpa")


def flag(name):
    return os.getenv(name, "0") == "1"


def dispatcher_credentials():
    credentials = {field: os.getenv("UAI_" + field.upper()) for field in
                   ("aws_access_key_id", "aws_secret_access_key", "aws_session_token")}
    if not any(credentials.values()):
        return None
    if not credentials["aws_access_key_id"] or not credentials["aws_secret_access_key"]:
        raise ValueError("Incomplete Universal API S3 credentials")
    if credentials["aws_access_key_id"].startswith("ASIA") and not credentials["aws_session_token"]:
        raise ValueError("Universal API temporary credentials require a session token")
    return credentials


def revisions(tts_compatibility):
    return {
        "ocr": os.getenv("UAI_OCR_REVISION", DEFAULT_OCR_REVISION),
        "stt": os.getenv("UAI_ASR_REVISION", DEFAULT_ASR_REVISION),
        "tts": tts_compatibility,
        "translate": os.getenv("UAI_TRANSLATION_MODEL", ""),
        "pipeline": PIPELINE,
    }


def engine_limits():
    return {kind: int(os.getenv(f"UAI_{kind.upper()}_BATCH", "2")) for kind in GPU}


def model_peaks():
    defaults = {"ocr": "4500", "stt": "6500", "tts": "4000"}
    return {kind: int(os.getenv(f"UAI_{kind.upper()}_MIB", default)) for kind, default in defaults.items()}


def qualification_id(revisions, peaks, pair):
    config = {"revisions": revisions, "peaks": peaks, "pair": pair, "batches": engine_limits(),
              "margin": float(os.getenv("UAI_VRAM_MARGIN", "0.15"))}
    return hashlib.sha256(encode(config).encode()).hexdigest()


def gate_pair(mode, revisions, peaks):
    # Benchmark generation is deliberately separate from serving qualification.
    pair = tuple(sorted(os.getenv("UAI_CONCURRENT_PAIR", "ocr,stt").split(",")))
    if len(set(pair)) != 2 or any(kind not in GPU for kind in pair):
        raise ValueError("UAI_CONCURRENT_PAIR must specify two distinct engines")
    if mode not in {"concurrent", "adaptive"}:
        return ()
    evidence = os.getenv("UAI_CONCURRENCY_EVIDENCE")
    if not evidence:
        if mode == "concurrent":
            raise ValueError("A T4 qualification report is required for concurrent serving")
        return ()
    report = json.loads(Path(evidence).read_text(encoding="utf-8"))
    identity = qualification_id(revisions, peaks, pair)
    if (report["configuration"] != identity or report["gpu"] != "Tesla T4"
            or report["oom"] != 0 or report["quality_pass"] is not True
            or report["median_gain"] < 0.10 or report["runs_per_mode"] < 3
            or not report.get("fixture_sha256")):
        raise ValueError("The T4 qualification report does not qualify this configuration")
    return pair
