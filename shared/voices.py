"""Built-in presets from the pinned VieNeu v3 Turbo runtime (a379529)."""

import hashlib
import json
import re
from dataclasses import dataclass

PRESETS = {
    "adam-bua": "Adam bựa",
    "truc-ly": "Trúc Ly",
    "thien-minh": "Thiện Minh",
    "mai-anh": "Mai Anh",
    "hai-dang": "Hải Đăng",
    "thuy-dung": "Thùy Dung",
    "thien-tam-duc": "Thiền Tâm Đức",
    "ngoc-huyen": "Ngọc Huyền",
    "quang-son": "Quang Sơn",
    "ngoc-tran": "Ngọc Trân",
    "minh-duc": "Minh Đức",
    "pham-tuyen": "Phạm Tuyên",
    "thai-son": "Thái Sơn",
    "xuan-vinh": "Xuân Vĩnh",
    "thanh-binh": "Thanh Bình",
    "ngoc-linh": "Ngọc Linh",
    "doan-trang": "Đoan Trang",
    "thuc-doan": "Thục Đoan",
    "minh-triet": "Minh Triết",
    "my-duyen": "Mỹ Duyên",
    "quynh-anh": "Quỳnh Anh",
    "duc-tri": "Đức Trí",
    "kim-thanh": "Kim Thanh",
    "adam": "Adam",
    "quoc-tuan": "Quốc Tuấn",
}

LEGACY_PRESETS = {"f": "truc-ly", "m": "xuan-vinh"}

CLONE_PREFIX = "clone-"
CLONE_SCHEMA = "vieneu-v3turbo-npz-v1"
CLONE_ID = re.compile(r"clone-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
TENANT_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
SHA256 = re.compile(r"[0-9a-f]{64}")


def compatibility(model: str, model_revision: str, runtime_revision: str,
                  codec_revision: str, voice_profile_version: str) -> str:
    parts = [CLONE_SCHEMA, model, model_revision, runtime_revision, codec_revision, voice_profile_version]
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode("ascii")).hexdigest()


def clone_playback_namespace(namespace: str, profile_compatibility: str) -> str:
    return f"{namespace}:voice-playback:{profile_compatibility}"


def attempt_prefix(reference_key: str, revision: int, token: str) -> str:
    return f"{reference_key.rsplit('/upload/', 1)[0]}/revisions/{revision}/attempts/{token}"


@dataclass(frozen=True, slots=True)
class VoiceRef:
    tenant: str
    voice_id: str
    revision: int
    profile_key: str
    profile_sha256: str
    manifest_key: str
    compatibility: str

    @classmethod
    def from_record(cls, tenant: str, record: dict[str, str]) -> "VoiceRef":
        if record["status"] != "ready":
            raise ValueError("Voice is unavailable")
        return cls(tenant, record["id"], int(record["revision"]), record["profile_key"],
                   record["profile_sha256"], record["manifest_key"], record["compatibility"])

    def playback_fields(self) -> dict:
        return {
            "voice_tenant": self.tenant,
            "voice_revision": self.revision,
            "voice_profile_sha256": self.profile_sha256,
            "voice_compatibility": self.compatibility,
        }
