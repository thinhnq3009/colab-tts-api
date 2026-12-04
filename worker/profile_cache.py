import hashlib
import io
import json
import zipfile
from collections import OrderedDict
from collections.abc import Mapping

import numpy as np

from .config import WorkerSettings


PROFILE_SCHEMA = 1
PREPROCESS_REVISION = "ffmpeg-mono-48k-pcm16-v1"
PROFILE_MAX_BYTES = 32 * 1_024
MANIFEST_MAX_BYTES = 4 * 1_024
VoiceProfile = dict[str, np.ndarray]
ProfileKey = tuple[str, str, int, str]
_ARRAY_NAMES = {"speaker_emb", "codes"}


def _valid_layout(name: str, shape: tuple, dtype: np.dtype) -> bool:
    # The pinned model uses a 192-d speaker embedding and 16 MOSS codebooks.
    # The SDK caps the reference at 8 s (100 frames at 48 kHz / 3840).
    if name == "speaker_emb":
        return shape == (192,) and dtype == np.dtype("<f4")
    return len(shape) == 2 and 1 <= shape[0] <= 100 and shape[1] == 16 and dtype == np.dtype("<i8")


def validate_profile(profile: VoiceProfile) -> VoiceProfile:
    if not isinstance(profile, dict) or profile.keys() != _ARRAY_NAMES:
        raise ValueError("Invalid voice profile fields")
    for name, array in profile.items():
        if not isinstance(array, np.ndarray) or not _valid_layout(name, array.shape, array.dtype):
            raise ValueError("Invalid voice profile array layout")
    embedding = profile["speaker_emb"]
    codes = profile["codes"]
    if not np.isfinite(embedding).all() or not np.any(embedding) or np.any(codes < 0) or np.any(codes > 1023):
        raise ValueError("Invalid voice profile array values")
    return profile


def serialize_profile(profile: VoiceProfile) -> bytes:
    output = io.BytesIO()
    np.savez(output, allow_pickle=False, **validate_profile(profile))
    return output.getvalue()


def deserialize_profile(blob: bytes) -> VoiceProfile:
    if len(blob) > PROFILE_MAX_BYTES:
        raise ValueError("Voice profile is too large")
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            expected = {f"{name}.npy" for name in _ARRAY_NAMES}
            members = archive.infolist()
            if len(members) != len(expected) or {item.filename for item in members} != expected:
                raise ValueError("Invalid voice profile archive members")
            if any(item.file_size > PROFILE_MAX_BYTES for item in members):
                raise ValueError("Voice profile archive member is too large")
            for name in _ARRAY_NAMES:
                with archive.open(f"{name}.npy") as array:
                    if np.lib.format.read_magic(array) != (1, 0):
                        raise ValueError("Unsupported NumPy profile version")
                    shape, _, dtype = np.lib.format.read_array_header_1_0(array, max_header_size=512)
                    if not _valid_layout(name, shape, dtype):
                        raise ValueError("Invalid voice profile array layout")
                    if archive.getinfo(f"{name}.npy").file_size != array.tell() + np.prod(shape) * dtype.itemsize:
                        raise ValueError("Voice profile array length does not match its layout")
            with np.load(io.BytesIO(blob), allow_pickle=False, max_header_size=512) as arrays:
                return validate_profile({name: arrays[name] for name in _ARRAY_NAMES})
    except (EOFError, OSError, RuntimeError, zipfile.BadZipFile) as error:
        raise ValueError("Invalid voice profile archive") from error


def profile_manifest(settings: WorkerSettings, record: Mapping[str, str], profile_sha256: str) -> bytes:
    value = {
        "schema": PROFILE_SCHEMA,
        "preprocess_revision": PREPROCESS_REVISION,
        "provider": "vieneu",
        "model": settings.model,
        "model_revision": settings.model_revision,
        "runtime_revision": settings.runtime_revision,
        "codec_revision": settings.codec_revision,
        "voice_profile_version": settings.voice_profile_version,
        "compatibility": record["compatibility"],
        "voice_id": record["id"],
        "revision": int(record["revision"]),
        "reference_sha256": record["sha256"],
        "denoise": record["denoise"] == "1",
        "profile_sha256": profile_sha256,
    }
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def verify_profile(blob: bytes, manifest: bytes, expected_sha256: str, expected_manifest: bytes) -> VoiceProfile:
    if hashlib.sha256(blob).hexdigest() != expected_sha256 or manifest != expected_manifest:
        raise ValueError("Voice profile integrity or manifest mismatch")
    return deserialize_profile(blob)


class ProfileCache:
    def __init__(self, max_entries: int, max_bytes: int) -> None:
        self._entries: OrderedDict[ProfileKey, tuple[VoiceProfile, int]] = OrderedDict()
        self._bytes = 0
        self._max_entries = max_entries
        self._max_bytes = max_bytes

    def get(self, key: ProfileKey) -> VoiceProfile | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        return entry[0]

    def forget_voice(self, tenant: str, voice_id: str, *, keep: ProfileKey | None = None) -> None:
        for key in list(self._entries):
            if key[:2] == (tenant, voice_id) and key != keep:
                _, size = self._entries.pop(key)
                self._bytes -= size

    def put(self, key: ProfileKey, profile: VoiceProfile) -> None:
        size = sum(array.nbytes for array in profile.values())
        if size > self._max_bytes:
            return
        self.forget_voice(*key[:2])
        while self._entries and (
            len(self._entries) >= self._max_entries or self._bytes + size > self._max_bytes
        ):
            _, (_, removed_bytes) = self._entries.popitem(last=False)
            self._bytes -= removed_bytes
        self._entries[key] = (profile, size)
        self._bytes += size
