import os
import re
import socket
import uuid
from dataclasses import dataclass, field

from shared.voices import CLONE_ID, LEGACY_PRESETS, PRESETS, TENANT_ID


DEFAULT_MODEL = "pnnbao-ump/VieNeu-TTS-v3-Turbo"
DEFAULT_MODEL_REVISION = "61b85e3d937fbbacb387714180e8182823512523"
DEFAULT_RUNTIME_REVISION = "a37952907cd2e30e4105faee9f2c2abd22e9f5c2"
DEFAULT_CODEC_REVISION = "6aa02b01e445cc585582cf0ba480bc3ea6c8dd68"
ONNX_CODEC_REVISION = "ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae"
ONNX_VOICE_PROFILE = "vi-presets-onnx-fp32-v1"
ENCODER_REVISION = "ffmpeg-mp3-v1"
DEFAULT_VOICES = {**PRESETS, **{alias: PRESETS[slug] for alias, slug in LEGACY_PRESETS.items()}}


@dataclass(frozen=True)
class WorkerSettings:
    redis_url: str
    bucket: str
    region: str = "ap-southeast-1"
    namespace: str = "tts"
    worker_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    s3_endpoint: str | None = None
    prefix: str = "tts/audio"
    model: str = DEFAULT_MODEL
    model_revision: str = DEFAULT_MODEL_REVISION
    runtime_revision: str = DEFAULT_RUNTIME_REVISION
    codec_revision: str = DEFAULT_CODEC_REVISION
    voice_profile_version: str = "vi-presets-v1"
    encoder_revision: str = ENCODER_REVISION
    voices: dict[str, str] = field(default_factory=lambda: DEFAULT_VOICES.copy())
    concurrency: int = 1
    heartbeat_ms: int = 5_000
    heartbeat_ttl_ms: int = 15_000
    lease_ms: int = 20_000
    block_ms: int = 500
    max_attempts: int = 2
    cache_ttl_ms: int = 604_800_000
    redis_timeout_ms: int = 1_500
    reconnect_min_ms: int = 100
    reconnect_max_ms: int = 5_000
    s3_connect_timeout_ms: int = 1_000
    s3_read_timeout_ms: int = 2_000
    ffmpeg_timeout_ms: int = 2_000
    max_audio_seconds: int = 180
    max_audio_bytes: int = 2_500_000
    max_new_frames: int = 300
    max_chunk_chars: int = 256
    max_batch_size: int = 4
    babble_retries: int = 1
    model_startup_ms: int = 600_000
    inference_timeout_ms: int = 30_000
    model_shutdown_ms: int = 2_000
    model_device: str = "cuda"
    universal_cpu: bool = False
    onnx_threads: int = 2
    warmup_text: str = "Xin chào các bạn!"
    enable_enrollment: bool = False
    enable_clone_playback: bool = False
    allow_shared_enrollment: bool = False
    enable_voice_cleanup: bool = False
    voice_storage_prefix: str = "voices"
    voice_upload_max_bytes: int = 10 * 1_024 * 1_024
    voice_reference_max_seconds: int = 30
    voice_reference_timeout_ms: int = 15_000
    clone_timeout_ms: int = 120_000
    clone_lease_ms: int = 30_000
    clone_max_attempts: int = 2
    profile_cache_max_bytes: int = 8 * 1_024 * 1_024
    profile_cache_max_entries: int = 64
    profile_prewarm: tuple[str, ...] = ()

    @property
    def serves_playback(self) -> bool:
        return not self.enable_enrollment or self.allow_shared_enrollment

    def __post_init__(self) -> None:
        if not self.redis_url or not self.bucket:
            raise ValueError("REDIS_URL and S3_BUCKET are required")
        if not all(
            re.fullmatch(r"[a-fA-F0-9]{40}", revision)
            for revision in (self.model_revision, self.runtime_revision, self.codec_revision)
        ):
            raise ValueError("VieNeu model, runtime and codec revisions must be immutable commits")
        if not self.voice_profile_version or not self.encoder_revision or not {"f", "m"} <= self.voices.keys():
            raise ValueError("Voice and encoder profile revisions and the f/m presets are required")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9/_-]*", self.prefix):
            raise ValueError("S3_AUDIO_PREFIX must use letters, numbers, slashes, underscores or hyphens")
        if not re.fullmatch(r"[a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_-]+)*", self.voice_storage_prefix):
            raise ValueError("Invalid TTS_VOICE_STORAGE_PREFIX")
        audio_path = self.prefix.rstrip("/") + "/"
        voice_path = self.voice_storage_prefix + "/"
        voice_role = self.enable_clone_playback or self.enable_enrollment or self.enable_voice_cleanup
        if voice_role and (audio_path.startswith(voice_path) or voice_path.startswith(audio_path)):
            raise ValueError("Voice storage prefix overlaps playback audio")
        if self.universal_cpu:
            # Universal uses the same logical voice contract on both devices.
            # Only the pinned FP32 export may serve this contract.
            if (self.model_device != "cpu" or self.model != DEFAULT_MODEL
                    or self.model_revision != DEFAULT_MODEL_REVISION
                    or self.runtime_revision != DEFAULT_RUNTIME_REVISION
                    or self.codec_revision != DEFAULT_CODEC_REVISION
                    or self.voice_profile_version != "vi-presets-v1"):
                raise ValueError("Universal CPU requires the pinned VieNeu model and voice profile")
        elif self.model_device == "cpu":
            if self.enable_enrollment or self.enable_clone_playback:
                raise ValueError("Voice cloning requires a compatible CUDA worker")
            if not self.namespace.endswith(":cpu") or not self.prefix.endswith("/audio/cpu"):
                raise ValueError("CPU ONNX requires a namespace ending in :cpu and an S3 prefix ending in /audio/cpu")
            if self.voice_profile_version != ONNX_VOICE_PROFILE or self.codec_revision != ONNX_CODEC_REVISION:
                raise ValueError("CPU ONNX requires its pinned codec revision and separate voice profile")
        elif not re.fullmatch(r"cuda(?::[0-9]+)?", self.model_device):
            raise ValueError("VIENEU_DEVICE must be cpu, cuda, or cuda:<index>")
        elif (self.namespace.endswith(":cpu") or self.prefix.endswith("/audio/cpu")
              or self.voice_profile_version == ONNX_VOICE_PROFILE or self.codec_revision == ONNX_CODEC_REVISION):
            raise ValueError("CUDA workers cannot use the CPU ONNX namespace, prefix, or profile")
        limits = (
            self.concurrency, self.heartbeat_ms, self.heartbeat_ttl_ms, self.lease_ms,
            self.block_ms, self.max_attempts, self.cache_ttl_ms, self.redis_timeout_ms,
            self.reconnect_min_ms, self.reconnect_max_ms, self.s3_connect_timeout_ms,
            self.s3_read_timeout_ms, self.ffmpeg_timeout_ms, self.max_audio_seconds,
            self.max_audio_bytes, self.max_new_frames, self.max_chunk_chars, self.max_batch_size,
            self.model_startup_ms, self.inference_timeout_ms, self.model_shutdown_ms, self.onnx_threads,
            self.voice_upload_max_bytes, self.voice_reference_max_seconds, self.voice_reference_timeout_ms,
            self.clone_timeout_ms, self.clone_lease_ms, self.clone_max_attempts,
            self.profile_cache_max_bytes, self.profile_cache_max_entries,
        )
        if min(limits) < 1 or self.babble_retries < 0:
            raise ValueError("Worker timing and resource limits must be positive")
        if self.heartbeat_ttl_ms <= self.heartbeat_ms:
            raise ValueError("HEARTBEAT_TTL_MS must exceed HEARTBEAT_MS")
        if self.block_ms >= self.redis_timeout_ms:
            raise ValueError("TTS_WORKER_BLOCK_MS must be less than REDIS_SOCKET_TIMEOUT_MS")
        if self.reconnect_min_ms > self.reconnect_max_ms:
            raise ValueError("TTS_RECONNECT_MIN_MS must not exceed TTS_RECONNECT_MAX_MS")
        if self.voice_reference_max_seconds > 30:
            raise ValueError("TTS_VOICE_REFERENCE_MAX_SECONDS must not exceed 30")
        if self.enable_clone_playback and not self.serves_playback:
            raise ValueError("Clone playback and enrollment require explicit shared playback")
        if self.profile_prewarm and not self.enable_clone_playback:
            raise ValueError("TTS_VOICE_PROFILE_PREWARM requires clone playback")
        if len(self.profile_prewarm) > self.profile_cache_max_entries:
            raise ValueError("Profile prewarm entries exceed the cache capacity")
        for entry in self.profile_prewarm:
            tenant, _, voice_id = entry.partition("/")
            if not TENANT_ID.fullmatch(tenant) or not CLONE_ID.fullmatch(voice_id):
                raise ValueError("TTS_VOICE_PROFILE_PREWARM entries must be tenant/clone-UUID")

    @classmethod
    def from_env(cls) -> "WorkerSettings":
        def integer(name: str, default: int) -> int:
            try:
                return int(os.getenv(name, str(default)))
            except ValueError:
                raise ValueError(f"{name} must be an integer") from None

        def flag(name: str) -> bool:
            value = os.getenv(name, "false").lower()
            if value not in {"true", "false", "1", "0"}:
                raise ValueError(f"{name} must be true or false")
            return value in {"true", "1"}

        defaults = cls(redis_url="redis://localhost", bucket="placeholder")
        label = os.getenv("WORKER_ID") or socket.gethostname()
        legacy_voices = {
            alias: name
            for alias in ("f", "m", "en", "enm")
            if (name := os.getenv(f"TTS_PRESET_{alias.upper()}", DEFAULT_VOICES.get(alias, "")).strip())
        }
        universal_cpu = os.getenv("UAI_DEVICE") == "cpu" and flag("UAI_WORKER_ENABLED")
        return cls(
            redis_url=os.getenv("REDIS_URL", ""),
            bucket=os.getenv("S3_BUCKET", ""),
            region=os.getenv("S3_REGION", defaults.region),
            namespace=os.getenv("REDIS_NAMESPACE", defaults.namespace),
            worker_id=f"{label}-{uuid.uuid4().hex}",
            s3_endpoint=os.getenv("S3_ENDPOINT_URL") or None,
            prefix=os.getenv("S3_AUDIO_PREFIX", defaults.prefix).rstrip("/"),
            model=os.getenv("VIENEU_MODEL", defaults.model),
            model_revision=os.getenv("VIENEU_REVISION", defaults.model_revision),
            runtime_revision=os.getenv("VIENEU_RUNTIME_REVISION", defaults.runtime_revision),
            codec_revision=os.getenv("VIENEU_CODEC_REVISION", defaults.codec_revision),
            voice_profile_version=os.getenv("VOICE_PROFILE_VERSION", defaults.voice_profile_version),
            encoder_revision=os.getenv("TTS_ENCODER_REVISION", defaults.encoder_revision),
            voices={**PRESETS, **legacy_voices},
            concurrency=integer("TTS_WORKER_CONCURRENCY", defaults.concurrency),
            heartbeat_ms=integer("HEARTBEAT_MS", defaults.heartbeat_ms),
            heartbeat_ttl_ms=integer("HEARTBEAT_TTL_MS", defaults.heartbeat_ttl_ms),
            lease_ms=integer("LEASE_MS", defaults.lease_ms),
            block_ms=integer("TTS_WORKER_BLOCK_MS", defaults.block_ms),
            max_attempts=integer("TTS_WORKER_MAX_ATTEMPTS", defaults.max_attempts),
            cache_ttl_ms=integer("TTS_CACHE_TTL_MS", defaults.cache_ttl_ms),
            redis_timeout_ms=integer("REDIS_SOCKET_TIMEOUT_MS", defaults.redis_timeout_ms),
            reconnect_min_ms=integer("TTS_RECONNECT_MIN_MS", defaults.reconnect_min_ms),
            reconnect_max_ms=integer("TTS_RECONNECT_MAX_MS", defaults.reconnect_max_ms),
            s3_connect_timeout_ms=integer("S3_CONNECT_TIMEOUT_MS", defaults.s3_connect_timeout_ms),
            s3_read_timeout_ms=integer("S3_READ_TIMEOUT_MS", defaults.s3_read_timeout_ms),
            ffmpeg_timeout_ms=integer("TTS_FFMPEG_TIMEOUT_MS", defaults.ffmpeg_timeout_ms),
            max_audio_seconds=integer("TTS_MAX_AUDIO_SECONDS", defaults.max_audio_seconds),
            max_audio_bytes=integer("TTS_MAX_AUDIO_BYTES", defaults.max_audio_bytes),
            max_new_frames=integer("VIENEU_MAX_NEW_FRAMES", defaults.max_new_frames),
            max_chunk_chars=integer("VIENEU_MAX_CHUNK_CHARS", defaults.max_chunk_chars),
            max_batch_size=integer("VIENEU_MAX_BATCH_SIZE", defaults.max_batch_size),
            babble_retries=integer("VIENEU_BABBLE_RETRIES", defaults.babble_retries),
            model_startup_ms=integer("VIENEU_STARTUP_TIMEOUT_MS", defaults.model_startup_ms),
            inference_timeout_ms=integer("VIENEU_INFERENCE_TIMEOUT_MS", defaults.inference_timeout_ms),
            model_shutdown_ms=integer("VIENEU_SHUTDOWN_TIMEOUT_MS", defaults.model_shutdown_ms),
            model_device="cpu" if universal_cpu else os.getenv("VIENEU_DEVICE", defaults.model_device),
            universal_cpu=universal_cpu,
            onnx_threads=integer("VIENEU_ONNX_THREADS", defaults.onnx_threads),
            warmup_text=os.getenv("VIENEU_WARMUP_TEXT", defaults.warmup_text),
            enable_enrollment=flag("TTS_WORKER_ENABLE_ENROLLMENT"),
            enable_clone_playback=flag("TTS_WORKER_ENABLE_CLONE_PLAYBACK"),
            allow_shared_enrollment=flag("TTS_WORKER_ALLOW_SHARED_ENROLLMENT"),
            enable_voice_cleanup=flag("TTS_WORKER_ENABLE_VOICE_CLEANUP"),
            voice_storage_prefix=os.getenv("TTS_VOICE_STORAGE_PREFIX", defaults.voice_storage_prefix).strip("/"),
            voice_upload_max_bytes=integer("TTS_VOICE_UPLOAD_MAX_BYTES", defaults.voice_upload_max_bytes),
            voice_reference_max_seconds=integer(
                "TTS_VOICE_REFERENCE_MAX_SECONDS", defaults.voice_reference_max_seconds,
            ),
            voice_reference_timeout_ms=integer(
                "TTS_VOICE_REFERENCE_TIMEOUT_MS", defaults.voice_reference_timeout_ms,
            ),
            clone_timeout_ms=integer("TTS_VOICE_CLONE_TIMEOUT_MS", defaults.clone_timeout_ms),
            clone_lease_ms=integer("TTS_VOICE_CLONE_LEASE_MS", defaults.clone_lease_ms),
            clone_max_attempts=integer("TTS_VOICE_CLONE_MAX_ATTEMPTS", defaults.clone_max_attempts),
            profile_cache_max_bytes=integer(
                "TTS_VOICE_PROFILE_CACHE_MAX_BYTES", defaults.profile_cache_max_bytes,
            ),
            profile_cache_max_entries=integer(
                "TTS_VOICE_PROFILE_CACHE_MAX_ENTRIES", defaults.profile_cache_max_entries,
            ),
            profile_prewarm=tuple(filter(None, (
                entry.strip() for entry in os.getenv("TTS_VOICE_PROFILE_PREWARM", "").split(",")
            ))),
        )
