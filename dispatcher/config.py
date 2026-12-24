import json
import os
import re
from dataclasses import dataclass

from shared.voices import LEGACY_PRESETS, PRESETS, TENANT_ID, compatibility


LEGACY_VOICES = {
    "vi-VN-HoaiMyNeural": "f",
    "vi-VN-NamMinhNeural": "m",
    "en-US-AnaNeural": "en",
    "en-US-GuyNeural": "enm",
}
DEFAULT_ENABLED_VOICES = frozenset(PRESETS) | frozenset(LEGACY_PRESETS)
VOICE_ALIASES = DEFAULT_ENABLED_VOICES | frozenset(LEGACY_VOICES.values())


def _integer(name: str, default: int, minimum: int = 1, maximum: int | None = None) -> int:
    value = int(os.getenv(name, str(default)))
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"Invalid {name}")
    return value


def _flag(name: str) -> bool:
    value = os.getenv(name, "false").strip().lower()
    if value not in {"true", "false", "1", "0"}:
        raise ValueError(f"Invalid {name}")
    return value in {"true", "1"}


def _tenant_keys() -> tuple[tuple[str, str, str], ...]:
    try:
        tenants = json.loads(os.getenv("TTS_VOICE_TENANT_KEYS", "{}"))
        if not isinstance(tenants, dict) or len(tenants) > 32:
            raise ValueError()
        if any(not isinstance(keys, dict) or keys.keys() != {"playback", "admin"} for keys in tenants.values()):
            raise ValueError()
        return tuple((tenant, keys["playback"], keys["admin"]) for tenant, keys in tenants.items())
    except (ValueError, TypeError):
        raise ValueError("Invalid TTS_VOICE_TENANT_KEYS") from None


@dataclass(frozen=True, slots=True)
class Settings:
    redis_url: str = "redis://localhost:6379/0"
    namespace: str = "tts"
    redis_socket_timeout_ms: int = 1_000
    redis_max_connections: int = 128
    bucket: str = ""
    region: str = "ap-southeast-1"
    endpoint: str | None = None
    s3_addressing_style: str = "auto"
    signing_concurrency: int = 16
    signed_url_seconds: int = 300
    api_key: str = ""
    cors_origins: tuple[str, ...] = ()
    timeout_ms: int = 5_000
    max_query_bytes: int = 24_576
    max_waiters: int = 128
    max_tenant_waiters: int = 128
    queue_cap: int = 8
    reconcile_ms: int = 300
    subscriber_reconnect_ms: int = 250
    retry_after_seconds: int = 1
    default_voice: str = "f"
    enabled_voices: frozenset[str] = DEFAULT_ENABLED_VOICES
    model: str = "pnnbao-ump/VieNeu-TTS-v3-Turbo"
    model_revision: str = "61b85e3d937fbbacb387714180e8182823512523"
    runtime_revision: str = "a37952907cd2e30e4105faee9f2c2abd22e9f5c2"
    codec_revision: str = "6aa02b01e445cc585582cf0ba480bc3ea6c8dd68"
    voice_profile_version: str = "vi-presets-v1"
    encoder_revision: str = "ffmpeg-mp3-v1"
    pitch: float = 1.06
    audio_prefix: str = "tts/audio"
    voice_clone_enabled: bool = False
    voice_clone_admin_secret: str = ""
    voice_tenant: str = "default"
    voice_tenant_keys: tuple[tuple[str, str, str], ...] = ()
    voice_storage_prefix: str = "voices"
    voice_upload_max_bytes: int = 10 * 1024 * 1024
    voice_upload_ttl_seconds: int = 300
    voice_upload_window_seconds: int = 900
    voice_idempotency_ttl_seconds: int = 86_400
    voice_clone_job_ttl_ms: int = 600_000
    voice_clone_queue_cap: int = 64
    voice_clone_per_tenant_cap: int = 16
    voice_resource_per_tenant_cap: int = 128
    voice_create_per_minute: int = 16
    universal_video_enabled: bool = False
    batch_voices: frozenset[str] | None = None  # None means all configured checkpoints.

    def allows_batch_voice(self, slug):
        return self.batch_voices is None or slug in self.batch_voices

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[-_A-Za-z0-9:.]{1,128}", self.namespace):
            raise ValueError("Invalid REDIS_NAMESPACE")
        if not 1 <= self.timeout_ms <= 6_000:
            raise ValueError("TTS_SYNC_TIMEOUT_MS must be between 1 and 6000")
        if not self.enabled_voices <= VOICE_ALIASES or self.default_voice not in self.enabled_voices:
            raise ValueError("Default voice must be one of TTS_ENABLED_VOICES")
        if not 0.5 <= self.pitch <= 2:
            raise ValueError("TTS_PITCH must describe a ratio between 0.5 and 2")
        if self.s3_addressing_style not in {"auto", "path", "virtual"}:
            raise ValueError("Invalid S3_ADDRESSING_STYLE")
        if not TENANT_ID.fullmatch(self.voice_tenant):
            raise ValueError("Invalid TTS_VOICE_TENANT")
        if not re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", self.voice_storage_prefix):
            raise ValueError("Invalid TTS_VOICE_STORAGE_PREFIX")
        if len(self.voice_storage_prefix) > 256:
            raise ValueError("Invalid TTS_VOICE_STORAGE_PREFIX")
        audio_path = self.audio_prefix.rstrip("/") + "/"
        voice_path = self.voice_storage_prefix + "/"
        if self.voice_clone_enabled and (audio_path.startswith(voice_path) or voice_path.startswith(audio_path)):
            raise ValueError("Voice storage prefix overlaps playback audio")
        if not (1 <= self.voice_upload_ttl_seconds <= min(self.voice_upload_window_seconds, 300)
                and self.voice_upload_window_seconds <= self.voice_idempotency_ttl_seconds):
            raise ValueError("Invalid voice upload window or idempotency TTL")
        if not 1 <= self.voice_upload_max_bytes <= 10 * 1024 * 1024:
            raise ValueError("Invalid TTS_VOICE_UPLOAD_MAX_BYTES")
        if len(self.voice_tenant_keys) > 32:
            raise ValueError("Too many voice tenants")
        tenants = {self.voice_tenant}
        configured_tokens = [token for token in (self.api_key, self.voice_clone_admin_secret) if token]
        for tenant, playback_token, admin_token in self.voice_tenant_keys:
            if not TENANT_ID.fullmatch(tenant) or tenant in tenants:
                raise ValueError("Invalid or duplicate voice tenant")
            if not all(isinstance(token, str) and token for token in (playback_token, admin_token)):
                raise ValueError("Missing voice tenant credentials")
            tenants.add(tenant)
            configured_tokens.extend((playback_token, admin_token))
        if len(set(configured_tokens)) != len(configured_tokens):
            raise ValueError("Ambiguous voice credentials")
        if min(self.voice_clone_job_ttl_ms, self.voice_clone_queue_cap, self.voice_clone_per_tenant_cap,
               self.voice_resource_per_tenant_cap, self.voice_create_per_minute) <= 0:
            raise ValueError("Invalid voice enrollment quota or deadline")

    @property
    def voice_compatibility(self) -> str:
        return compatibility(self.model, self.model_revision, self.runtime_revision,
                             self.codec_revision, self.voice_profile_version)

    @classmethod
    def from_env(cls) -> "Settings":
        defaults = cls()
        voice = os.getenv("TTS_DEFAULT_VOICE") or os.getenv("TTS_VOICE") or defaults.default_voice
        pitch = os.getenv("TTS_PITCH", str(defaults.pitch))
        enabled = os.getenv("TTS_ENABLED_VOICES", "*")
        selected = frozenset(v.strip() for v in enabled.split(",") if v.strip())
        from universal.review import VOICES
        return cls(
            redis_url=os.getenv("REDIS_URL", defaults.redis_url),
            namespace=os.getenv("REDIS_NAMESPACE", defaults.namespace),
            redis_socket_timeout_ms=_integer("REDIS_SOCKET_TIMEOUT_MS", defaults.redis_socket_timeout_ms),
            redis_max_connections=_integer("REDIS_MAX_CONNECTIONS", defaults.redis_max_connections),
            bucket=os.getenv("S3_BUCKET", defaults.bucket),
            audio_prefix=os.getenv("S3_AUDIO_PREFIX", defaults.audio_prefix),
            region=os.getenv("S3_REGION", defaults.region),
            endpoint=os.getenv("S3_ENDPOINT_URL") or None,
            s3_addressing_style=os.getenv("S3_ADDRESSING_STYLE", defaults.s3_addressing_style),
            signing_concurrency=_integer("TTS_S3_SIGN_CONCURRENCY", defaults.signing_concurrency),
            signed_url_seconds=_integer("S3_SIGNED_URL_TTL_SECONDS", defaults.signed_url_seconds, maximum=604_800),
            api_key=os.getenv("TTS_API_KEY", ""),
            cors_origins=tuple(
                origin.strip() for origin in os.getenv("TTS_CORS_ORIGINS", "").split(",") if origin.strip()
            ),
            timeout_ms=_integer("TTS_SYNC_TIMEOUT_MS", defaults.timeout_ms, maximum=6_000),
            max_query_bytes=_integer("TTS_MAX_QUERY_BYTES", defaults.max_query_bytes),
            max_waiters=_integer("TTS_MAX_WAITERS", defaults.max_waiters),
            max_tenant_waiters=_integer("TTS_MAX_TENANT_WAITERS", defaults.max_tenant_waiters),
            queue_cap=_integer("TTS_LIVE_QUEUE_CAP", defaults.queue_cap),
            reconcile_ms=_integer("TTS_RECONCILE_MS", defaults.reconcile_ms),
            subscriber_reconnect_ms=_integer("TTS_SUBSCRIBER_RECONNECT_MS", defaults.subscriber_reconnect_ms),
            retry_after_seconds=_integer("TTS_RETRY_AFTER_SECONDS", defaults.retry_after_seconds),
            default_voice=LEGACY_VOICES.get(voice, voice),
            batch_voices=None if enabled.strip() == "*" else selected.intersection(VOICES),
            enabled_voices=defaults.enabled_voices if enabled.strip() == "*" else selected.difference(VOICES),
            model=os.getenv("VIENEU_MODEL", defaults.model),
            model_revision=os.getenv("VIENEU_REVISION", defaults.model_revision),
            runtime_revision=os.getenv("VIENEU_RUNTIME_REVISION", defaults.runtime_revision),
            codec_revision=os.getenv("VIENEU_CODEC_REVISION", defaults.codec_revision),
            voice_profile_version=os.getenv("VOICE_PROFILE_VERSION", defaults.voice_profile_version),
            encoder_revision=os.getenv("TTS_ENCODER_REVISION", defaults.encoder_revision),
            pitch=1 + float(pitch[:-1]) / 100 if pitch.endswith("%") else float(pitch),
            voice_clone_enabled=_flag("TTS_VOICE_CLONE_ENABLED"),
            voice_clone_admin_secret=os.getenv("TTS_VOICE_CLONE_ADMIN_SECRET", ""),
            voice_tenant=os.getenv("TTS_VOICE_TENANT", defaults.voice_tenant),
            voice_tenant_keys=_tenant_keys(),
            voice_storage_prefix=os.getenv("TTS_VOICE_STORAGE_PREFIX", defaults.voice_storage_prefix).strip("/"),
            voice_upload_max_bytes=_integer("TTS_VOICE_UPLOAD_MAX_BYTES", defaults.voice_upload_max_bytes),
            voice_upload_ttl_seconds=_integer("TTS_VOICE_UPLOAD_TTL_SECONDS", defaults.voice_upload_ttl_seconds),
            voice_upload_window_seconds=_integer("TTS_VOICE_UPLOAD_WINDOW_SECONDS", defaults.voice_upload_window_seconds),
            voice_idempotency_ttl_seconds=_integer("TTS_VOICE_IDEMPOTENCY_TTL_SECONDS", defaults.voice_idempotency_ttl_seconds),
            voice_clone_job_ttl_ms=_integer("TTS_VOICE_CLONE_JOB_TTL_MS", defaults.voice_clone_job_ttl_ms),
            voice_clone_queue_cap=_integer("TTS_VOICE_CLONE_QUEUE_CAP", defaults.voice_clone_queue_cap),
            voice_clone_per_tenant_cap=_integer("TTS_VOICE_CLONE_PER_TENANT_CAP", defaults.voice_clone_per_tenant_cap),
            voice_resource_per_tenant_cap=_integer("TTS_VOICE_RESOURCE_PER_TENANT_CAP", defaults.voice_resource_per_tenant_cap),
            voice_create_per_minute=_integer("TTS_VOICE_CREATE_PER_MINUTE", defaults.voice_create_per_minute),
            universal_video_enabled=_flag("UAI_VIDEO_ENABLED"),
        )
