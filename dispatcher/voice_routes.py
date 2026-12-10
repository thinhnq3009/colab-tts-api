"""Bounded metadata-only voice administration."""

import asyncio
import hashlib
import json
import logging
import secrets
import time
import unicodedata
from datetime import datetime, timezone
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field
from redis.exceptions import RedisError
from starlette.requests import ClientDisconnect

from shared.voices import CLONE_ID, SHA256

from .config import Settings
from .signing import SigningUnavailable
from .voice_storage import ReferenceMismatch, ReferenceMissing


ADMIN_BEARER = HTTPBearer(auto_error=False, scheme_name="VoiceAdmin", description="Tenant-scoped voice administrator.")
AUTH_ERRORS = {
    401: {"description": "Bearer credentials required."},
    403: {"description": "Tenant voice administrator scope required."},
    404: {"description": "Voice unavailable to this tenant, or cloning disabled."},
    503: {"description": "Redis or S3 unavailable."},
}
STATE_ERRORS = {
    409: {"description": "Current voice, idempotency key or reference metadata conflicts with the request."},
    429: {"description": "Enrollment quota or rate limit exceeded."},
}
UPLOAD_TYPES = {"audio/wav", "audio/mpeg"}
PENDING = {"upload_pending", "queued", "cloning"}
RETRY_SECONDS = 2
BODY_MAX_BYTES = 8192
DEPENDENCY_ERRORS = (RedisError, OSError, SigningUnavailable, TimeoutError)
LOGGER = logging.getLogger(__name__)


class InitMetadata(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    name: str
    content_type: str = Field(description="audio/wav or audio/mpeg.")
    size_bytes: int = Field(description="Exact file size in bytes, up to the configured limit of at most 10 MiB.")
    sha256: str = Field(description="Lowercase hexadecimal SHA-256 of the reference file.")
    denoise: bool = True
    consent_confirmed: bool = Field(description="Set true when you have permission to clone this voice.")


VoiceStatus = Literal["upload_pending", "queued", "cloning", "ready", "failed", "expired", "deleted"]


class DirectUploadForm(BaseModel):
    method: Literal["POST"]
    url: str
    fields: dict[str, str]
    expires_in: int


class InitVoiceResponse(BaseModel):
    id: str
    slug: str
    status: VoiceStatus
    upload: DirectUploadForm | None = None


class CompleteVoiceResponse(BaseModel):
    id: str
    status: VoiceStatus
    retry_after_seconds: int | None = None


class VoiceStatusResponse(BaseModel):
    id: str
    slug: str
    name: str | None = None
    status: VoiceStatus
    revision: int | None = None
    created_at: datetime
    updated_at: datetime
    error_code: str | None = None


class VoiceAuth:
    def __init__(self, settings: Settings):
        self.playback_required = bool(settings.api_key)
        credentials = [(settings.voice_tenant, settings.api_key, False)]
        if settings.voice_clone_enabled:
            credentials.append((settings.voice_tenant, settings.voice_clone_admin_secret, True))
            for tenant, playback_token, admin_token in settings.voice_tenant_keys:
                credentials.extend(((tenant, playback_token, False), (tenant, admin_token, True)))
        self.credentials = [(tenant, hashlib.sha256(token.encode()).digest(), is_admin)
                            for tenant, token, is_admin in credentials if token]

    def identify(self, credentials: HTTPAuthorizationCredentials | None) -> tuple[str | None, bool]:
        if credentials is not None:
            supplied = hashlib.sha256(credentials.credentials.encode()).digest()
            identity = (None, False)
            for tenant, token, is_admin in self.credentials:
                if secrets.compare_digest(supplied, token):
                    identity = (tenant, is_admin)
            return identity
        return None, False


def _error(status: int, code: str) -> JSONResponse:
    headers = {"Cache-Control": "no-store"}
    if status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    if status in {429, 503}:
        headers["Retry-After"] = str(RETRY_SECONDS)
    return JSONResponse({"error": code}, status_code=status, headers=headers)


def _status(record: dict[str, str]) -> dict:
    result = {"id": record["id"], "slug": record["id"], "status": record["status"]}
    for key in ("name", "error_code"):
        if key in record:
            result[key] = record[key]
    if "revision" in record:
        result["revision"] = int(record["revision"])
    for key in ("created_at", "updated_at"):
        timestamp = int(record[f"{key}_ms"]) / 1000
        result[key] = datetime.fromtimestamp(timestamp, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    return result


def _status_headers(status: str) -> dict[str, str]:
    headers = {"Cache-Control": "no-store"}
    if status in PENDING:
        headers["Retry-After"] = str(RETRY_SECONDS)
    return headers


async def _read_metadata(request: Request) -> InitMetadata:
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
        raise ValueError()
    body = bytearray()
    async with asyncio.timeout(5):
        async for chunk in request.stream():
            if len(body) + len(chunk) > BODY_MAX_BYTES:
                raise ValueError()
            body.extend(chunk)
    return InitMetadata.model_validate_json(body)


def voice_routes(settings: Settings, auth: VoiceAuth, *, prefix="/api/tts/voices") -> APIRouter:
    legacy = prefix == "/api/tts/voices"
    router = APIRouter(prefix=prefix, deprecated=legacy,
                       tags=["Legacy playback (deprecated)" if legacy else "Voice cloning"])

    def replacement(method: str, suffix: str = "") -> str:
        return f"For batch clients, use `{method} /v1/voices{suffix}`. " if legacy else ""

    async def authorize(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(ADMIN_BEARER)],
    ) -> str | Response:
        if not settings.voice_clone_enabled:
            return _error(404, "voice_not_found")
        tenant, is_admin = auth.identify(credentials)
        if tenant is None:
            return _error(401, "unauthorized")
        if not is_admin:
            return _error(403, "admin_required")
        return tenant

    Admin = Annotated[str | Response, Depends(authorize)]

    @router.post("/clone", status_code=201, summary="Create or replay a voice upload request",
                 description=replacement("POST", "/clone") +
                             "Use the VoiceAdmin token. Submit metadata for a WAV or MP3 reference within the configured "
                             "duration limit (at most 30 seconds). If `upload` is returned, POST to its S3 URL as "
                             "multipart/form-data with all returned fields followed by the binary `file` field. "
                             "Keep the API bearer on dispatcher requests. Then call the voice's `/complete` endpoint.",
                 response_model=InitVoiceResponse,
                 responses=AUTH_ERRORS | STATE_ERRORS | {
                     400: {"description": "Invalid metadata, consent or idempotency key."},
                     413: {"description": "Declared reference exceeds allowed size."},
                     415: {"description": "Reference type must be WAV or MP3."},
                 },
                 openapi_extra={
                     "parameters": [{"name": "Idempotency-Key", "in": "header", "required": True,
                                     "schema": {"type": "string", "minLength": 1, "maxLength": 128}}],
                     "requestBody": {"required": True, "content": {
                         "application/json": {"schema": InitMetadata.model_json_schema(), "examples": {
                             "wav": {"summary": "Example only. Replace the checksum and size with your file's values.",
                                     "value": {"name": "Giọng mẫu", "content_type": "audio/wav", "size_bytes": 192044,
                                               "sha256": "a" * 64, "denoise": True, "consent_confirmed": False}},
                         }},
                     }},
                 })
    async def initiate(request: Request, tenant: Admin):
        if isinstance(tenant, Response):
            return tenant
        idem_key = request.headers.get("Idempotency-Key", "")
        if not (1 <= len(idem_key) <= 128 and all(33 <= ord(char) <= 126 for char in idem_key)):
            return _error(400, "invalid_idempotency_key")
        try:
            data = await _read_metadata(request)
        except (ValueError, ClientDisconnect, TimeoutError):
            return _error(400, "invalid_metadata")
        if not data.consent_confirmed:
            return _error(400, "consent_required")
        if data.size_bytes > settings.voice_upload_max_bytes:
            return _error(413, "reference_too_large")
        if data.content_type not in UPLOAD_TYPES:
            return _error(415, "unsupported_reference_type")
        name = data.name.strip()
        if not (1 <= len(name) <= 120 and SHA256.fullmatch(data.sha256) and data.size_bytes > 0
                and not any(unicodedata.category(char) in {"Cc", "Cs"} for char in name)):
            return _error(400, "invalid_metadata")

        voice_id = f"clone-{uuid4()}"
        canonical = data.model_dump()
        canonical["name"] = name
        digest = hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        metadata = {
            "name": name, "size_bytes": str(data.size_bytes), "content_type": data.content_type,
            "sha256": data.sha256, "denoise": str(int(data.denoise)), "consent_confirmed": "1",
            "compatibility": settings.voice_compatibility,
            "reference_key": f"{settings.voice_storage_prefix}/{tenant}/{voice_id}/upload/{uuid4().hex}/reference",
        }
        try:
            registry = request.app.state.voice_registry
            kind, record, now = await registry.create(
                tenant, voice_id, hashlib.sha256(idem_key.encode("ascii")).hexdigest(), digest, metadata,
                1000 * settings.voice_upload_window_seconds, settings.voice_resource_per_tenant_cap,
                1000 * settings.voice_idempotency_ttl_seconds, settings.voice_create_per_minute,
            )
            if kind == "conflict":
                return _error(409, "idempotency_conflict")
            if kind == "full":
                return _error(429, "voice_quota_exceeded")
            status = record["status"]
            result = {"id": record["id"], "slug": record["id"], "status": status}
            if status == "upload_pending":
                expires_in = min(settings.voice_upload_ttl_seconds, (int(record["upload_deadline_ms"]) - now + 999) // 1000)
                async with asyncio.timeout(3):
                    form = await request.app.state.voice_storage.presigned_upload(
                        record["reference_key"], record["content_type"], int(record["size_bytes"]), expires_in,
                    )
                status = (await registry.get(tenant, record["id"]))["status"]
                result["status"] = status
                if status == "upload_pending":
                    result["upload"] = {"method": "POST", **form, "expires_in": expires_in}
            return JSONResponse(result, status_code=201, headers=_status_headers(status))
        except DEPENDENCY_ERRORS:
            return _error(503, "voice_service_unavailable")

    @router.post("/{voice_id}/complete", status_code=202, summary="Verify the uploaded reference and queue enrollment",
                 description=replacement("POST", "/{voice_id}/complete") +
                             "Call after the S3 form upload succeeds. Poll the voice status using the same admin token.",
                 response_model=CompleteVoiceResponse,
                 responses=AUTH_ERRORS | STATE_ERRORS)
    async def complete(request: Request, voice_id: str, tenant: Admin):
        if isinstance(tenant, Response):
            return tenant
        if not CLONE_ID.fullmatch(voice_id):
            return _error(404, "voice_not_found")
        registry = request.app.state.voice_registry
        try:
            record = await registry.get(tenant, voice_id)
            if not record:
                return _error(404, "voice_not_found")
            if record["status"] == "upload_pending":
                try:
                    async with asyncio.timeout(3):
                        version, etag = await request.app.state.voice_storage.head_reference(
                            record["reference_key"], int(record["size_bytes"]), record["content_type"],
                        )
                    if not version and not etag:
                        raise ReferenceMismatch()
                except (ReferenceMissing, ReferenceMismatch):
                    record = await registry.get(tenant, voice_id)
                    if record["status"] == "upload_pending":
                        raise
                else:
                    await registry.setup(record["compatibility"])
                    enqueue_started = time.perf_counter()
                    kind, record = await registry.complete(
                        tenant, voice_id, version, etag, settings.voice_clone_job_ttl_ms,
                        settings.voice_clone_queue_cap, settings.voice_clone_per_tenant_cap,
                    )
                    if kind == "full":
                        return _error(429, "clone_queue_full")
                    if kind == "missing":
                        return _error(404, "voice_not_found")
                    if kind == "queued":
                        LOGGER.info("clone_phase phase=enqueue duration_ms=%.1f",
                                    (time.perf_counter() - enqueue_started) * 1000)
            status = record["status"]
            if status in {"deleted", "expired"}:
                return _error(409, f"voice_{status}")
            result = {"id": voice_id, "status": status}
            if status in PENDING:
                result["retry_after_seconds"] = RETRY_SECONDS
            return JSONResponse(result, status_code=202, headers=_status_headers(status))
        except ReferenceMissing:
            return _error(409, "reference_missing")
        except ReferenceMismatch:
            return _error(409, "reference_mismatch")
        except DEPENDENCY_ERRORS:
            return _error(503, "voice_service_unavailable")

    @router.get("/{voice_id}", summary="Read voice enrollment status", response_model=VoiceStatusResponse,
                description=replacement("GET", "/{voice_id}") +
                            "When status is `ready`, pass `id` as `voice` to `POST /v1/tts`. "
                            "If enrollment fails, inspect `error_code`.",
                responses=AUTH_ERRORS)
    async def status(request: Request, voice_id: str, tenant: Admin):
        if isinstance(tenant, Response):
            return tenant
        if not CLONE_ID.fullmatch(voice_id):
            return _error(404, "voice_not_found")
        try:
            record = await request.app.state.voice_registry.get(tenant, voice_id)
        except DEPENDENCY_ERRORS:
            return _error(503, "voice_service_unavailable")
        if not record:
            return _error(404, "voice_not_found")
        return JSONResponse(_status(record), headers=_status_headers(record["status"]))

    @router.delete("/{voice_id}", status_code=204, summary="Tombstone a voice and schedule artifact cleanup",
                   description=replacement("DELETE", "/{voice_id}") or "Remove the voice from your tenant's catalog.",
                   responses=AUTH_ERRORS)
    async def remove(request: Request, voice_id: str, tenant: Admin):
        if isinstance(tenant, Response):
            return tenant
        if not CLONE_ID.fullmatch(voice_id):
            return _error(404, "voice_not_found")
        try:
            if await request.app.state.voice_registry.delete(tenant, voice_id):
                return Response(status_code=204, headers=_status_headers("deleted"))
        except DEPENDENCY_ERRORS:
            return _error(503, "voice_service_unavailable")
        return _error(404, "voice_not_found")

    return router
