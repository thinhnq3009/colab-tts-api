import base64
import hashlib
import json
from typing import Annotated, Literal

from botocore.exceptions import BotoCoreError, ClientError
from fastapi import APIRouter, Depends, Header, HTTPException, Path, Request, Response
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, model_validator
from redis.exceptions import RedisError

from dispatcher.config import LEGACY_VOICES
from shared.voices import CLONE_ID, LEGACY_PRESETS, VoiceRef

from .config import MAX_BYTES, revisions
from .queue import NAMESPACE, encode, graph
from .storage import IntegrityError, Storage

ID = r"^[0-9a-f]{32}$"
SHA = r"^[0-9a-f]{64}$"
BATCH_CAPABILITIES = ("ocr", "stt", "tts", "voice_clone")
INPUT_TYPES = Literal["video/mp4", "video/webm", "audio/wav", "audio/mpeg", "audio/flac",
                      "audio/mp4", "audio/ogg", "image/png", "image/jpeg"]
RequestId = Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=128)]


class Upload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sha256: str = Field(pattern=SHA)
    size: int = Field(gt=0, le=MAX_BYTES)
    content_type: INPUT_TYPES

    @model_validator(mode="after")
    def bound_image(self):
        if self.content_type.startswith("image/") and self.size > 16 * 1024 * 1024:
            raise ValueError("Images must be at most 16 MiB")
        return self


class Job(BaseModel):
    model_config = ConfigDict(extra="forbid")
    media: Upload
    source_mode: Literal["ocr", "stt", "hybrid"]
    source_language: str = Field(default="auto", pattern=r"^[A-Za-z-]{2,24}$")
    output: Literal["transcript", "translation", "video"] = "transcript"
    target_language: str = Field(default="vi", pattern=r"^[A-Za-z-]{2,24}$")
    voice: str | None = Field(default=None, max_length=64)
    roi: tuple[float, float, float, float] = (0.0, 0.65, 1.0, 0.35)
    priority: int = Field(default=0, ge=0, le=3)

    @model_validator(mode="after")
    def check(self):
        x, y, width, height = self.roi
        if not (0 <= x < x + width <= 1.000001 and 0 <= y < y + height <= 1.000001):
            raise ValueError("Invalid normalized ROI")
        if self.output == "video" and (self.target_language != "vi" or not self.media.content_type.startswith("video/")):
            raise ValueError("Video dubbing requires video input and Vietnamese output")
        media_kind = self.media.content_type.split("/", 1)[0]
        allowed = {"ocr": {"video", "image"}, "stt": {"video", "audio"}, "hybrid": {"video"}}
        if media_kind not in allowed[self.source_mode]:
            raise ValueError("Media type is incompatible with source mode")
        return self


class Recognition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    media: Upload
    source_language: str = Field(default="auto", pattern=r"^[A-Za-z-]{2,24}$")
    priority: int = Field(default=0, ge=0, le=3)


class OCR(Recognition):
    roi: tuple[float, float, float, float] = (0, 0, 1, 1)


class Speech(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=1500)
    voice: str | None = Field(default=None, max_length=64)
    priority: int = Field(default=0, ge=0, le=3)


class Capability(BaseModel):
    available: bool
    state: Literal["worker_offline", "disabled", "loading", "cold", "warm"]


class BatchReadiness(BaseModel):
    status: Literal["ok", "degraded", "worker_offline", "queue_unavailable"]
    workers_available: bool
    capabilities: dict[str, Capability]


def media_key(tenant, digest):
    return f"uai/v1/{tenant}/input/{digest}"


def checksum(digest):
    return base64.b64encode(bytes.fromhex(digest)).decode("ascii")


def router(settings, auth):
    api = APIRouter(prefix="/v1", tags=["universal-ai"])
    bearer = HTTPBearer(auto_error=False)

    async def tenant_id(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]):
        tenant, _ = auth.identify(credentials)
        if tenant is None:
            raise HTTPException(401, "unauthorized", headers={"WWW-Authenticate": "Bearer"})
        return tenant

    async def no_store(response: Response):
        response.headers["Cache-Control"] = "no-store"

    api.dependencies.append(Depends(no_store))
    Tenant = Annotated[str, Depends(tenant_id)]

    @api.get("/health/ready", response_model=BatchReadiness,
             responses={503: {"description": "Batch worker or queue unavailable.", "model": BatchReadiness}})
    async def batch_ready(request: Request):
        try:
            raw = await request.app.state.video_queue.redis.get(NAMESPACE + "heartbeat")
        except (RedisError, OSError, TimeoutError):
            return JSONResponse({"status": "queue_unavailable", "workers_available": False,
                                 "capabilities": {}}, status_code=503, headers={"Cache-Control": "no-store"})
        heartbeat = json.loads(raw) if raw else {}
        configured = set(heartbeat.get("configured", ()))
        loading = set(heartbeat.get("loading", ()))
        warm = set(heartbeat.get("warm", ()))
        capabilities = {}
        for kind in BATCH_CAPABILITIES:
            if not heartbeat:
                state = "worker_offline"
            elif kind not in configured or (kind == "voice_clone" and not settings.voice_clone_enabled):
                state = "disabled"
            elif kind in loading:
                state = "loading"
            else:
                state = "warm" if kind in warm else "cold"
            capabilities[kind] = {"available": state in {"loading", "warm", "cold"}, "state": state}
        status = "ok" if all(cap["available"] for cap in capabilities.values()) else "degraded"
        return JSONResponse(
            {"status": status if heartbeat else "worker_offline",
             "workers_available": bool(heartbeat), "capabilities": capabilities},
            status_code=200 if heartbeat else 503, headers={"Cache-Control": "no-store"},
        )

    @api.post("/video/uploads")
    @api.post("/uploads")
    async def upload(body: Upload, request: Request, tenant: Tenant):
        state = request.app.state
        try:
            if not await state.video_queue.run("upload_budget", tenant):
                raise HTTPException(429, "upload_rate_limit")
        except RedisError:
            raise HTTPException(503, "queue_unavailable") from None
        s3 = state.video_s3
        headers = {"Content-Type": body.content_type, "Content-Length": str(body.size),
                   "x-amz-checksum-sha256": checksum(body.sha256), "If-None-Match": "*",
                   "x-amz-sdk-checksum-algorithm": "SHA256",
                   "x-amz-server-side-encryption": "AES256"}
        try:
            url = await s3._run(
                lambda: s3.client.generate_presigned_url(
                    "put_object", Params={"Bucket": settings.bucket, "Key": media_key(tenant, body.sha256),
                                          "ContentType": body.content_type, "ContentLength": body.size,
                                          "ChecksumAlgorithm": "SHA256", "ChecksumSHA256": checksum(body.sha256),
                                          "IfNoneMatch": "*",
                                          "ServerSideEncryption": "AES256"}, ExpiresIn=300)
            )
        except (ClientError, BotoCoreError):
            raise HTTPException(503, "storage_unavailable") from None
        return {"method": "PUT", "url": url, "headers": headers, "expires_in": 300}

    @api.post("/ocr", status_code=202)
    async def submit_ocr(body: OCR, request: Request, tenant: Tenant, idem: RequestId):
        try:
            job = Job(**body.model_dump(), source_mode="ocr")
        except ValueError:
            raise HTTPException(422, "invalid_ocr_input") from None
        return await submit(job, request, tenant, idem)

    @api.post("/stt", status_code=202)
    async def submit_stt(body: Recognition, request: Request, tenant: Tenant, idem: RequestId):
        try:
            job = Job(**body.model_dump(), source_mode="stt")
        except ValueError:
            raise HTTPException(422, "invalid_stt_input") from None
        return await submit(job, request, tenant, idem)

    @api.post("/tts", status_code=202)
    async def submit_tts(body: Speech, request: Request, tenant: Tenant, idem: RequestId):
        state = request.app.state
        payload = body.text.encode()
        sha = hashlib.sha256(payload).hexdigest()
        spec = {"source_mode": "tts", "output": "audio", "priority": body.priority, "voice": body.voice}
        digest = hashlib.sha256(encode([spec, sha]).encode()).hexdigest()
        if previous := await replay(state, tenant, idem, digest):
            return previous
        spec["revisions"] = revisions(settings.voice_compatibility)
        try:
            if not await state.video_queue.run("upload_budget", tenant):
                raise HTTPException(429, "upload_rate_limit")
            spec["voice"] = await snapshot_voice(state, tenant, body.voice)
        except RedisError:
            raise HTTPException(503, "queue_unavailable") from None
        spec["tts_options"] = tts_options()
        storage = Storage(state.video_s3.client, settings.bucket)
        try:
            spec["text_ref"] = await state.video_s3._run(storage.put_input, media_key(tenant, sha), payload, sha)
        except (ClientError, BotoCoreError, IntegrityError):
            raise HTTPException(503, "storage_unavailable") from None
        return await submit_job(state, tenant, idem, spec, digest)

    async def replay(state, tenant, idem, digest):
        try:
            previous = await state.video_queue.replay(tenant, idem, digest)
        except RedisError:
            raise HTTPException(503, "queue_unavailable") from None
        if previous:
            if previous[0] == "existing":
                return {"id": previous[1]}
            raise HTTPException(409, "conflict")
        return None

    def tts_options():
        return {"pitch": settings.pitch, "encoder_revision": settings.encoder_revision}

    @api.post("/video/jobs", status_code=202)
    async def submit(body: Job, request: Request, tenant: Tenant, idem: RequestId):
        state = request.app.state
        spec = body.model_dump(mode="json")
        digest = hashlib.sha256(encode(spec).encode()).hexdigest()
        if previous := await replay(state, tenant, idem, digest):
            return previous
        key = media_key(tenant, body.media.sha256)
        try:
            info = await state.video_s3._run(
                lambda: state.video_s3.client.head_object(Bucket=settings.bucket, Key=key, ChecksumMode="ENABLED")
            )
        except ClientError as error:
            code = error.response["ResponseMetadata"]["HTTPStatusCode"]
            raise HTTPException(422 if code == 404 else 503, "input_unavailable") from None
        except BotoCoreError:
            raise HTTPException(503, "storage_unavailable") from None
        if (info["ContentLength"] != body.media.size or info.get("ContentType") != body.media.content_type
                or info.get("ChecksumSHA256") != checksum(body.media.sha256) or not info.get("ETag")):
            raise HTTPException(422, "input_mismatch")
        spec["media"].update(key=key, etag=info["ETag"], version=info.get("VersionId"))
        spec["revisions"] = revisions(settings.voice_compatibility)
        required = set(graph(spec)) & {"ocr", "stt", "tts", "translate"}
        if any(not spec["revisions"][stage] for stage in required):
            raise HTTPException(503, "revision_unconfigured")
        try:
            spec["voice"] = await snapshot_voice(state, tenant, body.voice) if body.output == "video" else None
            if body.output == "video":
                spec["tts_options"] = tts_options()
        except RedisError:
            raise HTTPException(503, "queue_unavailable") from None
        return await submit_job(state, tenant, idem, spec, digest)

    async def submit_job(state, tenant, idem, spec, digest):
        try:
            await state.video_queue.reconcile()
            result = await state.video_queue.submit(tenant, idem, spec, digest=digest)
        except RedisError:
            raise HTTPException(503, "queue_unavailable") from None
        if result[0] in {"created", "existing"}:
            return {"id": result[1]}
        raise HTTPException(429 if result[0] == "capacity" else 409, result[0])

    async def read(state, job_id, tenant):
        try:
            await state.video_queue.reconcile()
            result = await state.video_queue.status(job_id, tenant)
        except RedisError:
            raise HTTPException(503, "queue_unavailable") from None
        if result is None:
            raise HTTPException(404, "job_not_found")
        return result

    JobId = Annotated[str, Path(pattern=ID)]

    @api.get("/video/jobs/{job_id}")
    @api.get("/jobs/{job_id}")
    async def status(job_id: JobId, request: Request, tenant: Tenant):
        state = request.app.state
        job, stages, voice_valid = await read(state, job_id, tenant)
        try:
            raw = await state.video_queue.redis.get(NAMESPACE + "heartbeat")
        except RedisError:
            raise HTTPException(503, "queue_unavailable") from None
        result = {"id": job_id, "state": job["state"], "error": job.get("error"),
                  "deadline_ms": job["deadline"], "stages": {}}
        worker = json.loads(raw) if raw else None
        for kind, stage in stages.items():
            detail = {name: stage[name] for name in ("state", "attempts", "error", "retry_at") if name in stage}
            detail["checkpoints"] = len(stage.get("checkpoints", {}))
            if stage["state"] == "READY":
                reason = "worker_offline"
                if worker:
                    reason = "waiting_scheduler" if kind in worker["configured"] else "waiting_engine"
                detail["pending_reason"] = reason
            result["stages"][kind] = detail
        if job["state"] == "SUCCEEDED" and voice_valid:
            last = stages[job["order"][-1]]
            output = last["output"]
            ocr_output = stages.get("ocr", {}).get("output", {})
            try:
                download = await sign_download(state.video_s3, output)
                subtitles = await sign_download(state.video_s3, output["subtitles"]) if "subtitles" in output else None
                text_regions = (await sign_download(state.video_s3, ocr_output["text_regions"])
                                if "text_regions" in ocr_output else None)
                current = await state.video_queue.run("download_guard", job_id, tenant)
            except (RedisError, ClientError, BotoCoreError):
                raise HTTPException(503, "download_unavailable") from None
            if current:
                result["download"] = download
                result["expires_in"] = settings.signed_url_seconds
                if subtitles:
                    result["subtitles"] = subtitles
                if text_regions:
                    result["text_regions"] = text_regions
            else:
                result["error"] = "voice_changed"
        elif job["state"] == "SUCCEEDED":
            result["error"] = "voice_changed"
        return result

    @api.post("/jobs/{job_id}/cancel", status_code=202)
    @api.post("/jobs/{job_id}/retry", status_code=202)
    @api.post("/video/jobs/{job_id}/cancel", status_code=202)
    @api.post("/video/jobs/{job_id}/retry", status_code=202)
    async def transition(job_id: JobId, request: Request, tenant: Tenant):
        state = request.app.state
        await read(state, job_id, tenant)
        op = request.url.path.rsplit("/", 1)[-1]
        try:
            changed = await state.video_queue.run(op, job_id, tenant)
        except RedisError:
            raise HTTPException(503, "queue_unavailable") from None
        if not changed:
            raise HTTPException(409, "transition_rejected")
        return {"id": job_id}

    async def snapshot_voice(state, tenant, voice):
        voice = voice or settings.default_voice
        if CLONE_ID.fullmatch(voice):
            if not settings.voice_clone_enabled:
                raise HTTPException(422, "voice_unavailable")
            record = await state.voice_registry.get(tenant, voice)
            if record.get("status") != "ready" or record.get("compatibility") != settings.voice_compatibility:
                raise HTTPException(422, "voice_unavailable")
            ref = VoiceRef.from_record(tenant, record)
            return {"id": voice, "registry_key": f"{settings.namespace}:voices:{tenant}:{voice}",
                    "revision": ref.revision, "compatibility": ref.compatibility, "sha256": ref.profile_sha256}
        voice = LEGACY_VOICES.get(voice, voice)
        if voice not in settings.enabled_voices:
            raise HTTPException(422, "voice_unavailable")
        return {"id": LEGACY_PRESETS.get(voice, voice)}

    async def sign_download(s3, ref):
        params = {"Bucket": settings.bucket, "Key": ref["key"]}
        if ref.get("version") and ref["version"] != "null":
            params["VersionId"] = ref["version"]
        return await s3._run(lambda: s3.client.generate_presigned_url(
            "get_object", Params=params, ExpiresIn=settings.signed_url_seconds
        ))

    return api
