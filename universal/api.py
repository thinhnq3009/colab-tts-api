import base64
import hashlib
from typing import Annotated, Literal

from botocore.exceptions import BotoCoreError, ClientError
from fastapi import APIRouter, Body, Depends, Header, HTTPException, Path, Request, Response
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, model_validator
from redis.exceptions import RedisError

from dispatcher.config import LEGACY_VOICES
from shared.voices import CLONE_ID, LEGACY_PRESETS, VoiceRef

from . import review
from .config import MAX_BYTES, OCR_CHUNK_SECONDS, STT_CHUNK_SECONDS, chunk_seconds, revisions
from .queue import encode, graph
from .storage import IntegrityError, Storage

ID = r"^[0-9a-f]{32}$"
SHA = r"^[0-9a-f]{64}$"
BATCH_CAPABILITIES = ("ocr", "stt", "tts", "voice_clone")
BATCH_TAG = ["Batch processing"]
INPUT_TYPES = Literal["video/mp4", "video/webm", "audio/wav", "audio/mpeg", "audio/flac",
                      "audio/mp4", "audio/ogg", "image/png", "image/jpeg"]
RequestId = Annotated[str, Header(
    alias="Idempotency-Key", min_length=1, max_length=128,
    description="Use a unique key per submission. Reuse the same key and body to recover the original job ID.",
)]

UPLOAD_THEN_SUBMIT = (
    "Call `POST /v1/uploads` and PUT the file to S3 first. "
    "Reuse the same SHA-256, byte size and content type in `media`. Poll `GET /v1/jobs/{job_id}` with the returned `id`."
)
API_ERRORS = {
    401: {"description": "Tenant bearer is missing or invalid."},
    503: {"description": "Redis, S3, or a required engine revision is unavailable."},
}
JOB_ERRORS = API_ERRORS | {
    409: {"description": "This Idempotency-Key was already used with different input."},
    429: {"description": "The queue or upload rate limit is reached."},
}
JOB_LOOKUP_ERRORS = API_ERRORS | {404: {"description": "Job does not exist or belongs to another tenant."}}
VIDEO_EXAMPLE = {"sha256": "c" * 64, "size": 10485760, "content_type": "video/mp4"}
IMAGE_EXAMPLE = {"sha256": "a" * 64, "size": 26340, "content_type": "image/png"}
AUDIO_EXAMPLE = {"sha256": "b" * 64, "size": 82040, "content_type": "audio/mpeg"}
TTS_EXAMPLES = {
    "preset": {"summary": "Preset Ngọc Huyền",
               "value": {"text": "Xin chào, đây là bài kiểm tra TTS.", "voice": "ngoc-huyen"}},
    "review": {"summary": "Huyền Review (T4)",
               "value": {"text": "Cánh cửa vừa mở, cả căn phòng bỗng tối đen.", "voice": review.SLUG}},
    "clone": {"summary": "Ready cloned voice",
              "value": {"text": "Xin chào, đây là giọng đã tạo.", "voice": "clone-00000000-0000-0000-0000-000000000001"}},
}


class Upload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sha256: str = Field(pattern=SHA, description="Lowercase hexadecimal SHA-256 of the original file bytes.")
    size: int = Field(gt=0, le=MAX_BYTES, description="Exact size in bytes. Images are limited to 16 MiB.")
    content_type: INPUT_TYPES

    @model_validator(mode="after")
    def bound_image(self):
        if self.content_type.startswith("image/") and self.size > 16 * 1024 * 1024:
            raise ValueError("Images must be at most 16 MiB")
        return self


ChunkSeconds = Annotated[int, Field(strict=True, ge=1, le=30, description="Seconds per recognition checkpoint.")]


class Job(BaseModel):
    ocr_chunk_seconds: ChunkSeconds = OCR_CHUNK_SECONDS
    stt_chunk_seconds: ChunkSeconds = STT_CHUNK_SECONDS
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


class Transcription(Recognition):
    stt_chunk_seconds: ChunkSeconds = STT_CHUNK_SECONDS


class OCR(Recognition):
    ocr_chunk_seconds: ChunkSeconds = OCR_CHUNK_SECONDS
    roi: tuple[float, float, float, float] = Field(
        default=(0, 0, 1, 1), description="Normalized [x, y, width, height]. The default covers the full frame.",
    )


class Speech(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    text: str = Field(min_length=1, max_length=1500)
    voice: str | None = Field(
        default=None, max_length=64, description="Preset slug or your tenant's ready clone ID. Defaults to the server preset.",
    )
    priority: int = Field(default=0, ge=0, le=3)


class Capability(BaseModel):
    available: bool
    state: Literal["worker_offline", "disabled", "loading", "cold", "warm"]


class BatchReadiness(BaseModel):
    status: Literal["ok", "degraded", "worker_offline", "queue_unavailable"]
    workers_available: bool
    workers: list[str] = Field(default_factory=list, description="IDs of active batch workers.")
    capabilities: dict[str, Capability]


class MediaUpload(BaseModel):
    method: Literal["PUT"]
    url: str
    headers: dict[str, str] = Field(description="Use the returned headers for the exact original file.")
    expires_in: int


class JobReceipt(BaseModel):
    id: str = Field(pattern=ID, description="Job ID for GET /v1/jobs/{job_id}.")


class StageStatus(BaseModel):
    state: Literal["BLOCKED", "READY", "RUNNING", "RETRY_WAIT", "SUCCEEDED", "FAILED", "CANCELLED"]
    attempts: int | None = None
    error: str | None = None
    retry_at: int | None = None
    checkpoints: int
    chunk_seconds: int | None = None
    pending_reason: Literal["worker_offline", "waiting_scheduler", "waiting_engine"] | None = None


class JobStatus(JobReceipt):
    state: Literal["QUEUED", "RUNNING", "SUCCEEDED", "FAILED", "CANCELLED"]
    deadline_ms: int = Field(description="Unix timestamp in milliseconds.")
    stages: dict[str, StageStatus]
    error: str | None = None
    download: str | None = Field(default=None, description="Signed result URL. Present when the result can be downloaded.")
    expires_in: int | None = None
    subtitles: str | None = None
    warning_count: int | None = None
    warnings: list[dict] | None = None
    text_regions: str | None = Field(default=None, description="Signed OCR coordinates JSON URL when available.")


def media_key(tenant, digest):
    return f"uai/v1/{tenant}/input/{digest}"


def checksum(digest):
    return base64.b64encode(bytes.fromhex(digest)).decode("ascii")


def router(settings, auth):
    api = APIRouter(prefix="/v1")
    bearer = HTTPBearer(auto_error=False, description="Tenant API token for batch processing and job status. "
                        "Also used by legacy playback when authentication is configured.")

    async def tenant_id(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]):
        tenant, _ = auth.identify(credentials)
        if tenant is None:
            raise HTTPException(401, "unauthorized", headers={"WWW-Authenticate": "Bearer"})
        return tenant

    async def no_store(response: Response):
        response.headers["Cache-Control"] = "no-store"

    api.dependencies.append(Depends(no_store))
    Tenant = Annotated[str, Depends(tenant_id)]

    @api.get("/health/ready", tags=["Health"], summary="Check batch worker capabilities",
             description="Check OCR, STT, TTS and voice cloning. Configured engines accept jobs while cold or loading.",
             response_model=BatchReadiness,
             responses={503: {"description": "Batch worker or queue unavailable.", "model": BatchReadiness}})
    async def batch_ready(request: Request):
        try:
            workers = await request.app.state.video_queue.workers()
        except (RedisError, OSError, TimeoutError):
            return JSONResponse({"status": "queue_unavailable", "workers_available": False,
                                 "workers": [], "capabilities": {}}, status_code=503, headers={"Cache-Control": "no-store"})
        configured = {kind for worker in workers.values() for kind in worker.get("configured", ())}
        loading = {kind for worker in workers.values() for kind in worker.get("loading", ())}
        warm = {kind for worker in workers.values() for kind in worker.get("warm", ())}
        capabilities = {}
        for kind in BATCH_CAPABILITIES:
            if not workers:
                state = "worker_offline"
            elif kind not in configured or (kind == "voice_clone" and not settings.voice_clone_enabled):
                state = "disabled"
            elif kind in warm:
                state = "warm"
            elif kind in loading:
                state = "loading"
            else:
                state = "cold"
            capabilities[kind] = {"available": state in {"loading", "warm", "cold"}, "state": state}
        status = "ok" if all(cap["available"] for cap in capabilities.values()) else "degraded"
        return JSONResponse(
            {"status": status if workers else "worker_offline",
             "workers_available": bool(workers), "workers": sorted(owner for owner in workers if owner),
             "capabilities": capabilities},
            status_code=200 if workers else 503, headers={"Cache-Control": "no-store"},
        )

    @api.post("/video/uploads", tags=["Video"], summary="Create a video upload URL",
              response_model=MediaUpload, responses=API_ERRORS | {429: {"description": "Upload rate limit reached."}})
    @api.post("/uploads", tags=BATCH_TAG, summary="Create a media upload URL", response_model=MediaUpload,
              description="Send file metadata here. Then PUT the original binary file directly to the returned S3 URL "
                          "with the returned headers and no API bearer. A 412 from S3 means that digest already exists. "
                          "Submit the job with the same metadata after upload.",
              responses=API_ERRORS | {429: {"description": "Upload rate limit reached."}})
    async def upload(body: Annotated[Upload, Body(openapi_examples={
        "video": {"summary": "Video OCR · 20 giây mỗi đoạn, 5 hình/giây",
                  "value": {"media": VIDEO_EXAMPLE, "ocr_chunk_seconds": 20}},
        "image": {"summary": "Example image metadata", "value": IMAGE_EXAMPLE},
        "audio": {"summary": "Example audio metadata", "value": AUDIO_EXAMPLE},
    })], request: Request, tenant: Tenant):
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

    @api.post("/ocr", tags=BATCH_TAG, status_code=202, summary="Recognize text in an image or video",
              description=UPLOAD_THEN_SUBMIT + (
                  "\n\nVideo OCR lấy 5 hình/giây. `ocr_chunk_seconds` mặc định 20 giây, không áp dụng cho ảnh. "
                  "Chọn số nguyên từ 1 đến 30 khi tạo job. Xem `chunk_seconds` trong từng stage khi lấy trạng thái."
              ), response_model=JobReceipt, responses=JOB_ERRORS)
    async def submit_ocr(body: Annotated[OCR, Body(openapi_examples={
        "video": {"summary": "Video OCR · 20 giây mỗi đoạn, 5 hình/giây",
                  "value": {"media": VIDEO_EXAMPLE, "ocr_chunk_seconds": 20}},
        "image": {"summary": "PNG image", "value": {"media": IMAGE_EXAMPLE}},
    })], request: Request, tenant: Tenant, idem: RequestId):
        try:
            job = Job(**body.model_dump(), source_mode="ocr")
        except ValueError:
            raise HTTPException(422, "invalid_ocr_input") from None
        return await submit(job, request, tenant, idem)

    @api.post("/stt", tags=BATCH_TAG, status_code=202, summary="Transcribe audio or video",
              description=UPLOAD_THEN_SUBMIT + (
                  "\n\n`stt_chunk_seconds` mặc định 10 giây cho transcript. "
                  "Chọn số nguyên từ 1 đến 30 khi tạo job. Xem `chunk_seconds` trong từng stage khi lấy trạng thái."
              ), response_model=JobReceipt, responses=JOB_ERRORS)
    async def submit_stt(body: Annotated[Transcription, Body(openapi_examples={
        "audio": {"summary": "Vietnamese MP3", "value": {"media": AUDIO_EXAMPLE, "source_language": "vi", "stt_chunk_seconds": 10}},
    })], request: Request, tenant: Tenant, idem: RequestId):
        try:
            job = Job(**body.model_dump(), source_mode="stt")
        except ValueError:
            raise HTTPException(422, "invalid_stt_input") from None
        return await submit(job, request, tenant, idem)

    @api.post("/tts", tags=BATCH_TAG, status_code=202, summary="Generate an MP3 with a preset or cloned voice",
              description="Submit text as JSON. List voices using `GET /v1/voices`. "
                          "Poll `GET /v1/jobs/{job_id}` with the returned ID and open `download` when ready. "
                          "Replace the placeholder clone ID with one whose status is `ready`.",
              response_model=JobReceipt, responses=JOB_ERRORS)
    async def submit_tts(body: Annotated[Speech, Body(openapi_examples=TTS_EXAMPLES)],
                         request: Request, tenant: Tenant, idem: RequestId):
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
        spec["tts_options"] = tts_options(spec["voice"])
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

    def tts_options(voice):
        pitch = 1.0 if voice["id"] == review.SLUG else settings.pitch
        return {"pitch": pitch, "encoder_revision": settings.encoder_revision}

    @api.post("/video/jobs", tags=["Video"], status_code=202, summary="Submit a video processing job",
              description=UPLOAD_THEN_SUBMIT + (
                  "\n\n`ocr_chunk_seconds` mặc định 20 giây. `stt_chunk_seconds` mặc định 10 giây. "
                  "Chọn số nguyên từ 1 đến 30 khi tạo job. Xem `chunk_seconds` trong từng stage khi lấy trạng thái."
              ), response_model=JobReceipt, responses=JOB_ERRORS)
    async def submit(body: Annotated[Job, Body(openapi_examples={
        "hybrid": {"summary": "OCR 20 giây và STT 10 giây",
                   "value": {"media": VIDEO_EXAMPLE, "source_mode": "hybrid",
                             "ocr_chunk_seconds": 20, "stt_chunk_seconds": 10}},
    })], request: Request, tenant: Tenant, idem: RequestId):
        state = request.app.state
        spec = body.model_dump(mode="json")
        # Preserve replay of pre-upgrade requests while persisting the effective sizes.
        identity = spec.copy()
        for field in ("ocr_chunk_seconds", "stt_chunk_seconds"):
            if spec[field] == Job.model_fields[field].default:
                identity.pop(field)
        digest = hashlib.sha256(encode(identity).encode()).hexdigest()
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
                spec["tts_options"] = tts_options(spec["voice"])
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

    @api.get("/video/jobs/{job_id}", tags=["Video"], summary="Read video job progress",
             response_model=JobStatus, response_model_exclude_unset=True, responses=JOB_LOOKUP_ERRORS)
    @api.get("/jobs/{job_id}", tags=BATCH_TAG, summary="Read job progress and signed results",
             description="Poll until `SUCCEEDED`, `FAILED`, or `CANCELLED`. Open `download` for MP3, JSON or video. "
                         "When present, `text_regions` contains OCR timestamps and coordinates. Request job status again "
                         "for a fresh signed URL if the previous URL expires.",
             response_model=JobStatus, response_model_exclude_unset=True, responses=JOB_LOOKUP_ERRORS)
    async def status(job_id: JobId, request: Request, tenant: Tenant):
        state = request.app.state
        job, stages, voice_valid = await read(state, job_id, tenant)
        try:
            workers = await state.video_queue.workers()
        except RedisError:
            raise HTTPException(503, "queue_unavailable") from None
        result = {"id": job_id, "state": job["state"], "error": job.get("error"),
                  "deadline_ms": job["deadline"], "stages": {}}
        configured = {kind for worker in workers.values() for kind in worker.get("configured", ())}
        for kind, stage in stages.items():
            detail = {name: stage[name] for name in ("state", "attempts", "error", "retry_at") if name in stage}
            detail["checkpoints"] = len(stage.get("checkpoints", {}))
            if kind in ("ocr", "stt") and not job["spec"]["media"]["content_type"].startswith("image/"):
                detail["chunk_seconds"] = chunk_seconds(job["spec"], kind)
            if stage["state"] == "READY":
                reason = "worker_offline"
                if workers:
                    reason = "waiting_scheduler" if kind in configured else "waiting_engine"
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
                if output.get("warnings"):
                    result["warnings"] = output["warnings"]
                    result["warning_count"] = len(output["warnings"])
                if text_regions:
                    result["text_regions"] = text_regions
            else:
                result["error"] = "voice_changed"
        elif job["state"] == "SUCCEEDED":
            result["error"] = "voice_changed"
        return result

    transition_errors = JOB_LOOKUP_ERRORS | {409: {"description": "Job cannot make this transition."}}

    @api.post("/jobs/{job_id}/cancel", tags=BATCH_TAG, status_code=202, summary="Cancel a batch job",
              response_model=JobReceipt, responses=transition_errors)
    @api.post("/jobs/{job_id}/retry", tags=BATCH_TAG, status_code=202, summary="Retry a failed batch job",
              response_model=JobReceipt, responses=transition_errors)
    @api.post("/video/jobs/{job_id}/cancel", tags=["Video"], status_code=202, summary="Cancel a video job",
              response_model=JobReceipt, responses=transition_errors)
    @api.post("/video/jobs/{job_id}/retry", tags=["Video"], status_code=202, summary="Retry a failed video job",
              response_model=JobReceipt, responses=transition_errors)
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
        if voice == review.SLUG:
            if not settings.review_enabled or not review.available(await state.video_queue.workers()):
                raise HTTPException(422, "voice_unavailable")
            return {"id": review.SLUG, "model": review.SHA256}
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
