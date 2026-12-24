import asyncio
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import RedisError

from shared.queue import Queue
from shared.voice_registry import VoiceRegistry
from shared.voices import CLONE_ID, CLONE_PREFIX, LEGACY_PRESETS, PRESETS, VoiceRef, clone_playback_namespace

from .config import Settings
from .contract import cache_digest, playback_parameters
from .signing import S3Signer, SigningUnavailable
from .voice_routes import VoiceAuth, voice_routes
from .voice_storage import VoiceStorage
from .waiters import Notifications


bearer = HTTPBearer(
    auto_error=False,
    description=(
        "Tenant API token for batch processing and job status. "
        "Also used by legacy playback when authentication is configured."
    ),
)
BATCH_DOCS = """Batch API cho OCR, STT, TTS và tạo giọng clone.

1. **Kiểm tra Colab** bằng `GET /v1/health/ready`. Engine `cold` sẽ nạp model khi nhận việc.
2. Bấm **Authorize** và nhập token tenant vào **HTTPBearer**. Nhập token admin cùng tenant vào **VoiceAdmin**
   nếu cần tạo, kiểm tra hoặc xóa giọng clone. Dán giá trị token, Swagger sẽ thêm tiền tố `Bearer`.
3. **TTS** dùng `POST /v1/tts`. **OCR/STT** gọi `POST /v1/uploads`, tải file gốc lên URL S3
   rồi gửi metadata đó vào `POST /v1/ocr` hoặc `POST /v1/stt`.
4. **Clone giọng** gọi `POST /v1/voices/clone`, upload mẫu qua form S3 rồi gọi `/complete`.
   Khi giọng hiện `ready`, dùng ID đó trong trường `voice` của TTS.
5. Gửi một `Idempotency-Key` mới cho mỗi nội dung mới. Với job xử lý, lấy `id` từ phản hồi
   `202` và gọi `GET /v1/jobs/{job_id}` đến khi nhận được kết quả.

Dùng curl hoặc Postman cho bước upload trực tiếp lên S3. Các request còn lại có thể chạy trong Swagger
qua **Try it out**. Kết quả job có URL tải ký sẵn trong trường `download`.

Các endpoint trong nhóm **Legacy playback (deprecated)** dành cho client cũ. Với Colab Batch,
dùng `POST /v1/tts`, `GET /v1/health/ready` và các route `/v1/voices`.
"""
LEGACY_TAG = ["Legacy playback (deprecated)"]
PLAYBACK_RESPONSES = {
    302: {
        "description": "Issue a fresh S3 GET URL after a successful upload or cache hit.",
        "headers": {
            "Location": {"schema": {"type": "string", "format": "uri"}},
            "Cache-Control": {"schema": {"type": "string", "example": "no-store"}},
            "X-Request-Id": {"schema": {"type": "string"}},
            "X-TTS-Cache": {"schema": {"type": "string", "enum": ["MISS", "HIT"]}},
        },
    },
    400: {"description": "Missing or whitespace-only text.", "content": {"text/plain": {}}},
    401: {"description": "Invalid or missing API key."},
    404: {"description": "The reserved clone slug is invalid, unavailable to this tenant, deleted, or disabled."},
    413: {"description": "Query exceeds the configured byte limit."},
    429: {
        "description": "Queue or HTTP waiter limit reached.",
        "headers": {"Retry-After": {"schema": {"type": "integer"}}},
    },
    500: {"description": "Synthesis failed."},
    503: {"description": "Voice, worker, Redis, or signing unavailable."},
    504: {"description": "Playback deadline expired."},
}
PLAYBACK_PARAMETERS = [
    {
        "name": "text",
        "in": "query",
        "required": True,
        "schema": {"type": "string"},
        "description": "Trimmed and capped at 1,500 UTF-16 units.",
    },
    {
        "name": "rate",
        "in": "query",
        "schema": {"type": "string"},
        "description": "JavaScript Number, default 1, clamped to 0.5–1.5.",
    },
    {
        "name": "v",
        "in": "query",
        "schema": {"type": "string"},
        "description": "Voice slug from GET /api/tts/voices or a legacy alias. Reserved clone slugs require a ready voice.",
    },
    {
        "name": "hype",
        "in": "query",
        "schema": {"type": "string"},
        "description": "Use exactly 1 to apply +40% gain.",
    },
]


async def _disconnect(request: Request) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        continue


def create_app(
    settings: Settings | None = None,
    *,
    redis_client: Redis | None = None,
    signer: Callable[[str], Awaitable[str]] | None = None,
    voice_storage: VoiceStorage | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    voice_auth = VoiceAuth(settings)
    voice_compat = settings.voice_compatibility

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with AsyncExitStack() as stack:
            redis = redis_client
            if redis is None:
                redis = Redis.from_url(
                    settings.redis_url,
                    decode_responses=True,
                    max_connections=settings.redis_max_connections,
                    socket_connect_timeout=settings.redis_socket_timeout_ms / 1_000,
                    socket_timeout=settings.redis_socket_timeout_ms / 1_000,
                    retry=Retry(NoBackoff(), 0),
                )
                stack.push_async_callback(redis.aclose)
            app.state.queue = Queue(redis, settings.namespace)
            if signer is None:
                s3_signer = await asyncio.to_thread(S3Signer, settings)
                stack.push_async_callback(s3_signer.close)
                app.state.sign = s3_signer
            else:
                app.state.sign = signer
            notifications = Notifications(
                app.state.queue, redis, settings.reconcile_ms, settings.subscriber_reconnect_ms
            )
            app.state.notifications = notifications
            app.state.waiters = 0
            app.state.cache_lookups = 0
            notifications.start()
            stack.push_async_callback(notifications.close)
            if settings.voice_clone_enabled:
                app.state.voice_registry = VoiceRegistry(redis, settings.namespace)
                app.state.clone_queue = Queue(redis, clone_playback_namespace(settings.namespace, voice_compat))
                clone_notifications = Notifications(
                    app.state.clone_queue, redis, settings.reconcile_ms, settings.subscriber_reconnect_ms,
                )
                app.state.clone_notifications = clone_notifications
                clone_notifications.start()
                stack.push_async_callback(clone_notifications.close)
                if voice_storage is None:
                    metadata_s3 = await asyncio.to_thread(S3Signer, settings, metadata=True)
                    stack.push_async_callback(metadata_s3.close)
                    app.state.voice_storage = VoiceStorage(metadata_s3)
                else:
                    app.state.voice_storage = voice_storage
            if settings.universal_video_enabled:
                from universal.config import dispatcher_credentials
                from universal.queue import Queue as VideoQueue

                video_s3 = await asyncio.to_thread(
                    S3Signer, settings, metadata=True, credentials=dispatcher_credentials(),
                )
                stack.push_async_callback(video_s3.close)
                app.state.video_s3 = video_s3
                app.state.video_queue = VideoQueue(redis)
            yield

    app = FastAPI(
        title="Universal AI Worker API" if settings.universal_video_enabled else "Distributed TTS Dispatcher",
        version="1.0.0",
        description=BATCH_DOCS if settings.universal_video_enabled else
        "Synchronous HTTP playback backed by Redis and direct S3 media download.",
        openapi_tags=[
            {"name": "Health", "description": "Worker and API readiness."},
            {"name": "Batch processing", "description": "OCR, STT, TTS and asynchronous job results."},
            {"name": "Voice cloning", "description": "Voice catalog and tenant admin enrollment."},
            {"name": "Video", "description": "Multi-stage video transcription, translation and dubbing."},
            {"name": LEGACY_TAG[0], "description": "Existing live clients only. New batch clients should use /v1."},
        ] if settings.universal_video_enabled else None,
        swagger_ui_parameters={"docExpansion": "list", "filter": True, "persistAuthorization": False},
        lifespan=lifespan,
    )
    if settings.universal_video_enabled:
        from universal.api import router as video_routes

        app.include_router(video_routes(settings, voice_auth))
    if settings.cors_origins:
        methods = ["GET", "HEAD"]
        cors_headers = ["Authorization", "Range"]
        if settings.voice_clone_enabled:
            methods.extend(("POST", "DELETE"))
            cors_headers.extend(("Content-Type", "Idempotency-Key"))
        elif settings.universal_video_enabled:
            methods.append("POST")
            cors_headers.extend(("Content-Type", "Idempotency-Key"))
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=methods,
            allow_headers=cors_headers,
            expose_headers=["X-Request-Id", "X-TTS-Cache", "Retry-After"],
        )

    @app.get("/health/live", tags=["Health"])
    async def live():
        return {"status": "ok"}

    @app.get("/api/tts/voices", tags=LEGACY_TAG, deprecated=True,
             summary="List voices for legacy playback",
             description="For batch clients, use `GET /v1/voices`.")
    async def list_voices(
        request: Request,
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ):
        voices = [{"name": name, "slug": slug} for slug, name in PRESETS.items()
                  if slug in settings.enabled_voices]
        for alias in sorted(settings.enabled_voices - PRESETS.keys()):
            preset = LEGACY_PRESETS.get(alias)
            if preset not in settings.enabled_voices:
                voices.append({"name": PRESETS.get(preset, alias), "slug": alias})
        if settings.universal_video_enabled and request.url.path.endswith("/v1/voices"):
            from universal import review
            try:
                workers = await request.app.state.video_queue.workers()
                for slug, info in review.VOICES.items():
                    if settings.allows_batch_voice(slug) and review.available(workers, slug):
                        voices.append({"name": info["name"], "slug": slug})
            except (RedisError, OSError, TimeoutError):
                pass  # Built-in presets remain available when worker status is unknown.
        if not settings.voice_clone_enabled:
            return {"default": settings.default_voice, "voices": voices}
        tenant, _ = voice_auth.identify(credentials)
        if tenant is not None:
            try:
                voices.extend(await request.app.state.voice_registry.list_ready(tenant, voice_compat))
            except (RedisError, OSError, TimeoutError):
                return JSONResponse({"error": "Voice registry unavailable"}, status_code=503,
                                    headers={"Cache-Control": "no-store"})
        return JSONResponse({"default": settings.default_voice, "voices": voices},
                            headers={"Cache-Control": "no-store", "Vary": "Authorization"})

    app.include_router(voice_routes(settings, voice_auth))
    if settings.universal_video_enabled:
        app.add_api_route("/v1/voices", list_voices, methods=["GET"], tags=["Voice cloning"],
                          summary="List presets and ready cloned voices",
                          description="Use the tenant bearer to include ready clones from that tenant. "
                                      "Use a voice's slug in the `voice` field of `POST /v1/tts`.")
        app.include_router(voice_routes(settings, voice_auth, prefix="/v1/voices"))

    @app.get("/health/ready", tags=LEGACY_TAG, deprecated=True, summary="Check live playback readiness",
             description="Reports readiness for the synchronous playback queue. "
                         "For Colab Batch, use `GET /v1/health/ready`.",
             responses={503: {"description": "Redis unavailable."}})
    async def ready(request: Request):
        try:
            async with asyncio.timeout(settings.redis_socket_timeout_ms / 1_000):
                available = await request.app.state.queue.available()
        except (RedisError, OSError, TimeoutError):
            return JSONResponse({"status": "unavailable", "workers_available": False}, status_code=503)
        return {"status": "ok", "workers_available": available}

    playback_schema = {"parameters": PLAYBACK_PARAMETERS}
    if not voice_auth.playback_required:
        playback_schema["security"] = [{}]

    @app.get(
        "/api/tts",
        tags=LEGACY_TAG,
        deprecated=True,
        description="Synchronous playback using the live worker queue. For Colab Batch use "
                    "`POST /v1/tts` and poll `GET /v1/jobs/{job_id}` for the MP3.",
        status_code=302,
        response_class=RedirectResponse,
        responses=PLAYBACK_RESPONSES,
        summary="Wait for speech and redirect to a private S3 object",
        openapi_extra=playback_schema,
    )
    async def playback(
        request: Request,
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ):
        headers = {"Cache-Control": "no-store", "X-Request-Id": uuid4().hex}

        def error(code: int, message: str, extra_headers: dict | None = None) -> JSONResponse:
            return JSONResponse({"error": message}, status_code=code, headers={**headers, **(extra_headers or {})})

        def busy() -> JSONResponse:
            return error(429, "TTS busy", {"Retry-After": str(settings.retry_after_seconds)})

        tenant, _ = voice_auth.identify(credentials)
        if voice_auth.playback_required and tenant is None:
            return error(401, "Unauthorized", {"WWW-Authenticate": "Bearer"})
        query = request.scope["query_string"]
        if len(query) > settings.max_query_bytes:
            return error(413, "Query too large")
        payload = playback_parameters(query, settings)
        if not payload["text"]:
            return PlainTextResponse("Thiếu text", status_code=400, headers=headers)
        voice_id = payload["voice"]
        is_clone = voice_id.startswith(CLONE_PREFIX)
        if is_clone and (not settings.voice_clone_enabled or tenant is None or not CLONE_ID.fullmatch(voice_id)):
            return error(404, "Voice not found")
        if not is_clone and voice_id not in settings.enabled_voices:
            return error(503, "Voice unavailable")

        state = request.app.state
        deadline = asyncio.get_running_loop().time() + settings.timeout_ms / 1_000
        voice_ref: VoiceRef | None = None

        async def check_voice() -> VoiceRef | JSONResponse:
            record = await state.voice_registry.get(tenant, voice_id)
            if not record or record["status"] == "deleted":
                return error(404, "Voice not found")
            if record["status"] != "ready" or record["compatibility"] != voice_compat:
                pending = record["status"] in {"upload_pending", "queued", "cloning"}
                return error(503, "Voice unavailable",
                             {"Retry-After": str(settings.retry_after_seconds)} if pending else None)
            return VoiceRef.from_record(tenant, record)

        async def redirect(key: str, cache: str) -> Response:
            if not key or (settings.voice_clone_enabled and key.startswith(settings.voice_storage_prefix + "/")):
                raise SigningUnavailable()
            invalid = await recheck_voice()
            if invalid is not None:
                return invalid
            url = await state.sign(key)
            invalid = await recheck_voice()
            if invalid is not None:
                return invalid
            return RedirectResponse(url, status_code=302, headers={**headers, "X-TTS-Cache": cache})

        async def recheck_voice() -> JSONResponse | None:
            if voice_ref is not None:
                current = await check_voice()
                if isinstance(current, JSONResponse):
                    return current
                if current != voice_ref:
                    return error(503, "Voice unavailable")
            return None

        async def dispatch() -> Response:
            nonlocal voice_ref
            queue = state.queue
            completion = state.notifications
            if is_clone:
                resolved = await check_voice()
                if isinstance(resolved, JSONResponse):
                    return resolved
                voice_ref = resolved
                payload.update(voice_ref.playback_fields())
                queue = state.clone_queue
                completion = state.clone_notifications
            partition = settings.namespace
            if tenant is not None and tenant != settings.voice_tenant:
                partition = f"{partition}:{tenant}"
            digest = cache_digest(partition, payload)
            if state.waiters >= min(settings.max_waiters, settings.max_tenant_waiters):
                if state.cache_lookups >= settings.signing_concurrency:
                    return busy()
                state.cache_lookups += 1
                try:
                    cached = await queue.cached(digest)
                    if asyncio.current_task().cancelling():
                        raise asyncio.CancelledError
                    if cached:
                        return await redirect(cached, "HIT")
                    return busy()
                finally:
                    state.cache_lookups -= 1

            state.waiters += 1
            try:
                remaining_ms = max(1, int((deadline - asyncio.get_running_loop().time()) * 1_000))
                kind, value = await queue.submit(digest, payload, remaining_ms, settings.queue_cap)
                if asyncio.current_task().cancelling():
                    raise asyncio.CancelledError
                if kind == "hit":
                    return await redirect(value, "HIT")
                if kind == "full":
                    return busy()
                if kind == "offline":
                    return error(503, "Workers unavailable")
                if kind not in {"queued", "joined"}:
                    return error(503, "TTS unavailable")

                result = await completion.wait(value)
                terminal = result.get("state")
                if terminal == "succeeded":
                    return await redirect(result.get("object_key", ""), "MISS")
                invalid = await recheck_voice()
                if invalid is not None:
                    return invalid
                if terminal == "expired":
                    return error(504, "TTS deadline expired")
                if terminal == "failed":
                    return error(500, "TTS failed")
                return error(503, "TTS unavailable")
            finally:
                state.waiters -= 1

        operation = asyncio.create_task(dispatch())
        disconnected = asyncio.create_task(_disconnect(request))
        try:
            async with asyncio.timeout_at(deadline):
                completed, _ = await asyncio.wait((operation, disconnected), return_when=asyncio.FIRST_COMPLETED)
                if operation in completed:
                    return operation.result()
                return Response(status_code=499, headers=headers)
        except TimeoutError:
            return error(504, "TTS deadline expired")
        except (RedisError, OSError, SigningUnavailable):
            return error(503, "TTS unavailable")
        finally:
            operation.cancel()
            disconnected.cancel()
            await asyncio.gather(operation, disconnected, return_exceptions=True)

    return app
