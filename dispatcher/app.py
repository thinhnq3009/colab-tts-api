import asyncio
import secrets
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
from shared.voices import LEGACY_PRESETS, PRESETS

from .config import Settings
from .contract import cache_digest, playback_parameters
from .signing import S3Signer, SigningUnavailable
from .waiters import Notifications


bearer = HTTPBearer(
    auto_error=False,
    description=(
        "Required when TTS_API_KEY is configured. A trusted same-origin proxy can "
        "authenticate the browser separately and inject this header upstream."
    ),
)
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
        "description": "Voice slug from GET /api/tts/voices or a legacy alias. Defaults to server voice.",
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
) -> FastAPI:
    settings = settings or Settings.from_env()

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
            yield

    app = FastAPI(
        title="Distributed TTS Dispatcher",
        version="1.0.0",
        description="Synchronous HTTP playback backed by Redis and direct S3 media download.",
        lifespan=lifespan,
    )
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["GET", "HEAD"],
            allow_headers=["Authorization", "Range"],
            expose_headers=["X-Request-Id", "X-TTS-Cache", "Retry-After"],
        )

    @app.get("/health/live")
    async def live():
        return {"status": "ok"}

    @app.get("/api/tts/voices", summary="List enabled voice slugs for playback")
    async def list_voices():
        voices = [{"name": name, "slug": slug} for slug, name in PRESETS.items()
                  if slug in settings.enabled_voices]
        for alias in sorted(settings.enabled_voices - PRESETS.keys()):
            preset = LEGACY_PRESETS.get(alias)
            if preset not in settings.enabled_voices:
                voices.append({"name": PRESETS.get(preset, alias), "slug": alias})
        return {"default": settings.default_voice, "voices": voices}

    @app.get("/health/ready", responses={503: {"description": "Redis unavailable."}})
    async def ready(request: Request):
        try:
            async with asyncio.timeout(settings.redis_socket_timeout_ms / 1_000):
                available = await request.app.state.queue.available()
        except (RedisError, OSError, TimeoutError):
            return JSONResponse({"status": "unavailable", "workers_available": False}, status_code=503)
        return {"status": "ok", "workers_available": available}

    playback_schema = {"parameters": PLAYBACK_PARAMETERS}
    if not settings.api_key:
        playback_schema["security"] = [{}]

    @app.get(
        "/api/tts",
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

        if settings.api_key and (
            credentials is None
            or not secrets.compare_digest(credentials.credentials.encode("utf-8"), settings.api_key.encode("utf-8"))
        ):
            return error(401, "Unauthorized", {"WWW-Authenticate": "Bearer"})
        query = request.scope["query_string"]
        if len(query) > settings.max_query_bytes:
            return error(413, "Query too large")
        payload = playback_parameters(query, settings)
        if not payload["text"]:
            return PlainTextResponse("Thiếu text", status_code=400, headers=headers)
        if payload["voice"] not in settings.enabled_voices:
            return error(503, "Voice unavailable")

        state = request.app.state
        digest = cache_digest(settings.namespace, payload)
        deadline = asyncio.get_running_loop().time() + settings.timeout_ms / 1_000

        async def redirect(key: str, cache: str) -> RedirectResponse:
            if not key:
                raise SigningUnavailable()
            url = await state.sign(key)
            return RedirectResponse(url, status_code=302, headers={**headers, "X-TTS-Cache": cache})

        async def dispatch() -> Response:
            if state.waiters >= min(settings.max_waiters, settings.max_tenant_waiters):
                if state.cache_lookups >= settings.signing_concurrency:
                    return busy()
                state.cache_lookups += 1
                try:
                    cached = await state.queue.cached(digest)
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
                kind, value = await state.queue.submit(digest, payload, remaining_ms, settings.queue_cap)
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

                result = await state.notifications.wait(value)
                terminal = result.get("state")
                if terminal == "succeeded":
                    return await redirect(result.get("object_key", ""), "MISS")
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
