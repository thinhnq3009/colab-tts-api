import asyncio
import json
import logging
import os
import signal
import sys
import tempfile
import time
from enum import StrEnum

from .queue import encode

LOG = logging.getLogger(__name__)


class ModelError(RuntimeError):
    def __init__(self, code, *, pid=None):
        super().__init__(code)
        self.pid = pid


class RequestError(ModelError):
    """The child replied completely and can accept another request."""

    def __init__(self, code, retry, *, pid):
        super().__init__(code, pid=pid)
        self.retry = retry


class State(StrEnum):
    CACHED = "CACHED"
    LOADING = "LOADING"
    READY = "READY"
    RUNNING = "RUNNING"
    IDLE = "IDLE"
    EVICTED = "EVICTED"


class Model:
    def __init__(self, kind, revision, *, load_timeout=900, inference_timeout=180):
        self.kind, self.revision = kind, revision
        self.load_timeout, self.inference_timeout = load_timeout, inference_timeout
        self.process = None
        self.temp = None
        self.state = State.CACHED
        self.evictions = 0
        self.loading_seconds = 0.0
        self.loaded_at = 0.0

    def replica(self):
        return Model(self.kind, self.revision, load_timeout=self.load_timeout,
                     inference_timeout=self.inference_timeout)

    async def receive(self):
        line = await self.process.stdout.readline()
        if not line:
            raise ModelError("engine_disconnected", pid=self.process.pid)
        result = json.loads(line)
        if "error" in result:
            fatal = result.get("fatal") is not False
            LOG.warning("model_error engine=%s pid=%s code=%s fatal=%s exception=%s location=%s",
                        self.kind, self.process.pid, result["error"], fatal,
                        result.get("exception", "unknown"), result.get("location", "unknown"))
            if not fatal:
                raise RequestError(result["error"], result.get("retry") is True, pid=self.process.pid)
            raise ModelError(result["error"], pid=self.process.pid)
        return result

    async def load(self):
        if self.process is not None and self.process.returncode is None:
            return
        if self.process is not None:
            await self.close()
        started = time.monotonic()
        self.state = State.LOADING
        self.temp = tempfile.TemporaryDirectory(prefix=f"uai-{self.kind}-")
        python = os.getenv(f"UAI_{self.kind.upper()}_PYTHON", sys.executable)
        env = os.environ.copy()
        # Model processes do not use storage, Redis or translation.
        for key in list(env):
            if key.startswith(("AWS_", "REDIS_", "S3_", "UAI_TRANSLATION_")):
                del env[key]
            elif self.kind != "tts" and key.startswith("TTS_"):
                del env[key]
        if self.kind == "tts":
            env["REDIS_URL"], env["S3_BUCKET"] = "redis://localhost", "unused"
        try:
            async with asyncio.timeout(self.load_timeout):
                self.process = await asyncio.create_subprocess_exec(
                    python, "-m", "universal.engine_child", self.kind, self.revision, self.temp.name,
                    env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL, limit=4 * 1024 * 1024, start_new_session=os.name == "posix",
                )
                if not (await self.receive()).get("ready"):
                    raise ModelError("model_not_ready")
            self.state = State.READY
            self.loaded_at = time.monotonic()
            elapsed = self.loaded_at - started
            self.loading_seconds += elapsed
            LOG.info("model_ready engine=%s seconds=%.3f", self.kind, elapsed)
        except BaseException:
            await self.close()
            raise

    async def run(self, request, *, timeout=None):
        await self.load()
        self.state = State.RUNNING
        started = time.monotonic()
        try:
            async with asyncio.timeout(self.inference_timeout if timeout is None else timeout):
                self.process.stdin.write((encode(request) + "\n").encode())
                await self.process.stdin.drain()
                result = (await self.receive())["result"]
            self.state = State.IDLE
            LOG.info("model_inference engine=%s batch=%d seconds=%.3f", self.kind,
                     len(request.get("paths", request.get("cues", []))), time.monotonic() - started)
            return result
        except RequestError:
            self.state = State.IDLE
            raise
        except BaseException:
            await self.close()
            raise

    async def close(self):
        if self.process is not None:
            if self.process.returncode is None:
                try:
                    if os.name == "posix":
                        os.killpg(self.process.pid, signal.SIGKILL)
                    else:
                        self.process.kill()
                except ProcessLookupError:
                    pass
            await self.process.communicate()
            self.process = None
            self.evictions += 1
            LOG.info("model_evicted engine=%s count=%d", self.kind, self.evictions)
        if self.temp is not None:
            self.temp.cleanup()
            self.temp = None
        self.state = State.EVICTED
