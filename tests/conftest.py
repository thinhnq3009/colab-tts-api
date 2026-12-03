import os
import shutil
import socket
import subprocess
import time
from contextlib import contextmanager

import pytest
from redis import Redis
from redis.exceptions import RedisError


@pytest.fixture(scope="session")
def redis_executable():
    executable = os.environ.get("REDIS_SERVER") or shutil.which("redis-server")
    if executable is None:
        pytest.skip("Install redis-server or set REDIS_SERVER to run Redis integration tests")
    return executable


def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


@contextmanager
def local_redis(executable, directory, port, *, aof=False):
    """Run a private Redis test process with optional durable local data."""
    password = "local-redis-test-only"
    url = f"redis://:{password}@127.0.0.1:{port}/0"
    command = [
        executable, "--bind", "127.0.0.1", "--port", str(port),
        "--requirepass", password, "--save", "", "--appendonly", "yes" if aof else "no",
    ]
    if aof:
        command.extend(["--appendfsync", "always"])
    log_path = directory / "redis.log"
    with log_path.open("wb") as log:
        process = subprocess.Popen(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT)
        try:
            with Redis.from_url(url, socket_connect_timeout=0.1, socket_timeout=0.1) as client:
                deadline = time.monotonic() + 10
                while process.poll() is None and time.monotonic() < deadline:
                    try:
                        if client.ping():
                            break
                    except RedisError:
                        time.sleep(0.025)
                else:
                    pytest.fail(f"Local redis-server failed to start:\n{log_path.read_text(errors='replace')}")
            yield url, process
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


@pytest.fixture(scope="session")
def redis_url(redis_executable, tmp_path_factory):
    with local_redis(redis_executable, tmp_path_factory.mktemp("redis"), free_port()) as (url, _):
        yield url
