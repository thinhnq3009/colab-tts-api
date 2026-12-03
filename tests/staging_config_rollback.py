"""Exercise dispatcher config rollback on the EC2 staging stack only."""

import json
import os
import secrets
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


STAGE = Path("/etc/tts/staging")
COMPOSE = ["docker", "compose", "--env-file", str(STAGE / "compose.env")]


def compose(*args, config=STAGE, capture_output=False):
    return subprocess.run(
        [*COMPOSE, *args], cwd="/opt/tts/staging", env={**os.environ, "TTS_CONFIG_DIR": str(config)},
        check=True, text=True, capture_output=capture_output,
    ).stdout


def request(path, key=None):
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    request = urllib.request.Request("http://127.0.0.1:18080" + path, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=2) as answer:
            return answer.status, answer.read(1024)
    except urllib.error.HTTPError as error:
        return error.code, error.read(1024)


def wait_ready():
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        try:
            status, body = request("/health/ready")
            if status == 200:
                assert json.loads(body) == {"status": "ok", "workers_available": False}
                return
        except OSError:
            pass
        time.sleep(0.2)
    raise RuntimeError("Staging dispatcher did not become ready")


def main():
    wait_ready()
    redis_id = compose("ps", "-q", "redis", capture_output=True).strip()
    assert redis_id
    env = (STAGE / "dispatcher.env").read_text()
    assert "\nREDIS_NAMESPACE=tts:staging\n" in env and "\nS3_BUCKET=thinhnq-tts-audio-012158585998\n" in env
    original, = [line for line in env.splitlines() if line.startswith("TTS_API_KEY=")]
    original_key = original.removeprefix("TTS_API_KEY=")
    temporary_key = secrets.token_hex(32)
    with tempfile.TemporaryDirectory(prefix="tts-staging-rollback-", dir=STAGE) as directory:
        config = Path(directory)
        temporary_env = config / "dispatcher.env"
        temporary_env.write_text(env.replace(original + "\n", "TTS_API_KEY=" + temporary_key + "\n"))
        temporary_env.chmod(0o600)
        shutil.copyfile(STAGE / "redis-ca.pem", config / "redis-ca.pem")
        try:
            compose("up", "-d", "--no-deps", "--force-recreate", "dispatcher", config=config)
            wait_ready()
            assert request("/api/tts", original_key)[0] == 401
            assert request("/api/tts", temporary_key)[0] == 400
        finally:
            compose("up", "-d", "--no-deps", "--force-recreate", "dispatcher")
            wait_ready()
    assert request("/api/tts", original_key)[0] == 400
    assert request("/api/tts", temporary_key)[0] == 401
    assert compose("ps", "-q", "redis", capture_output=True).strip() == redis_id
    print(json.dumps({"temporary_bearer_active": True, "original_config_restored": True,
                      "temporary_bearer_invalidated": True, "same_redis_container": True}))


if __name__ == "__main__":
    main()
