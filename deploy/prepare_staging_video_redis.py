"""Generate ACL and worker-env candidates from an existing staging Redis config."""
import argparse
import hashlib
import os
import re
import secrets
from pathlib import Path
from urllib.parse import urlsplit

from init_runtime import CONNECTION_COMMANDS, VIDEO_COMMANDS, batch_enrollment_selector


def read_env(path):
    return dict(line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#"))


def write_private(path, content):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(content)


def commands(raw):
    return " ".join("+" + command for command in raw.split())


def prepare(config, output, *, upgrade_voice_clone=False):
    compose = read_env(config / "compose.env")
    if compose.get("TTS_COMPOSE_PROJECT", "").strip("'\"") != "tts-staging":
        raise ValueError("Expected the tts-staging Compose project")
    worker = read_env(config / "worker.env")
    namespace = worker["REDIS_NAMESPACE"]
    if not re.fullmatch(r"tts:staging(?::[-_A-Za-z0-9]+)*", namespace):
        raise ValueError("Expected a staging Redis namespace")
    redis_url = urlsplit(worker["REDIS_URL"])
    if redis_url.scheme != "rediss" or not redis_url.hostname or redis_url.username != "worker":
        raise ValueError("Expected the legacy staging TLS worker URL")
    worker_path = config / "video-worker.env"
    if upgrade_voice_clone:
        upgrade_enrollment(config, output, namespace, worker_path)
        return
    if worker_path.exists():
        raise FileExistsError("The staging video worker env already exists")
    password = secrets.token_hex(32)
    digest = hashlib.sha256(password.encode()).hexdigest()
    lines = (config / "redis/users.acl").read_text(encoding="utf-8").splitlines()
    dispatch = [line for line in lines if line.startswith("user dispatcher ")]
    if len(dispatch) != 1 or any("uai:v1:" in line or line.startswith("user video-worker ") for line in lines):
        raise ValueError("Expected the original staging dispatcher and worker ACL entries")
    lines[lines.index(dispatch[0])] += " ~uai:v1:* " + commands(VIDEO_COMMANDS)
    lines.append(f"user video-worker on #{digest} resetkeys resetchannels -@all ~uai:v1:* "
                 f"%R~{namespace}:voices:* " +
                 commands(f"{CONNECTION_COMMANDS} evalsha script|load hgetall xclaim {VIDEO_COMMANDS}"))
    write_private(output / "users.acl", "\n".join(lines) + "\n")
    hostname = redis_url.netloc.rsplit("@", 1)[-1]
    video_url = redis_url._replace(netloc=f"video-worker:{password}@{hostname}").geturl()
    fields = {key: worker[key] for key in ("REDIS_NAMESPACE", "S3_REGION", "S3_BUCKET", "S3_AUDIO_PREFIX")}
    for key in ("TTS_VOICE_STORAGE_PREFIX", "S3_ENDPOINT_URL"):
        if key in worker:
            fields[key] = worker[key]
    fields.update(REDIS_URL=video_url, UAI_WORKER_ENABLED="1")
    write_private(output / "video-worker.env", "".join(f"{key}={value}\n" for key, value in fields.items()))


def upgrade_enrollment(config, output, namespace, worker_path):
    video = read_env(worker_path)
    if video.get("REDIS_NAMESPACE") != namespace or urlsplit(video["REDIS_URL"]).username != "video-worker":
        raise ValueError("Expected the existing staging video worker environment")
    lines = (config / "redis/users.acl").read_text(encoding="utf-8").splitlines()
    actors = [index for index, line in enumerate(lines) if line.startswith("user video-worker ")]
    if len(actors) != 1:
        raise ValueError("Expected one video-worker ACL rule")
    index = actors[0]
    selector = batch_enrollment_selector(namespace)
    if selector not in lines[index]:
        lines[index] += " " + selector
    video["UAI_ENABLE_VOICE_CLONE"] = "1"
    write_private(output / "users.acl", "\n".join(lines) + "\n")
    write_private(output / "video-worker.env", "".join(f"{k}={v}\n" for k, v in video.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("/etc/tts/staging"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upgrade-voice-clone", action="store_true")
    args = parser.parse_args()
    prepare(args.config, args.output, upgrade_voice_clone=args.upgrade_voice_clone)
