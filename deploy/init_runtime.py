"""Initialize private runtime files for a new TTS Compose project on Linux."""

import argparse
import hashlib
import ipaddress
import os
import re
import secrets
import shutil
import tempfile
from pathlib import Path


# Redis runs as UID 999 in the pinned upstream Alpine image.
REDIS_UID = 999

CONNECTION_COMMANDS = "ping client|setinfo hello"
SCRIPT_COMMANDS = (
    "evalsha script|load time hget hmget hgetall hset hdel get del zrem xack xdel "
    "publish zcard zrangebyscore zremrangebyscore srem zadd set pexpire"
)
DISPATCHER_COMMANDS = (
    "xgroup|create subscribe unsubscribe zcount xadd zrange scard sadd incr"
)
WORKER_COMMANDS = "xgroup|create xreadgroup xautoclaim xclaim hincrby"
VIDEO_COMMANDS = (
    "hget hmget hset get set del time zadd zrem zcard zrange zrangebyscore "
    "sadd srem scard xgroup|create xadd xack xdel expire persist"
)


def batch_enrollment_selector(namespace):
    commands = (
        "evalsha hget hmget hgetall hset hdel hincrby time pexpire "
        "zadd zrem zrangebyscore srem publish "
        "xgroup|create xreadgroup xautoclaim xclaim xack xdel xinfo|groups xlen xpending"
    )
    permissions = " ".join(f"+{command}" for command in commands.split())
    # The registry script receives the exact namespace anchor as KEYS[1].
    return (f"(~{namespace}: ~{namespace}:voices:* ~{namespace}:voice-clone:* "
            f"&{namespace}:voice-clone:done {permissions})")


def redis_acl(namespace, dispatcher_password, worker_password, health_password, video_worker_password=None,
              enable_batch_enrollment=False):
    def rule(name, password, commands, scoped=True, extra=""):
        digest = hashlib.sha256(password.encode()).hexdigest()
        namespace_permissions = (
            f" ~{namespace}:* &{namespace}:done &{namespace}:voice-playback:*:done &{namespace}:voice-clone:done"
            if scoped else ""
        )
        permissions = " ".join(f"+{command}" for command in commands.split())
        return f"user {name} on #{digest} resetkeys resetchannels -@all{namespace_permissions}{extra} {permissions}"

    common = f"{CONNECTION_COMMANDS} {SCRIPT_COMMANDS}"
    dispatch_video = VIDEO_COMMANDS if video_worker_password else ""
    video = () if not video_worker_password else (rule(
        "video-worker", video_worker_password,
        f"{CONNECTION_COMMANDS} evalsha script|load hgetall xclaim {VIDEO_COMMANDS}", scoped=False,
        extra=f" ~uai:v1:* %R~{namespace}:voices:*",
    ) + (" " + batch_enrollment_selector(namespace) if enable_batch_enrollment else ""),)
    return "\n".join((
        "user default off resetpass resetkeys resetchannels -@all",
        rule("dispatcher", dispatcher_password, f"{common} {DISPATCHER_COMMANDS} {dispatch_video}",
             extra=" ~uai:v1:*" if video_worker_password else ""),
        rule("worker", worker_password, f"{common} {WORKER_COMMANDS}"),
        rule("health", health_password, "ping", scoped=False),
        *video,
        "",
    ))


def write_file(path, value, mode=0o600, redis_owned=False):
    path.write_text(value, encoding="utf-8")
    path.chmod(mode)
    if redis_owned:
        os.chown(path, REDIS_UID, 0)


def init_runtime(options):
    dispatcher_password = secrets.token_hex(32)
    worker_password = secrets.token_hex(32)
    health_password = secrets.token_hex(32)
    api_key = secrets.token_hex(32)
    video_worker_password = secrets.token_hex(32) if getattr(options, "enable_universal_video", False) else None
    enrollment = getattr(options, "enable_batch_enrollment", False)
    if enrollment and not video_worker_password:
        raise ValueError("Batch enrollment requires Universal Video")
    hostname = options.redis_hostname
    runtime_dir = options.directory.resolve()
    runtime_dir.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if runtime_dir.exists():
        raise FileExistsError(f"Runtime already exists at {runtime_dir}")

    with tempfile.TemporaryDirectory(dir=runtime_dir.parent) as temp:
        staging = Path(temp) / "runtime"
        staging.mkdir(mode=0o700)
        redis_dir = staging / "redis"
        redis_dir.mkdir(mode=0o700)
        os.chown(redis_dir, REDIS_UID, 0)

        write_file(redis_dir / "server.key", options.tls_key.read_text(), 0o400, redis_owned=True)
        write_file(redis_dir / "server.fullchain.pem", options.tls_fullchain.read_text(), 0o400, redis_owned=True)
        write_file(redis_dir / "health.password", health_password, 0o400)
        write_file(redis_dir / "users.acl", redis_acl(
            options.namespace, dispatcher_password, worker_password, health_password,
            video_worker_password, enable_batch_enrollment=enrollment,
        ), 0o400, redis_owned=True)
        shutil.copyfile(options.tls_ca, staging / "redis-ca.pem")
        (staging / "redis-ca.pem").chmod(0o644)

        write_file(staging / "compose.env", (
            f"TTS_CONFIG_DIR='{runtime_dir}'\n"
            f"TTS_COMPOSE_PROJECT={options.project}\n"
            f"TTS_REDIS_SERVER_NAME={hostname}\n"
            f"TTS_REDIS_BIND_ADDRESS={options.redis_bind}\n"
            f"TTS_REDIS_PORT={options.redis_port}\n"
            f"TTS_DISPATCHER_PORT={options.dispatcher_port}\n"
        ))
        shared = (
            f"REDIS_NAMESPACE={options.namespace}\n"
            f"S3_BUCKET={options.bucket}\n"
            f"S3_REGION={options.region}\n"
        )
        write_file(staging / "dispatcher.env", (
            f"TTS_API_KEY={api_key}\n"
            f"S3_AUDIO_PREFIX={options.audio_prefix}\n"
            f"TTS_CORS_ORIGINS={options.cors_origins}\n"
            f"REDIS_URL=rediss://dispatcher:{dispatcher_password}@{hostname}:6380/0"
            "?ssl_check_hostname=true&ssl_ca_certs=/run/redis-ca.pem\n"
            f"{shared}"
            "S3_ADDRESSING_STYLE=virtual\n"
            + ("UAI_VIDEO_ENABLED=1\n" if video_worker_password else "")
        ))
        write_file(staging / "worker.env", (
            f"REDIS_URL=rediss://worker:{worker_password}@{options.redis_worker_host}:{options.redis_port}/0"
            "?ssl_check_hostname=true\n"
            f"{shared}"
            f"S3_AUDIO_PREFIX={options.audio_prefix}\n"
        ))
        if video_worker_password:
            write_file(staging / "video-worker.env", (
                f"REDIS_URL=rediss://video-worker:{video_worker_password}@{options.redis_worker_host}:{options.redis_port}/0"
                "?ssl_check_hostname=true\n"
                f"{shared}"
                f"S3_AUDIO_PREFIX={options.audio_prefix}\n"
                "UAI_WORKER_ENABLED=1\n"
                + ("UAI_ENABLE_VOICE_CLONE=1\n" if enrollment else "")
            ))
        staging.rename(runtime_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--redis-hostname", required=True)
    ap.add_argument("--redis-worker-host", help="Certificate SAN reached by external workers")
    ap.add_argument("--tls-fullchain", type=Path, required=True)
    ap.add_argument("--tls-key", type=Path, required=True)
    ap.add_argument("--tls-ca", type=Path, default=Path("/etc/ssl/certs/ca-certificates.crt"))
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--region", default="ap-southeast-1")
    ap.add_argument("--namespace", required=True)
    ap.add_argument("--audio-prefix", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--cors-origins", default="")
    ap.add_argument("--redis-bind", type=ipaddress.IPv4Address, default="127.0.0.1")
    ap.add_argument("--redis-port", type=int, default=6380)
    ap.add_argument("--dispatcher-port", type=int, default=18080)
    ap.add_argument("--enable-universal-video", action="store_true", help="Opt in when initializing a new staging project")
    ap.add_argument("--enable-batch-enrollment", action="store_true", help="Scope voice enrollment to the batch worker")
    args = ap.parse_args()
    args.redis_worker_host = args.redis_worker_host or args.redis_hostname

    for name, value, pattern in (
        ("Redis hostname", args.redis_hostname, r"(?=.{1,253}$)[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?)+"),
        ("Redis worker host", args.redis_worker_host, r"[a-zA-Z0-9.-]{1,253}"),
        ("namespace", args.namespace, r"[-_a-zA-Z0-9:.]{1,128}"),
        ("bucket", args.bucket, r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]"),
        ("region", args.region, r"[a-z0-9-]+"),
        ("audio prefix", args.audio_prefix, r"[a-zA-Z0-9][a-zA-Z0-9/_-]*[a-zA-Z0-9_-]"),
        ("Compose project", args.project, r"[a-z0-9][a-z0-9_-]*"),
        ("CORS origins", args.cors_origins, r"[a-zA-Z0-9:/.,_-]*"),
    ):
        if not re.fullmatch(pattern, value):
            ap.error(f"Invalid {name}")
    if any(not 1 <= port <= 65_535 for port in (args.redis_port, args.dispatcher_port)):
        ap.error("Invalid TCP port")
    if re.search(r"['\r\n]", str(args.directory.resolve())):
        ap.error("Runtime directory contains unsupported characters")
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        ap.error("Run on the Linux deployment host with sudo to set Redis key permissions")
    os.umask(0o077)
    try:
        init_runtime(args)
    except OSError as error:
        ap.exit(1, f"Runtime setup failed: {error}\n")
    print(f"Runtime initialized at {args.directory.resolve()}")


if __name__ == "__main__":
    main()
