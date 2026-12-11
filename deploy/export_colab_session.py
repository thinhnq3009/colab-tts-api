"""Export a private Colab session for the staging live or batch worker."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit


STAGING = Path("/etc/tts/staging")
REQUIRED = ("REDIS_URL", "REDIS_NAMESPACE", "S3_REGION", "S3_BUCKET", "S3_AUDIO_PREFIX")
OPTIONAL = (
    "S3_ENDPOINT_URL", "HF_TOKEN", "TTS_VOICE_STORAGE_PREFIX", "TTS_WORKER_ENABLE_CLONE_PLAYBACK",
    "UAI_ENABLE_VOICE_CLONE", "UAI_S3_PROBE_KEY", "UAI_TRANSLATION_URL", "UAI_TRANSLATION_MODEL",
    "UAI_TRANSLATION_KEY",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New private file; existing files are preserved")
    parser.add_argument("--credentials", type=Path, required=True)
    parser.add_argument("--mode", choices=("live", "batch"), default="live",
                        help="Choose the default worker.env or video-worker.env")
    parser.add_argument("--environment", type=Path, help="Override the environment file for the selected worker")
    parser.add_argument("--redis-ca", type=Path, default=Path("/home/ubuntu/tts-staging-redis-ca.pem"))
    parser.add_argument("--github-token-file", type=Path, help="Private file containing a GitHub Contents: Read token")
    args = parser.parse_args()
    environment = args.environment or STAGING / ("video-worker.env" if args.mode == "batch" else "worker.env")
    settings = dict(line.split("=", 1) for line in environment.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.lstrip().startswith("#"))
    missing = [key for key in REQUIRED if not settings.get(key, "").strip()]
    if missing:
        parser.error("Missing worker settings: " + ", ".join(missing))
    payload = {key: settings[key] for key in (*REQUIRED, *OPTIONAL) if settings.get(key)}
    redis = urlsplit(payload["REDIS_URL"])
    if redis.scheme != "rediss" or not redis.hostname:
        parser.error("The staging worker requires Redis TLS")
    creds = json.loads(args.credentials.read_bytes())["Credentials"]
    expiry = datetime.fromisoformat(creds["Expiration"].replace("Z", "+00:00"))
    if expiry.tzinfo is None or expiry <= datetime.now(timezone.utc):
        parser.error("The STS session needs a future Expiration with a timezone")
    payload.update(AWS_ACCESS_KEY_ID=creds["AccessKeyId"], AWS_SECRET_ACCESS_KEY=creds["SecretAccessKey"],
                   AWS_SESSION_TOKEN=creds["SessionToken"], Expiration=expiry.isoformat(),
                   REDIS_CA_PEM=args.redis_ca.read_text(encoding="ascii"))
    if args.github_token_file:
        token = args.github_token_file.read_text(encoding="utf-8").strip()
        if not token or any(char.isspace() for char in token):
            parser.error("The GitHub token file must contain one token")
        payload["GITHUB_TOKEN"] = token
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    with os.fdopen(os.open(args.output, flags, 0o600), "w", encoding="utf-8") as out:
        json.dump(payload, out, indent=2)
        out.write("\n")
    print("Staging session expires at", expiry.isoformat())


if __name__ == "__main__":
    main()
