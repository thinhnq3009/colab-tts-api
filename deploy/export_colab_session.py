"""Write one runtime-only staging session as JSON. Run on the staging EC2 host."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New private file; existing files are preserved")
    parser.add_argument("--credentials", type=Path, required=True)
    parser.add_argument("--environment", type=Path, default=Path("/etc/tts/staging/worker.env"))
    parser.add_argument("--redis-ca", type=Path, default=Path("/home/ubuntu/tts-staging-redis-ca.pem"))
    args = parser.parse_args()
    settings = dict(line.split("=", 1) for line in args.environment.read_text().splitlines()
                    if line.strip() and not line.lstrip().startswith("#"))
    fields = ("REDIS_URL", "REDIS_NAMESPACE", "S3_REGION", "S3_BUCKET", "S3_AUDIO_PREFIX")
    payload = {key: settings[key] for key in fields}
    for key in ("TTS_VOICE_STORAGE_PREFIX", "UAI_ENABLE_VOICE_CLONE", "S3_ENDPOINT_URL", "UAI_S3_PROBE_KEY"):
        if key in settings:
            payload[key] = settings[key]
    if urlsplit(payload["REDIS_URL"]).scheme != "rediss":
        parser.error("The staging worker requires Redis TLS")
    creds = json.loads(args.credentials.read_bytes())["Credentials"]
    expiry = datetime.fromisoformat(creds["Expiration"].replace("Z", "+00:00"))
    if expiry <= datetime.now(timezone.utc):
        parser.error("The staging STS session has expired")
    payload.update(AWS_ACCESS_KEY_ID=creds["AccessKeyId"], AWS_SECRET_ACCESS_KEY=creds["SecretAccessKey"],
                   AWS_SESSION_TOKEN=creds["SessionToken"], Expiration=expiry.isoformat(),
                   REDIS_CA_PEM=args.redis_ca.read_text(encoding="ascii"))
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    with os.fdopen(os.open(args.output, flags, 0o600), "w", encoding="utf-8") as out:
        json.dump(payload, out)
    print("Staging session expires at", expiry.isoformat())


if __name__ == "__main__":
    main()
