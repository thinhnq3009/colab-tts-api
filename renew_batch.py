"""Manually renew just the temporary AWS fields of the private Batch JSON."""
import base64
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import tempfile
from urllib.parse import urlsplit

import httpx

from tts import remote

ISSUE = """
import json, os, subprocess
from pathlib import Path
issuer = json.loads(Path('/etc/tts/staging/uai-worker-issuer.json').read_bytes())
env = dict(os.environ, AWS_ACCESS_KEY_ID=issuer['AccessKeyId'],
           AWS_SECRET_ACCESS_KEY=issuer['SecretAccessKey'], AWS_PAGER='')
env.pop('AWS_SESSION_TOKEN', None)
subprocess.run(['aws', 'sts', 'get-session-token', '--region', 'ap-southeast-1',
                '--duration-seconds', '129600', '--output', 'json'], env=env, check=True)
"""


def renew(path):
    session = json.loads(path.read_bytes())
    url = urlsplit(session["REDIS_URL"])
    if url.scheme != "rediss" or url.username != "video-worker":
        raise ValueError("File khong phai session Batch")
    response = httpx.get("https://api.github.com/repos/thinhnq3009/colab-tts-api/commits/universal-ai-worker",
                         headers={"Authorization": "Bearer " + session["GITHUB_TOKEN"]}, timeout=15)
    response.raise_for_status()
    encoded = base64.b64encode(ISSUE.encode()).decode()
    raw = remote(f"""sudo -n python3 -c "import base64;exec(base64.b64decode('{encoded}'))" """)
    creds = json.loads(raw)["Credentials"]
    expiry = datetime.fromisoformat(creds["Expiration"].replace("Z", "+00:00"))
    if expiry <= datetime.now(timezone.utc):
        raise ValueError("AWS session expired")
    session.update(AWS_ACCESS_KEY_ID=creds["AccessKeyId"], AWS_SECRET_ACCESS_KEY=creds["SecretAccessKey"],
                   AWS_SESSION_TOKEN=creds["SessionToken"], Expiration=expiry.isoformat())
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(json.dumps(session, indent=2).encode())
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return expiry.astimezone()


if __name__ == "__main__":
    target = Path(os.environ["LOCALAPPDATA"]) / "colab-tts-api/staging/universal-worker-session.json"
    print("Het han:", renew(target))
    print("Chon file:", target)
    os.startfile(target.parent)
