"""Build a Colab notebook with the exact worker source from this checkout."""

import argparse
import base64
import hashlib
import io
import json
import textwrap
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def build(output: Path):
    notebook = json.loads((ROOT / "notebooks/Colab_TTS_Worker.ipynb").read_text("utf-8"))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for folder in ("shared", "worker"):
            for path in sorted((ROOT / folder).iterdir()):
                if path.suffix in {".py", ".txt", ".lua"} and path.is_file():
                    entry = zipfile.ZipInfo(path.relative_to(ROOT).as_posix())
                    archive.writestr(entry, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    data = buffer.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    encoded = base64.b64encode(data).decode("ascii")
    config = notebook["cells"][1]
    config["source"] += textwrap.dedent(f'''

        import base64, hashlib, io, zipfile
        import threading
        from google.colab import runtime
        if "tts_stop_timer" not in globals():
            tts_stop_timer = threading.Timer(6800, runtime.unassign)
            tts_stop_timer.daemon = True
            tts_stop_timer.start()
        worker_release = "{digest}"
        archive = base64.b64decode("{encoded}")
        assert hashlib.sha256(archive).hexdigest() == worker_release
        SOURCE_DIR = Path("/content") / ("tts-" + worker_release)
        SOURCE_DIR.mkdir(exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(archive)) as package:
            package.extractall(SOURCE_DIR)
        print("Worker release SHA-256", worker_release)
    ''').splitlines(keepends=True)
    # Keep session credentials out of Drive and saved notebook outputs. Each
    # Read credentials from a file uploaded to the current runtime.
    notebook["cells"][4]["source"] = ["## Runtime staging credentials\n",
        "Chạy ô dưới và chọn worker-session.json từ máy khi Colab hỏi. Dùng lại cùng file cho các runtime mới tới ngày hết hạn. Mo-TTS.cmd → 1 cấp file STS ngắn hạn khi cần."]
    notebook["cells"][5]["source"] = textwrap.dedent('''\
        import json, os
        from datetime import datetime, timezone
        from tempfile import TemporaryDirectory
        from urllib.parse import urlencode

        session_file = Path("/content/worker-session.json")
        def read_worker_session():
            if session_file.is_file():
                data = session_file.read_bytes()
                session_file.unlink()
            else:
                from google.colab import files
                with TemporaryDirectory() as folder:
                    uploaded = files.upload(target_dir=folder)
                    if len(uploaded) != 1:
                        raise ValueError("Chọn một file worker-session.json rồi chạy lại ô này.")
                    data, = uploaded.values()
            session = json.loads(data)
            expiry = datetime.fromisoformat(session["Expiration"].replace("Z", "+00:00"))
            if expiry <= datetime.now(timezone.utc):
                raise ValueError("File đã hết hạn. Chọn file còn hạn hoặc dùng Mo-TTS.cmd → 1 để lấy phiên STS.")
            return session

        session = read_worker_session()
        ca_path = Path("/content/tts-staging-ca.pem")
        ca_path.write_text(session.pop("REDIS_CA_PEM"), encoding="ascii")
        redis_url = session.pop("REDIS_URL")
        if not redis_url.startswith("rediss://"):
            raise ValueError("A TLS Redis endpoint is required")
        redis_url += ("&" if "?" in redis_url else "?") + urlencode({"ssl_ca_certs": str(ca_path)})
        fields = ("REDIS_NAMESPACE", "S3_REGION", "S3_BUCKET", "S3_AUDIO_PREFIX",
                  "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")
        env = {**os.environ, **WORKER_ENV, **{key: session[key] for key in fields},
               "REDIS_URL": redis_url, "AWS_EC2_METADATA_DISABLED": "true"}
        env.pop("AWS_SESSION_TOKEN", None)
        env.pop("AWS_SECURITY_TOKEN", None)
        if session.get("AWS_SESSION_TOKEN"):
            env["AWS_SESSION_TOKEN"] = session["AWS_SESSION_TOKEN"]
        print("File dùng đến", session["Expiration"])
        del session, redis_url
    ''').splitlines(keepends=True)
    notebook["metadata"]["colab"]["gpuType"] = "T4"
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), "utf-8")
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    print(build(parser.parse_args().output))
