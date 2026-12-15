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
    # Read credentials from a file uploaded to the current runtime.
    notebook["cells"][4]["source"] = ["## Runtime staging credentials\n",
        "Chạy ô dưới và chọn worker-session.json từ máy. Nếu hộp chọn file gặp lỗi, upload file trong tab Files của Colab vào /content rồi chạy lại ô này. Dùng lại cùng file cho các runtime mới tới ngày hết hạn."]
    notebook["cells"][5]["source"] = textwrap.dedent('''\
        import json, os
        from datetime import datetime, timezone
        from tempfile import TemporaryDirectory
        from urllib.parse import urlencode

        session_file = Path("/content/worker-session.json")
        def read_worker_session():
            limit = 64 * 1024
            if session_file.is_file():
                with session_file.open("rb") as handle:
                    data = handle.read(limit + 1)
                session_file.unlink()
            else:
                from google.colab import files
                with TemporaryDirectory() as folder:
                    previous_dir = os.getcwd()
                    try:
                        os.chdir(folder)
                        uploaded = files.upload()
                    finally:
                        os.chdir(previous_dir)
                    if len(uploaded) != 1:
                        raise ValueError("Chọn một file worker-session.json rồi chạy lại ô này.")
                    data, = uploaded.values()
            if len(data) > limit:
                raise ValueError("File session phải nhỏ hơn hoặc bằng 64 KiB.")
            try:
                session = json.loads(data)
            except (UnicodeError, json.JSONDecodeError):
                raise ValueError("Chọn file session JSON hợp lệ.") from None
            if not isinstance(session, dict):
                raise ValueError("File session phải chứa một object JSON.")
            try:
                expiry = datetime.fromisoformat(session["Expiration"].replace("Z", "+00:00"))
                if expiry.tzinfo is None:
                    raise ValueError()
            except (KeyError, TypeError, AttributeError, ValueError):
                raise ValueError("Expiration phải là ngày giờ ISO-8601 có múi giờ.") from None
            if expiry <= datetime.now(timezone.utc):
                raise ValueError(f"File session đã hết hạn lúc {expiry.isoformat()}. Chọn file còn hạn.")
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
