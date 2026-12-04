"""Interactive Windows launcher for the existing staging TTS service."""

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import httpx


ROOT = Path(__file__).resolve().parent
HOST = "13.212.207.97"
BASE = "https://tts.thinhnq.io.vn"
NOTEBOOK = "https://colab.research.google.com/github/thinhnq3009/colab-tts-api/blob/master/notebooks/Colab_TTS_25_voices.ipynb"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o",
       "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=7", "-i",
       str(Path.home() / ".ssh/ec2-i-07177183d728a5a88"), "ubuntu@" + HOST]


def remote(command):
    return subprocess.check_output([*SSH, command], timeout=25).decode("utf-8").strip()


def prepare():
    subprocess.run(["pwsh", "-NoProfile", "-File", str(ROOT / "deploy/renew_staging_worker_sts.ps1")],
                   check=True)
    session, expiry = export_session()
    print("File can tai vao bo nho phien Colab:", session)
    print("Het han:", expiry, "\nMo trong Chrome Hung:", NOTEBOOK)
    os.startfile(session.parent)


def export_session():
    script = """set -eu
d=$(mktemp -d)
trap 'sudo -n rm -f "$d/worker-session.json"; rmdir "$d"' EXIT
sudo -n python3 /opt/tts/staging/deploy/export_colab_session.py "$d/worker-session.json" \\
  --credentials /home/ubuntu/.config/swamp-tts-staging/worker-sts.json >/dev/null
sudo -n cat "$d/worker-session.json"
"""
    data = json.loads(remote("bash -c " + shlex.quote(script)))
    directory = Path(tempfile.mkdtemp(prefix="tts-colab-"))
    sid = subprocess.check_output(["whoami", "/user", "/fo", "csv", "/nh"], text=True).strip()
    import csv
    principal = next(csv.reader([sid]))[1]
    subprocess.run(["icacls", str(directory), "/inheritance:r", "/grant:r",
                    f"*{principal}:(OI)(CI)F"], check=True, stdout=subprocess.DEVNULL)
    session = directory / "worker-session.json"
    session.write_text(json.dumps(data), encoding="utf-8")
    return session, data["Expiration"]


def speak(text, voice, play):
    key = remote("sudo -n sed -n 's/^TTS_API_KEY=//p' /etc/tts/staging/dispatcher.env")
    if not key:
        raise RuntimeError("Khong lay duoc khoa API tu EC2.")
    response = httpx.get(BASE + "/api/tts", params={"text": text, "v": voice},
                         headers={"Authorization": "Bearer " + key}, follow_redirects=False, timeout=10)
    if response.status_code == 503 and "Workers unavailable" in response.text:
        raise RuntimeError("Colab dang tat. Chon 1 de bat worker, roi doc lai cau nay.")
    if response.status_code != 302:
        raise RuntimeError(f"API tra HTTP {response.status_code}.")
    url = response.headers["Location"]
    cache = response.headers.get("X-TTS-Cache", "?")
    dest = urlsplit(url)
    if dest.scheme != "https" or dest.hostname != "thinhnq-tts-audio-012158585998.s3.ap-southeast-1.amazonaws.com":
        raise RuntimeError("Dia chi audio khong khop bucket staging.")
    media = httpx.get(url, follow_redirects=False, timeout=15)
    if media.status_code != 200 or media.headers.get("Content-Type", "").split(";")[0] != "audio/mpeg":
        raise RuntimeError(f"S3 khong tra MP3 (HTTP {media.status_code}).")
    audio = media.content
    output_dir = ROOT / "audio-output"
    output_dir.mkdir(exist_ok=True)
    output = output_dir / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".mp3")
    output.write_bytes(audio)
    print(f"{cache} | {output}")
    if play:
        os.startfile(output)


def list_voices():
    response = httpx.get(BASE + "/api/tts/voices", timeout=10)
    response.raise_for_status()
    for voice in response.json()["voices"]:
        print(f"{voice['slug']:18} {voice['name']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--say")
    parser.add_argument("--voice", default="f", help="Slug tu --list-voices, hoac f/m")
    parser.add_argument("--list-voices", action="store_true")
    parser.add_argument("--no-play", action="store_true")
    args = parser.parse_args()
    if args.list_voices:
        list_voices()
        return
    if args.say:
        speak(args.say, args.voice, not args.no_play)
        return
    while True:
        print("\n1. Tao file phien cho Colab\n2. Nhap cau va nghe MP3\n3. Nghe mau co san\n0. Thoat")
        choice = input("> ").strip()
        if choice == "0":
            return
        try:
            if choice == "1":
                prepare()
            elif choice == "2":
                line = input("Cau can doc: ").strip()
                if line:
                    list_voices()
                    voice = input("Slug giong [Enter = f]: ").strip().lower() or "f"
                    speak(line, voice, True)
            elif choice == "3":
                os.startfile(ROOT / "verification/colab-t4-sample.mp3")
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError, httpx.HTTPError) as exc:
            print(exc if isinstance(exc, RuntimeError) else f"Thao tac that bai ({type(exc).__name__}).")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError, httpx.HTTPError) as error:
        sys.exit(str(error) if isinstance(error, RuntimeError) else type(error).__name__)
