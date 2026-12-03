"""Real HTTP, Chrome media decoder, Redis, FFmpeg and a private local S3 service."""

import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit

import boto3
import httpx
import psutil
import pytest
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1]


def ports(count):
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in range(count)]
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in sockets]


def launch(stack, args, env, log_path):
    log = stack.enter_context(log_path.open("wb"))
    process = subprocess.Popen(args, cwd=ROOT, env=env, stdout=log, stderr=log)

    def stop():
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    stack.callback(stop)
    return process


def ready(check, processes):
    until = time.monotonic() + 45
    while time.monotonic() < until:
        assert all(p.poll() is None for p in processes), "A local service exited during startup"
        try:
            if check():
                return
        except (httpx.HTTPError, BotoCoreError, ClientError):
            pass
        time.sleep(0.1)
    pytest.fail("Local services did not become ready")


def percentiles(values):
    ordered = sorted(values)
    return [round(ordered[math.ceil(p * len(ordered)) - 1], 2) for p in (0.50, 0.95)]


class ClientPage(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(b"<title>Stage</title>")

    def log_message(self, *args):
        pass


def test_playback_and_benchmark(redis_url, tmp_path):
    weed = os.getenv("WEED_BIN") or shutil.which("weed")
    if not weed:
        pytest.skip("Set WEED_BIN to a SeaweedFS binary with the mini command")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and ffprobe are required for browser playback")
    api_port, s3_port, master, filer, volume, *grpc = ports(9)
    base = f"http://127.0.0.1:{api_port}"
    endpoint = f"http://127.0.0.1:{s3_port}"
    # Synthetic credentials exist only inside the disposable local S3 service.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AWS_", "TTS_", "S3_", "REDIS_", "VIENEU_"))}
    env.update(
        PYTHONPATH=str(ROOT), AWS_ACCESS_KEY_ID="local-test", AWS_SECRET_ACCESS_KEY="local-test-key",
        AWS_EC2_METADATA_DISABLED="true", S3_REGION="us-east-1", S3_BUCKET="playback",
        S3_ENDPOINT_URL=endpoint, S3_ADDRESSING_STYLE="path", REDIS_URL=redis_url,
        REDIS_NAMESPACE="browser", TTS_TEST_METRICS=str(tmp_path / "stages.jsonl"),
        S3_SIGNED_URL_TTL_SECONDS="300",
    )
    client = boto3.client("s3", aws_access_key_id=env["AWS_ACCESS_KEY_ID"],
                          aws_secret_access_key=env["AWS_SECRET_ACCESS_KEY"], endpoint_url=endpoint,
                          region_name="us-east-1", config=Config(connect_timeout=1, read_timeout=1,
                          retries={"total_max_attempts": 1}, signature_version="s3v4"))
    with ExitStack() as stack:
        stack.callback(client.close)
        stage = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), ClientPage))
        Thread(target=stage.serve_forever, daemon=True).start()
        stack.callback(stage.shutdown)
        stage_url = f"http://127.0.0.1:{stage.server_port}"
        env["TTS_CORS_ORIGINS"] = stage_url
        service = launch(stack, [
            weed, "mini", f"-dir={tmp_path / 'objects'}", "-ip=127.0.0.1", "-ip.bind=127.0.0.1",
            f"-s3.port={s3_port}", f"-master.port={master}", f"-filer.port={filer}",
            f"-volume.port={volume}", f"-master.port.grpc={grpc[0]}", f"-filer.port.grpc={grpc[1]}",
            f"-volume.port.grpc={grpc[2]}", f"-s3.port.grpc={grpc[3]}",
            "-master.telemetry=false", "-admin.ui=false", "-webdav=false",
            "-s3.port.lance=0", "-s3.port.iceberg=0", "-volume.max=3", "-bucket=playback",
        ], env, tmp_path / "s3.log")
        ready(lambda: client.head_bucket(Bucket="playback") is not None, [service])
        client.put_bucket_cors(Bucket="playback", CORSConfiguration={"CORSRules": [{
            "AllowedMethods": ["GET", "HEAD"], "AllowedOrigins": ["*"],
            "AllowedHeaders": ["Range"], "ExposeHeaders": ["Content-Range", "Accept-Ranges"],
        }]})
        api = launch(stack, [sys.executable, "-m", "uvicorn", "dispatcher.app:create_app", "--factory",
                     "--port", str(api_port), "--no-access-log"], env, tmp_path / "api.log")
        worker = launch(stack, [sys.executable, str(ROOT / "tests/browser_stack.py")], env, tmp_path / "worker.log")
        http = stack.enter_context(httpx.Client(timeout=8, trust_env=False))
        ready(lambda: http.get(base + "/health/ready").json()["workers_available"], [api, worker])
        playback = base + "/api/tts?rate=1.25&hype=1&v=f&text=Xin%20ch%C3%A0o"
        response = http.get(playback)
        assert (response.status_code, response.content, response.headers.get("X-TTS-Cache")) == (302, b"", "MISS")
        signed = response.headers["Location"]
        assert signed.startswith(endpoint + "/playback/")
        assert http.get(endpoint + urlsplit(signed).path).status_code == 403
        range_get = http.get(signed, headers={"Range": "bytes=0-31"})
        assert range_get.status_code == 206 and len(range_get.content) == 32
        assert range_get.headers["content-type"] == "audio/mpeg"
        short_url = client.generate_presigned_url("get_object", Params={
            "Bucket": "playback", "Key": urlsplit(signed).path.removeprefix("/playback/"),
        }, ExpiresIn=2)
        assert http.get(short_url).status_code == 200
        time.sleep(3)
        assert http.get(short_url).status_code == 403
        fresh = http.get(playback)
        assert fresh.headers["X-TTS-Cache"] == "HIT" and fresh.headers["Location"] != signed
        samples = int(os.getenv("TTS_BENCH_SAMPLES", "3"))
        timings = {"miss_redirect_ms": [], "hit_redirect_ms": [], "s3_playback_ready_ms": []}
        with sync_playwright() as playwright:
            executable = os.getenv("CHROME_BIN")
            browser = playwright.chromium.launch(executable_path=executable, args=["--autoplay-policy=no-user-gesture-required"])
            try:
                page = browser.new_page()
                page.goto(base + "/health/live")
                relative = playback[len(base):]
                fetch_check = """async url => {
                    const r = await fetch(url);
                    return [r.redirected, r.status, r.headers.get('content-type'), (await r.blob()).size];
                }"""
                redirected, status, mime, size = page.evaluate(fetch_check, relative)
                assert (redirected, status, mime) == (True, 200, "audio/mpeg") and size > 0
                page.goto(stage_url)
                assert page.evaluate(fetch_check, playback)[:3] == [True, 200, "audio/mpeg"]
                def interpreter(process):
                    root = psutil.Process(process.pid)
                    # A Windows venv may start a small launcher that waits for python.exe.
                    candidates = [root, *(p for p in root.children() if p.name().lower().startswith("python"))]
                    return max(candidates, key=lambda p: p.memory_info().rss)
                processes = {name: interpreter(p) for name, p in (("dispatcher", api), ("worker", worker))}
                def cpu_ms(p):
                    usage = p.cpu_times()
                    return (usage.user + usage.system) * 1000
                cpu_start = {name: cpu_ms(p) for name, p in processes.items()}
                rss = {name: 0 for name in processes}
                for i in range(samples):
                    url = playback + f"%20{i}"
                    for cache in ("MISS", "HIT"):
                        start = time.perf_counter()
                        answer = http.get(url)
                        assert answer.status_code == 302 and answer.headers["X-TTS-Cache"] == cache
                        timings[cache.lower() + "_redirect_ms"].append(1000 * (time.perf_counter() - start))
                    latency = page.evaluate("""async url => {
                        const audio = new Audio(), start = performance.now();
                        await new Promise((resolve,reject) => {
                            const timer = setTimeout(() => reject(Error('watchdog')), 8000);
                            audio.onplaying = () => {clearTimeout(timer); resolve()};
                            audio.onerror = () => reject(Error('media error ' + audio.error?.code + ': ' + audio.error?.message));
                            audio.src = url; audio.play().catch(reject);
                        });
                        const elapsed = performance.now() - start;
                        audio.pause(); audio.removeAttribute('src'); audio.load(); return elapsed;
                    }""", answer.headers["Location"])
                    timings["s3_playback_ready_ms"].append(latency)
                    for name, process in processes.items():
                        rss[name] = max(rss[name], process.memory_info().rss)
                # Playback through the full BASE_URL redirect path as used by new Audio().
                assert page.evaluate("""async url => {
                    const audio = new Audio(url);
                    await audio.play(); audio.pause(); return audio.duration > 0;
                }""", playback)
                resources = {name: {"max_sampled_rss_mib": round(rss[name] / 2**20, 1),
                                    "cpu_ms": round(cpu_ms(p) - cpu_start[name], 1)} for name,p in processes.items()}
                if bundle := os.getenv("TTS_ORIGINAL_VOICE_BUNDLE"):
                    page.goto(base + "/health/live?view=stage")
                    page.add_script_tag(path=bundle)
                    observed = page.evaluate("""async () => {
                        const NativeAudio = window.Audio, events = [];
                        window.Audio = function(src) {
                            const audio = new NativeAudio(src);
                            audio.addEventListener('playing', () => events.push('playing'));
                            audio.addEventListener('ended', () => events.push('ended'));
                            return audio;
                        };
                        const originalFetch = window.fetch;
                        let prefetch;
                        window.fetch = (...args) => (prefetch = originalFetch(...args));
                        LopHocChu.voice.rate = 1.25;
                        await new Promise(resolve => LopHocChu.voice.say('F: ^Xin chào', true, resolve));
                        const r = await prefetch;
                        return [events, r.redirected, r.status, (await r.blob()).size];
                    }""")
                    assert observed[:3] == [["playing", "ended"], True, 200] and observed[3] > 0
            finally:
                browser.close()
        records = [json.loads(s) for s in Path(env["TTS_TEST_METRICS"]).read_text().splitlines()][1:]
        assert len(records) == samples
        for key in records[0]:
            timings[key] = [r[key] for r in records]
        print(json.dumps({"samples": samples, "p50_p95_ms": {k: percentiles(v) for k,v in timings.items()},
                          "resources": resources}, indent=2))
