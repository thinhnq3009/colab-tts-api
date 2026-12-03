"""Run the original game voice bundle through an isolated same-origin gateway."""

import argparse
import json
import os
import re
import ssl
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from playwright.sync_api import Error, sync_playwright


PROXY_HEADERS = ("Location", "Content-Type", "Cache-Control", "Retry-After", "X-TTS-Cache", "X-Request-Id")


def gateway(backend, base_url, api_key, observed):
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    class Gateway(BaseHTTPRequestHandler):
        def do_GET(self):
            output = b""
            if self.path == "/?view=stage":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                output = b"<!doctype html><title>Stage acceptance probe</title>"
            elif self.path.startswith("/api/tts?"):
                try:
                    response = backend.get(base_url + self.path, headers=headers)
                except httpx.HTTPError:
                    self.send_error(502)
                    return
                observed[(response.status_code, response.headers.get("X-TTS-Cache", ""))] += 1
                self.send_response(response.status_code)
                for key in PROXY_HEADERS:
                    if value := response.headers.get(key):
                        self.send_header(key, value)
                output = response.content
            else:
                self.send_response(404)
            self.send_header("Content-Length", str(len(output)))
            self.end_headers()
            try:
                self.wfile.write(output)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    return Gateway


PLAY = """async cue => {
    const NativeAudio = window.Audio, originalFetch = window.fetch;
    const events = [], start = performance.now();
    let prefetch, playingMs, duration;
    window.Audio = function(src) {
        const audio = new NativeAudio(src);
        audio.addEventListener('playing', () => {
            events.push('playing');
            playingMs = performance.now() - start;
            duration = audio.duration;
        });
        audio.addEventListener('ended', () => events.push('ended'));
        audio.addEventListener('error', () => events.push('error'));
        return audio;
    };
    window.fetch = (...args) => (prefetch = originalFetch(...args));
    LopHocChu.voice.rate = 1.25;
    await Promise.race([
        new Promise(resolve => LopHocChu.voice.say('F: ^' + cue, true, resolve)),
        new Promise((_, reject) => setTimeout(() => reject(Error('browser playback timeout')), 12000))
    ]);
    const r = await prefetch;
    const bytes = (await r.blob()).size;
    return {events, playingMs, duration, redirected: r.redirected, status: r.status,
            mime: r.headers.get('Content-Type'), bytes};
}"""


def verify_playback(args, address):
    s3_statuses = Counter()
    authorization_on_s3 = False

    def observe(response):
        nonlocal authorization_on_s3
        hostname = urlsplit(response.url).hostname or ""
        if hostname.endswith(".amazonaws.com"):
            s3_statuses[response.status] += 1
            authorization_on_s3 |= "authorization" in response.request.all_headers()

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.chrome,
                                             args=["--autoplay-policy=no-user-gesture-required"])
        try:
            page = browser.new_page()
            page.on("response", observe)
            page.goto(address)
            page.add_script_tag(path=str(args.voice_bundle))
            result = page.evaluate(PLAY, "Xin chào. Kiểm tra phát âm " + args.run_id)
        finally:
            browser.close()
    result["s3_statuses"] = s3_statuses
    result["authorization_on_s3"] = authorization_on_s3
    success = (
        result["events"] == ["playing", "ended"]
        and result["status"] == 200
        and result["redirected"]
        and result["mime"] == "audio/mpeg"
        and result["bytes"] > 0
        and result["duration"] > 0
        and 200 in s3_statuses
        and 206 in s3_statuses
        and not authorization_on_s3
    )
    return result, success


def main(args):
    tls = ssl.create_default_context()
    tls.load_verify_locations(cafile=args.ca_file)
    observed = Counter()
    with httpx.Client(verify=tls, timeout=7, trust_env=False, follow_redirects=False) as backend:
        handler = gateway(backend, args.base_url.rstrip("/"), os.getenv("TTS_PROBE_API_KEY"), observed)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as proxy:
            thread = Thread(target=proxy.serve_forever, daemon=True)
            thread.start()
            try:
                data, success = verify_playback(args, f"http://127.0.0.1:{proxy.server_port}/?view=stage")
            finally:
                proxy.shutdown()
                thread.join()
    data["backend_statuses"] = {f"{status} {cache}".strip(): count for (status, cache), count in observed.items()}
    data["run_id"] = args.run_id
    data["success"] = success and bool(observed[(302, "MISS")])
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--ca-file", type=Path, required=True)
    parser.add_argument("--voice-bundle", type=Path, required=True)
    parser.add_argument("--chrome")
    parser.add_argument("--run-id", default=uuid4().hex[:8])
    args = parser.parse_args()
    url = urlsplit(args.base_url)
    if url.scheme != "https" or not url.hostname or url.username or url.password or url.path not in ("", "/") or url.query or url.fragment:
        parser.error("base URL must be an HTTPS origin")
    if not re.fullmatch(r"[A-Za-z0-9-]{1,32}", args.run_id):
        parser.error("run ID must contain 1–32 letters, digits or hyphens")
    try:
        result = main(args)
    except (Error, OSError, ValueError) as error:
        result = {"success": False, "error_type": type(error).__name__}
    print(json.dumps(result, indent=2))
    raise SystemExit(not result["success"])
