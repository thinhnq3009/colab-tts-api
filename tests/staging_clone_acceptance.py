"""Exercise both denoise modes on a staging deployment with an authorized recording."""

import argparse
import hashlib
import json
import os
import ssl
import time
from pathlib import Path
from uuid import uuid4

import httpx

from deployment_acceptance import PROMPTS, ProbeFailure, require, summary


def check(response, expected, stage):
    require(response.status_code in expected, f"{stage} HTTP {response.status_code}")
    return response


def enroll(http, api, admin, sample, mime, denoise, ids):
    started = time.monotonic()
    metadata = {
        "name": f"Acceptance {uuid4().hex[:8]}", "content_type": mime,
        "size_bytes": len(sample), "sha256": hashlib.sha256(sample).hexdigest(),
        "denoise": denoise, "consent_confirmed": True,
    }
    response = check(http.post(api + "/voices/clone", json=metadata, headers={
        **admin, "Idempotency-Key": uuid4().hex,
    }), {201}, "init").json()
    voice = response["id"]
    ids.append(voice)
    upload = response["upload"]
    check(http.post(upload["url"], data=upload["fields"],
                    files={"file": ("reference", sample, mime)}), {200, 201, 204}, "S3 upload")
    check(http.post(f"{api}/voices/{voice}/complete", headers=admin), {202}, "complete")
    while time.monotonic() - started < 240:
        status = check(http.get(f"{api}/voices/{voice}", headers=admin), {200}, "poll")
        state = status.json()["status"]
        if state == "ready":
            return voice, round((time.monotonic() - started) * 1000)
        require(state in {"queued", "cloning"}, f"Enrollment ended in {state}")
        time.sleep(min(5, max(1, int(status.headers.get("Retry-After", "2")))))
    raise ProbeFailure("Enrollment polling timed out")


def playback(http, api, headers, voice, samples, audio_path):
    misses, hits = [], []
    run = uuid4().int % 1_000_000
    for i in range(samples):
        params = {"v": voice, "text": f"{PROMPTS[i % len(PROMPTS)]} Mẫu {run + i}."}
        for expectation, timings in (("MISS", misses), ("HIT", hits)):
            start = time.monotonic()
            r = check(http.get(api, params=params, headers=headers), {302}, "playback")
            timings.append((time.monotonic() - start) * 1000)
            require(r.headers.get("X-TTS-Cache") == expectation, "Unexpected audio cache state")
            if i == 0 and expectation == "MISS":
                media = check(http.get(r.headers["Location"]), {200}, "signed GET")
                require(media.headers.get("Content-Type") == "audio/mpeg" and media.content, "Invalid media")
                with audio_path.open("xb") as stream:
                    stream.write(media.content)
    return {"audio_miss": summary(misses), "audio_hit": summary(hits)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--consent-confirmed", action="store_true", required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New private directory for listening samples")
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--ca", help="Optional staging CA bundle")
    args = parser.parse_args()
    require(args.base_url.startswith("https://"), "Staging URL must use HTTPS")
    require(1 <= args.samples <= 100, "Choose 1 to 100 samples per voice")
    mime = {".wav": "audio/wav", ".mp3": "audio/mpeg"}.get(args.reference.suffix.lower())
    require(mime and 0 < args.reference.stat().st_size <= 10 * 1024**2, "Expected WAV/MP3 up to 10 MiB")
    sample = args.reference.read_bytes()
    admin = {"Authorization": "Bearer " + os.environ["TTS_VOICE_CLONE_ADMIN_SECRET"]}
    playback_headers = {"Authorization": "Bearer " + os.environ["TTS_API_KEY"]}
    args.output_dir.mkdir(mode=0o700)
    api = args.base_url.rstrip("/") + "/api/tts"
    report, ids = {}, []
    with httpx.Client(verify=ssl.create_default_context(cafile=args.ca), timeout=15, trust_env=False) as http:
        try:
            for denoise in (False, True):
                label = "denoised" if denoise else "original"
                voice, elapsed = enroll(http, api, admin, sample, mime, denoise, ids)
                report[label] = {"init_to_ready_ms": elapsed, **playback(
                    http, api, playback_headers, voice, args.samples, args.output_dir / (label + ".mp3"),
                )}
        finally:
            failed_deletions = []
            for voice in ids:
                try:
                    check(http.delete(f"{api}/voices/{voice}", headers=admin), {204}, "delete")
                except (httpx.HTTPError, ProbeFailure):
                    failed_deletions.append(voice)
            require(not failed_deletions, "Manual staging cleanup required for " + ", ".join(failed_deletions))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except httpx.HTTPError as exc:
        raise SystemExit(f"Staging request failed ({type(exc).__name__})") from None
    except ProbeFailure as exc:
        raise SystemExit(str(exc)) from None
