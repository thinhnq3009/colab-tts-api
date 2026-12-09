import asyncio
import json
import logging
import shutil
import subprocess
import wave
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

from .config import MAX_BYTES, MAX_SECONDS

LOG = logging.getLogger(__name__)


def command(args, *, timeout=120, capture=False):
    return subprocess.run(
        args, timeout=timeout, check=True, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
    ).stdout


def ffmpeg(*args, timeout=120):
    command(["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y",
             "-protocol_whitelist", "file,pipe", "-format_whitelist",
             "mov,matroska,webm,wav,mp3,flac,ogg,s16le,png_pipe,jpeg_pipe",
             "-threads", "2", "-filter_threads", "2",
             *map(str, args)], timeout=timeout)


def probe(path):
    data = json.loads(command(
        ["ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe",
         "-format_whitelist", "mov,matroska,webm,wav,mp3,flac,ogg", "-show_entries",
         "format=duration,format_name:stream=codec_type,width,height:stream_side_data=rotation",
         "-of", "json", str(path)],
        timeout=30, capture=True,
    ))
    duration = round(1000 * float(data["format"]["duration"]))
    if not 0 < duration <= MAX_SECONDS * 1000:
        raise ValueError("input_duration")
    formats = set(data["format"]["format_name"].split(","))
    if not formats.intersection({"mov", "matroska", "webm", "wav", "mp3", "flac", "ogg"}):
        raise ValueError("unsupported_media")
    video = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    if video and not (0 < video["width"] <= 3840 and 0 < video["height"] <= 2160):
        raise ValueError("media_dimensions")
    return {"duration": duration, "video": video,
            "audio": any(s["codec_type"] == "audio" for s in data["streams"])}


def probe_image(path, content_type):
    data = json.loads(command(
        ["ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe", "-format_whitelist", "png_pipe,jpeg_pipe",
         "-show_entries", "stream=codec_name,width,height", "-of", "json", str(path)], timeout=15, capture=True,
    ))
    image, = data["streams"]
    codecs = {"image/png": "png", "image/jpeg": "mjpeg"}
    if image["codec_name"] != codecs[content_type] or not (
        1 <= image["width"] <= 8192 and 1 <= image["height"] <= 8192 and image["width"] * image["height"] <= 25000000
    ):
        raise ValueError("invalid_image")
    return {"image": image}


def extract_image(media, path, roi):
    x, y, width, height = roi
    filters = (f"crop=max(1\\,iw*{width}):max(1\\,ih*{height}):iw*{x}:ih*{y},"
               "scale='min(2560,iw)':'min(2560,ih)':force_original_aspect_ratio=decrease")
    ffmpeg("-i", media, "-frames:v", "1", "-vf", filters, path, timeout=30)
    return path


class MediaCache:
    """Bounded, verified SSD copy shared across GPU slices."""
    def __init__(self, root, storage, minimum_free):
        self.root, self.storage, self.minimum_free = root, storage, minimum_free
        self.entries = OrderedDict()
        self.lock = asyncio.Lock()

    @asynccontextmanager
    async def get(self, ref):
        key = ref["sha256"]
        async with self.lock:
            if key not in self.entries:
                for cached, (_, pins) in list(self.entries.items()):
                    if len(self.entries) < 4 and shutil.disk_usage(self.root).free >= ref["size"] + self.minimum_free:
                        break
                    if pins == 0:
                        (self.root / cached).unlink()
                        del self.entries[cached]
                if len(self.entries) >= 4 or shutil.disk_usage(self.root).free < ref["size"] + self.minimum_free:
                    raise OSError("media_cache_capacity")
                partial = self.root / (key + ".partial")
                try:
                    await blocking(self.storage.pull, ref, partial)
                    partial.replace(self.root / key)
                finally:
                    partial.unlink(missing_ok=True)
                self.entries[key] = [self.root / key, 0]
            entry = self.entries[key]
            self.entries.move_to_end(key)
            entry[1] += 1
        try:
            yield entry[0]
        finally:
            entry[1] -= 1


async def blocking(func, *args, **kwargs):
    # Hold staging paths until the underlying FFmpeg/S3 call returns.
    task = asyncio.create_task(asyncio.to_thread(func, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.gather(task, return_exceptions=True)
        raise


def video_ocr_geometry(video, roi):
    width, height = video["width"], video["height"]
    rotation = next((entry["rotation"] for entry in video.get("side_data_list", []) if "rotation" in entry), 0)
    if abs(rotation) % 180 == 90:
        width, height = height, width
    x, y, w, h = roi
    left, top = min(width - 1, int(x * width)), min(height - 1, int(y * height))
    crop_width = min(width - left, max(1, round(w * width)))
    crop_height = min(height - top, max(1, round(h * height)))
    scaled_width = min(1280, crop_width)
    scaled_height = max(1, round(crop_height * scaled_width / crop_width))
    return {"width": width, "height": height, "left": left, "top": top,
            "crop_width": crop_width, "crop_height": crop_height,
            "scaled_width": scaled_width, "scaled_height": scaled_height}


def extract_frames(media, directory, start, duration, geometry):
    crop = ("crop={crop_width}:{crop_height}:{left}:{top}:exact=1,fps=5,"
            "scale={scaled_width}:{scaled_height}").format(**geometry)
    ffmpeg("-ss", start/1000, "-i", media, "-t", duration/1000, "-an", "-vf", crop,
           "-start_number", "0", directory / "frame-%03d.png", timeout=90)
    return sorted(directory.glob("frame-*.png"))


def extract_audio(media, path, start, duration):
    ffmpeg("-ss", start/1000, "-i", media, "-t", duration/1000, "-vn",
           "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", path, timeout=60)
    return path


def srt_time(ms):
    seconds, fraction = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02},{fraction:03}"


def render(media, duration, cues, audio, storage, directory):
    track = directory / "dub.wav"
    subtitles = directory / "dub.srt"
    sample_rate = 24000
    position = 0
    overrun = 0
    with subtitles.open("w", encoding="utf-8") as srt, wave.open(str(track), "wb") as wav:
        wav.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))

        def silence(frames):
            while frames > 0:
                block = min(frames, sample_rate)
                wav.writeframesraw(bytes(block*2))
                frames -= block

        for index, cue in enumerate(cues):
            start, end = cue["start_ms"], cue["end_ms"]
            if index+1 < len(cues):
                end = min(end, cues[index+1]["start_ms"])
            end = min(end, duration)
            offset, slot = start * 24, (end - start) * 24
            if slot <= 0 or offset < position:
                raise ValueError("invalid_render_timeline")
            source = storage.pull(audio[cue["id"]]["audio"], directory / "cue.mp3")
            raw, decoded = directory / "cue.pcm", directory / "decoded.pcm"
            ffmpeg("-i", source, "-ar", sample_rate, "-ac", 1, "-f", "s16le", decoded, timeout=30)
            ratio = max(1, min(1.25, decoded.stat().st_size / (slot * 2)))
            ffmpeg("-f", "s16le", "-ar", sample_rate, "-ac", 1, "-i", decoded,
                   "-af", f"atempo={ratio}", "-f", "s16le", raw, timeout=30)
            overrun += raw.stat().st_size > (slot * 2 + 480)
            with raw.open("rb") as handle:
                payload = handle.read(slot * 2)
            silence(offset - position)
            wav.writeframesraw(payload)
            position = offset + len(payload)//2
            text = cue["text"].replace("\n", " ").replace("\r", " ")
            srt.write(f"{index+1}\n{srt_time(start)} --> {srt_time(end)}\n{text}\n\n")
        silence(duration*24 - position)
    output = directory / "dub.mp4"
    ffmpeg("-i", media, "-i", track, "-map", "0:v:0", "-map", "1:a:0", "-map_metadata", "-1",
           "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac",
           "-movflags", "+faststart", "-t", duration/1000, "-fs", MAX_BYTES+1, output, timeout=1800)
    result = probe(output)
    if not result["audio"] or not result["video"] or abs(result["duration"]-duration) > 300:
        raise ValueError("invalid_render_output")
    LOG.info("render_quality cues=%d audio_overruns=%d duration_ms=%d", len(cues), overrun, duration)
    return output, subtitles
