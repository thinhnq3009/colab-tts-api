import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .config import PIPELINE, chunk_seconds
from .media import blocking, extract_audio, extract_frames, extract_image, probe, probe_image, render, video_ocr_geometry

LOG = logging.getLogger(__name__)
YIELD = object()


class LeaseLost(RuntimeError):
    pass


def cue(text, start, end, source, language, **extra):
    return {"text": text.strip(), "start_ms": start, "end_ms": end,
            "source": source, "language": language, **extra}


def ocr_cue(lines, start, end, spec):
    return cue(" ".join(line["text"] for line in lines), start, end, "ocr", spec["source_language"],
               confidence=sum(line["confidence"] for line in lines)/len(lines), lines=lines, roi=spec["roi"])


def text_box(line, geometry):
    g = geometry
    scale_x = g["crop_width"] / g["scaled_width"]
    scale_y = g["crop_height"] / g["scaled_height"]
    polygon = [[max(0, min(g["width"], round(g["left"] + x * scale_x))),
                max(0, min(g["height"], round(g["top"] + y * scale_y)))] for x, y in line["polygon"]]
    if not polygon:
        return None
    xs, ys = zip(*polygon)
    x, y = min(xs), min(ys)
    width, height = max(xs) - x, max(ys) - y
    if not width or not height:
        return None
    return {"polygon": polygon, "box": {"x": x, "y": y, "width": width, "height": height},
            "text": line["text"], "confidence": line["confidence"]}


def merge_sources(ocr, stt):
    captions = []
    for row in ocr:
        if not row["text"]:
            continue
        previous = captions[-1] if captions else None
        if previous and previous["text"] == row["text"] and row["start_ms"] <= previous["end_ms"] + 200:
            previous["end_ms"] = row["end_ms"]
            previous["confidence"] = max(previous["confidence"], row["confidence"])
        else:
            captions.append(dict(row))
    covered = [dict(row, provenance=["ocr"]) for row in captions]
    for row in stt:
        if not row["text"]:
            continue
        overlapping = [item for item in captions if item["start_ms"] < row["end_ms"]
                       and item["end_ms"] > row["start_ms"]]
        duration = row["end_ms"] - row["start_ms"]
        coverage = sum(min(item["end_ms"], row["end_ms"])-max(item["start_ms"], row["start_ms"])
                       for item in overlapping)
        if coverage >= duration / 2:
            for item in covered:
                if item["source"] == "ocr" and item["start_ms"] < row["end_ms"] and item["end_ms"] > row["start_ms"]:
                    item["provenance"] = ["ocr", "stt"]
                    item["source_conflict"] = item["text"].casefold() != row["text"].casefold()
        else:
            # Give uncovered speech a slot bounded by adjacent captions.
            start, end = row["start_ms"], row["end_ms"]
            for item in overlapping:
                if item["start_ms"] - start >= end - item["end_ms"]:
                    end = min(end, item["start_ms"])
                else:
                    start = max(start, item["end_ms"])
            if end > start:
                covered.append(dict(row, start_ms=start, end_ms=end, provenance=["stt"]))
    ordered = sorted(covered, key=lambda item: item["start_ms"])
    return [dict(item, id=f"c{index:06d}") for index, item in enumerate(ordered)]


def missing_steps(keys, checkpoints, limit):
    return [key for key in keys if key not in checkpoints][:limit]


class Pipeline:
    def __init__(self, queue, storage, media, voices, translation, revisions):
        self.queue, self.storage, self.media = queue, storage, media
        self.voices, self.translation, self.revisions = voices, translation, revisions

    async def execute(self, claim, model=None, batch=1):
        kind = claim.stage["kind"]
        spec = claim.job["spec"]
        if spec["revisions"]["pipeline"] != PIPELINE or (
            kind in self.revisions and spec["revisions"].get(kind) != self.revisions[kind]
        ):
            raise ValueError("revision_unavailable")
        with TemporaryDirectory(prefix="uai-stage-", dir=os.getenv("UAI_SCRATCH")) as temp:
            return await getattr(self, kind)(claim, Path(temp), model, batch)

    async def read(self, ref, path):
        return await blocking(self.storage.json, ref, path)

    async def output(self, claim, path, name, value):
        return await blocking(self.storage.push_json, claim, path, name, value)

    async def checkpoint(self, claim, key, ref):
        if not await self.queue.checkpoint(claim, key, ref):
            raise LeaseLost()
        claim.stage.setdefault("checkpoints", {})[key] = ref

    async def prepare(self, claim, path, model, batch):
        spec = claim.job["spec"]
        async with self.media.get(spec["media"]) as media:
            content_type = spec["media"]["content_type"]
            if content_type.startswith("image/"):
                info = await blocking(probe_image, media, content_type)
                return await self.output(claim, path, "media", info)
            info = await blocking(probe, media)
        mode = spec["source_mode"]
        if (mode != "stt" and not info["video"]) or (mode != "ocr" and not info["audio"]):
            raise ValueError("missing_required_media_stream")
        return await self.output(claim, path, "media", info)

    async def ocr(self, claim, path, model, batch):
        spec = claim.job["spec"]
        if spec["media"]["content_type"].startswith("image/"):
            async with self.media.get(spec["media"]) as media:
                frame = await blocking(extract_image, media, path / "ocr.png", spec["roi"])
            lines, = await model.run({"paths": [str(frame)], "language": spec["source_language"]})
            rows = [ocr_cue(lines, 0, 1000, spec)] if lines else []
            return await self.output(claim, path, "segments", rows)
        return await self.source(claim, path, model, batch, ocr=True)

    async def stt(self, claim, path, model, batch):
        return await self.source(claim, path, model, batch, ocr=False)

    async def source(self, claim, path, model, batch, *, ocr):
        info = await self.read(claim.inputs["prepare"], path)
        spec, duration = claim.job["spec"], info["duration"]
        geometry = video_ocr_geometry(info["video"], spec["roi"]) if ocr else None
        size = 1000 * chunk_seconds(spec, "ocr" if ocr else "stt")
        keys = [str(start) for start in range(0, duration, size)]
        checkpoints = claim.stage.get("checkpoints", {})
        todo = missing_steps(keys, checkpoints, 1 if ocr else batch)
        if not ocr and len(todo) > 1 and duration-int(todo[-1]) < size//2:
            todo.pop()
        if todo:
            groups = {}
            async with self.media.get(spec["media"]) as media:
                for key in todo:
                    start = int(key)
                    seconds = min(size, duration-start)
                    if ocr:
                        groups[key] = await blocking(extract_frames, media, path, start, seconds, geometry)
                    else:
                        groups[key] = [await blocking(extract_audio, media, path / (key + ".wav"), start, seconds)]
            files = [str(file) for group in groups.values() for file in group]
            results = []
            for offset in range(0, len(files), batch):
                rows = await model.run({"paths": files[offset:offset+batch], "language": spec["source_language"]})
                if len(rows) != len(files[offset:offset+batch]):
                    raise ValueError("engine_output_count")
                results.extend(rows)
            for key, group in groups.items():
                start = int(key)
                rows, results = results[:len(group)], results[len(group):]
                if ocr:
                    for lines in rows:
                        for line in lines:
                            line["source_box"] = text_box(line, geometry)
                    segments = [
                        ocr_cue(lines, start+i*200, min(duration, start+(i+1)*200), spec)
                        for i, lines in enumerate(rows) if lines and start+i*200 < duration
                    ]
                else:
                    segments = [cue(row["text"], start, min(duration, start+size), "stt", row["language"])
                                for row in rows if row["text"].strip()]
                await self.checkpoint(claim, key, await self.output(claim, path, "chunk-"+key, segments))
            return YIELD
        segments = []
        for key in keys:
            segments.extend(await self.read(checkpoints[key], path))
        covered = sum(row["end_ms"]-row["start_ms"] for row in segments if row["text"])
        LOG.info("source_coverage engine=%s covered_ms=%d duration_ms=%d", claim.stage["kind"], covered, duration)
        output = await self.output(claim, path, "segments", segments)
        if ocr and all("source_box" in line for row in segments for line in row["lines"]):
            frames = [{"start_ms": row["start_ms"], "end_ms": row["end_ms"],
                       "regions": [line["source_box"] for line in row["lines"] if line["source_box"]]}
                      for row in segments]
            output["text_regions"] = await self.output(claim, path, "text-regions", {
                "schema_version": 1, "coordinate_space": "display_pixels_top_left", "sampling_fps": 5,
                "frame_width": geometry["width"], "frame_height": geometry["height"], "frames": frames,
            })
        return output

    async def join(self, claim, path, model, batch):
        sources = {kind: await self.read(ref, path) for kind, ref in claim.inputs.items()}
        rows = merge_sources(sources.get("ocr", []), sources.get("stt", []))
        if len(rows) > 1800:
            raise ValueError("cue_limit")
        if not rows and claim.job["spec"]["output"] == "video":
            raise ValueError("no_source_cues")
        return await self.output(claim, path, "transcript", rows)

    async def translate(self, claim, path, model, batch):
        cues = await self.read(claim.inputs["join"], path)
        result = []
        for start in range(0, len(cues), 12):
            key = str(start)
            previous = claim.stage.get("checkpoints", {}).get(key)
            if previous:
                rows = await self.read(previous, path)
            else:
                rows = await blocking(self.translation, cues[start:start+12], claim.job["spec"]["target_language"])
                await self.checkpoint(claim, key, await self.output(claim, path, "translate-"+key, rows))
            result.extend(rows)
        return await self.output(claim, path, "translation", result)

    async def tts(self, claim, path, model, batch):
        if claim.job["spec"]["output"] == "audio":
            text_path = await blocking(self.storage.pull, claim.job["spec"]["text_ref"], path / "input.txt")
            audio_path = path / "speech.mp3"
            report = await self.synthesize(claim, path, model, [{"text": text_path.read_text(encoding="utf-8"),
                                                                 "path": str(audio_path)}])
            result = await blocking(self.storage.push, claim, audio_path, "speech.mp3", "audio/mpeg")
            if report["parts"] > 1:
                result["warnings"] = [{"code": "text_split", "parts": report["parts"]}]
            return result
        cues = await self.read(claim.inputs["translate"], path)
        checkpoints = claim.stage.get("checkpoints", {})
        pending = [row for row in cues if row["id"] not in checkpoints]
        if not pending:
            return await self.output(claim, path, "audio-index", checkpoints)
        # Group by cue text size. Every slice is already scoped to one job and pinned voice.
        bucket = max(0, len(pending[0]["text"])-1) // 80
        todo = [row for row in pending if max(0, len(row["text"])-1)//80 == bucket][:batch]
        items = [{"text": row["text"], "path": str(path / (row["id"] + ".mp3"))} for row in todo]
        lengths = await self.synthesize(claim, path, model, items)
        for row, item, length in zip(todo, items, lengths):
            ref = await blocking(self.storage.push, claim, Path(item["path"]), row["id"] + ".mp3", "audio/mpeg")
            await self.checkpoint(claim, row["id"], {"audio": ref, "duration_ms": length})
        return YIELD

    async def synthesize(self, claim, path, model, items):
        await model.load()
        voice, profile = await self.voices.materialize(claim, path)
        if not await self.queue.renew(claim, int(os.getenv("UAI_LEASE_MS", "45000"))):
            raise LeaseLost()
        await self.voices.check(claim)
        options = claim.job["spec"].get("tts_options", {})
        request = {"cues": items, "voice": voice, "profile": profile, **options}
        if claim.job["spec"]["output"] == "audio":
            report = await model.run({**request, "standalone": True})
            if report.get("error"):
                raise ValueError(report["error"])
            return report
        lengths = await model.run(request)
        if len(lengths) != len(items):
            raise ValueError("tts_output_count")
        return lengths

    async def render(self, claim, path, model, batch):
        await self.voices.check(claim)
        spec = claim.job["spec"]
        cues = await self.read(claim.inputs["translate"], path)
        audio = await self.read(claim.inputs["tts"], path)
        info = await self.read(claim.inputs["prepare"], path)
        if set(audio) != {row["id"] for row in cues}:
            raise ValueError("missing_audio_cue")
        async with self.media.get(spec["media"]) as media:
            video, srt = await blocking(render, media, info["duration"], cues, audio, self.storage, path)
        artifact = await blocking(self.storage.push, claim, video, "dub.mp4", "video/mp4")
        if srt.stat().st_size:
            artifact["subtitles"] = await blocking(self.storage.push, claim, srt, "dub.srt", "application/x-subrip")
        artifact["duration_ms"] = info["duration"]
        return artifact
