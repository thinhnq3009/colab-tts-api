"""Model subprocess entry point. stdout is reserved for bounded JSON replies."""
import json
import os
import re
import sys
import traceback
import wave
from pathlib import Path

from .config import DEFAULT_ASR_REPO, cpu_runtime, qwen_options
from .model_cache import ModelCache


class PaddleEngine:
    def __init__(self, det, rec):
        from paddleocr import PaddleOCR

        self.model = PaddleOCR(
            text_detection_model_name="PP-OCRv5_server_det", text_detection_model_dir=str(det),
            text_recognition_model_name="PP-OCRv5_server_rec", text_recognition_model_dir=str(rec),
            use_doc_orientation_classify=False, use_doc_unwarping=False,
            use_textline_orientation=False, text_recognition_batch_size=1,
            device="cpu" if cpu_runtime() else "gpu:0",
        )

    def run(self, paths, language):
        responses = []
        for item in self.model.predict(paths):
            value = item.json["res"]
            lines = []
            for text, score, polygon in zip(value["rec_texts"], value["rec_scores"], value["rec_polys"]):
                lines.append({"text": text, "confidence": float(score), "polygon": polygon})
            lines.sort(key=lambda line: (min(p[1] for p in line["polygon"]), min(p[0] for p in line["polygon"])))
            responses.append(lines)
        return responses

    def warm(self, path):
        from PIL import Image, ImageDraw

        image = path / "warm.png"
        fixture = Image.new("RGB", (256, 128), "white")
        ImageDraw.Draw(fixture).text((20, 40), "OCR warmup", fill="black", font_size=32)
        fixture.save(image)
        self.run([str(image)], None)


class QwenEngine:
    def __init__(self, root):
        import torch
        from qwen_asr import Qwen3ASRModel

        self.model = Qwen3ASRModel.from_pretrained(
            str(root), **qwen_options(torch),
            max_inference_batch_size=int(os.getenv("UAI_STT_BATCH", "2")), max_new_tokens=256,
        )

    def run(self, paths, language, window=None):
        languages = {"vi": "Vietnamese", "zh": "Chinese", "en": "English", "ja": "Japanese",
                     "ko": "Korean", "fr": "French", "es": "Spanish", "de": "German"}
        hint = None if language in {None, "auto"} else languages.get(language, language)
        if window is not None:
            from .long_audio import ChineseSpeech
            if not hasattr(self, "speech"):
                self.speech = ChineseSpeech(self.model, ModelCache())
            return self.speech.run(paths[0], language=hint, **window)
        return [{"text": row.text, "language": row.language}
                for row in self.model.transcribe(audio=paths, language=hint)]

    def warm(self, path):
        audio = path / "warm.wav"
        with wave.open(str(audio), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(bytes(32000))
        self.run([str(audio)], None)


class RequestError(ValueError):
    """Only explicit, isolated validation failures may keep the child alive."""


class TTSEngine:
    custom_slug = None
    custom_model = None

    def __init__(self, cache):
        from worker.config import WorkerSettings
        from worker.model import CODEC_REPO, MODEL_FILES, _VieNeuModel

        settings = WorkerSettings.from_env()
        if settings.universal_cpu:
            from worker.onnx_assets import prepare
            os.environ["VIENEU_ONNX_CACHE"] = str(cache.local / "hf")
            prepare(cache)
        else:
            if settings.model_device == "cpu":
                raise ValueError("Use UAI_DEVICE=cpu for Universal CPU inference")
            cache.hf(settings.model, settings.model_revision, MODEL_FILES)
            cache.hf(CODEC_REPO, settings.codec_revision, ["*.json", "*.py", "*.safetensors"])
        os.environ["HF_HUB_CACHE"] = str(cache.local / "hf")
        os.environ["HF_HUB_OFFLINE"] = "1"
        # huggingface_hub can already be imported by cache preparation.
        import huggingface_hub.constants
        huggingface_hub.constants.HF_HUB_OFFLINE = True
        huggingface_hub.constants.HF_HUB_CACHE = os.environ["HF_HUB_CACHE"]
        self.model = _VieNeuModel(settings)
        self.settings = settings

    def custom(self, slug):
        from worker.model import _VieNeuModel
        from . import review

        if self.custom_slug != slug:
            path = review.model_path(slug)
            if not path:
                raise RequestError("voice_unavailable")
            # Keep the base model for clones, plus at most one merged checkpoint.
            if self.custom_model is not None:
                self.custom_model.close()
                self.custom_slug = self.custom_model = None
            model = _VieNeuModel._load_cuda(self.settings, path)
            if review.VOICES[slug]["preset"] not in {key for _, key in model.list_preset_voices()}:
                model.close()
                raise RequestError("missing_voice_preset")
            self.custom_slug, self.custom_model = slug, model
        return self.custom_model

    def run(self, cues, voice, profile=None, pitch=1.06, encoder_revision=None, standalone=False):
        import numpy as np
        from worker.audio import AudioError, encode_mp3
        from worker.profile_cache import deserialize_profile
        from . import review

        if encoder_revision is not None and encoder_revision != self.settings.encoder_revision:
            raise RequestError("encoder_revision_unavailable")
        custom = None
        if profile:
            try:
                voice = deserialize_profile(Path(profile).read_bytes())
            except ValueError as error:
                raise RequestError("invalid_voice_profile") from error
        elif voice in review.VOICES:
            custom = self.custom(voice)
            info = review.VOICES[voice]
            pitch = info["pitch"]
        elif voice in self.settings.voices:
            voice = self.settings.voices[voice]
        else:
            raise RequestError("voice_unavailable")

        samples = []
        for cue in cues:
            if not cue["text"].strip():
                raise RequestError("empty_tts_input")
            if custom is not None:
                waveform = custom.infer(cue["text"], voice=info["preset"], temperature=info["temperature"],
                                        use_ref_codes=False, max_new_frames=self.settings.max_new_frames,
                                        max_chars=self.settings.max_chunk_chars)
                rate = custom.sample_rate
            else:
                waveform = self.model.synthesize(cue["text"], voice)
                rate = self.model.sample_rate
            if not np.isfinite(waveform).all() or not np.any(waveform):
                raise RequestError("invalid_tts_waveform")
            # The 45s limit is for individual video cues, not standalone /v1/tts.
            limit = self.settings.max_audio_seconds if standalone else 45
            if len(waveform) > rate * limit:
                raise RequestError("tts_audio_too_long")
            try:
                encode_mp3(waveform, rate, Path(cue["path"]), speed=1, gain=1, pitch=pitch,
                           timeout_ms=self.settings.ffmpeg_timeout_ms, max_seconds=limit,
                           max_bytes=self.settings.max_audio_bytes if standalone else 2 * 1024 * 1024)
            except AudioError as error:
                raise RequestError("tts_encode_failed") from error
            samples.append(round(1000 * len(waveform) / rate))
        return samples

    def warm(self, path):
        self.run([{"text": "Xin chào.", "path": str(path / "warm.mp3")}], "truc-ly")

    def enroll(self, reference, denoise, destination):
        from worker.profile_cache import serialize_profile

        profile = self.model.enroll_reference(Path(reference), denoise)
        Path(destination).write_bytes(serialize_profile(profile))
        return True


def failure(error, code, fatal):
    # No input text, exception messages, locals or absolute paths on the wire.
    cause = error.__cause__ if error.__cause__ and error.__cause__.__traceback__ else error
    frame = traceback.extract_tb(cause.__traceback__)[-1]
    return {"error": code, "fatal": fatal, "exception": type(cause).__name__,
            "location": f"{Path(frame.filename).name}:{frame.lineno}:{frame.name}"}


def main():
    kind, revision, scratch = sys.argv[1:]
    # Suppress third-party output, including logs that may include inference inputs.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as channel, open(os.devnull, "w") as null:
        os.dup2(null.fileno(), sys.stdout.fileno())
        os.dup2(null.fileno(), sys.stderr.fileno())

        def reply(value):
            channel.write(json.dumps(value, ensure_ascii=True, allow_nan=False) + "\n")
            channel.flush()

        try:
            cache = ModelCache()
            if kind == "ocr":
                engine = PaddleEngine(*cache.ocr(revision))
            elif kind == "stt":
                engine = QwenEngine(cache.hf(DEFAULT_ASR_REPO, revision, ["*.json", "*.txt", "*.safetensors"]))
            else:
                engine = TTSEngine(cache)
            engine.warm(Path(scratch))
            reply({"ready": True})
            for line in sys.stdin:
                request = json.loads(line)
                try:
                    if kind == "tts" and "enroll" in request:
                        reply({"result": engine.enroll(**request["enroll"])})
                    else:
                        reply({"result": engine.run(**request)})
                except RequestError as error:
                    reply(failure(error, str(error), False))
        except Exception as error:
            marker = re.sub(r"[^a-z]", "", (str(error) + " " + type(error).__name__).lower())
            oom = "outofmemory" in marker or "resourceexhausted" in marker
            oom_code = "cpu_oom" if cpu_runtime() else "cuda_oom"
            reply(failure(error, oom_code if oom else "engine_failure", True))


if __name__ == "__main__":
    main()
