"""Model subprocess entry point. stdout is reserved for bounded JSON replies."""
import json
import os
import re
import sys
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


class ReviewModel:
    def __init__(self, settings):
        from worker.model import _VieNeuModel
        from .review import PRESET
        self.settings = settings
        self.model = _VieNeuModel._load_cuda(settings, os.environ["UAI_REVIEW_MODEL"])
        self.sample_rate = self.model.sample_rate
        if PRESET not in dict(self.model.list_preset_voices()).values():
            self.model.close()
            raise RuntimeError("Missing review preset")

    def synthesize(self, text, voice):
        return self.model.infer(text, voice=voice, temperature=0.75, use_ref_codes=False,
                                max_new_frames=self.settings.max_new_frames,
                                max_chars=self.settings.max_chunk_chars)


class TTSEngine:
    review_model = None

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

    def run(self, cues, voice, profile=None, pitch=1.06, encoder_revision=None):
        import numpy as np
        from worker.audio import encode_mp3
        from worker.profile_cache import deserialize_profile

        from . import review
        model = self.model
        if profile:
            voice = deserialize_profile(Path(profile).read_bytes())
        elif voice == review.SLUG:
            if not review.enabled():
                raise ValueError("review_model_unavailable")
            if self.review_model is None:
                self.review_model = ReviewModel(self.settings)
            model, voice, pitch = self.review_model, review.PRESET, 1.0
        else:
            voice = self.settings.voices[voice]
        if encoder_revision is not None and encoder_revision != self.settings.encoder_revision:
            raise ValueError("encoder_revision_unavailable")
        samples = []
        for cue in cues:
            waveform = model.synthesize(cue["text"], voice)
            if not np.isfinite(waveform).all():
                raise ValueError("invalid_tts_waveform")
            encode_mp3(waveform, model.sample_rate, Path(cue["path"]), speed=1, gain=1,
                       pitch=pitch, timeout_ms=self.settings.ffmpeg_timeout_ms,
                       max_seconds=45, max_bytes=2 * 1024 * 1024)
            samples.append(round(1000 * len(waveform) / model.sample_rate))
        return samples

    def warm(self, path):
        self.run([{"text": "Xin chào.", "path": str(path / "warm.mp3")}], "truc-ly")

    def enroll(self, reference, denoise, destination):
        from worker.profile_cache import serialize_profile

        profile = self.model.enroll_reference(Path(reference), denoise)
        Path(destination).write_bytes(serialize_profile(profile))
        return True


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
                if kind == "tts" and "enroll" in request:
                    reply({"result": engine.enroll(**request["enroll"])})
                else:
                    reply({"result": engine.run(**request)})
        except Exception as error:
            marker = re.sub(r"[^a-z]", "", (str(error) + " " + type(error).__name__).lower())
            oom = "outofmemory" in marker or "resourceexhausted" in marker
            oom_code = "cpu_oom" if cpu_runtime() else "cuda_oom"
            reply({"error": oom_code if oom else "engine_failure"})


if __name__ == "__main__":
    main()
