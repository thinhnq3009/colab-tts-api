import json
import multiprocessing
import os
import signal
from dataclasses import dataclass
from functools import partial
from importlib.metadata import distribution
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from .config import WorkerSettings
from .onnx_assets import ONNX_MODEL_SUBDIR, cache_dir, pinned_model, verify_pinned_codec
from .profile_cache import VoiceProfile, validate_profile


CODEC_REPO = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano"
MODEL_FILES = [
    "config.json", "speaker_encoder.onnx", "denoiser.onnx", "voices_v3_turbo.json",
    "update/config.json", "update/model.safetensors", "update/special_tokens_map.json",
    "update/tokenizer.json", "update/tokenizer_config.json",
]


class EngineUnavailable(RuntimeError):
    """The model process died or exceeded its hard timeout."""


@dataclass(frozen=True)
class _SynthesizeRequest:
    text: str
    voice: str | VoiceProfile


@dataclass(frozen=True)
class _EnrollRequest:
    wav_path: Path
    denoise: bool


class _VieNeuModel:
    def __init__(self, settings: WorkerSettings) -> None:
        direct_url = json.loads(distribution("vieneu").read_text("direct_url.json") or "{}")
        if direct_url.get("vcs_info", {}).get("commit_id") != settings.runtime_revision:
            raise RuntimeError("Installed VieNeu Git commit does not match VIENEU_RUNTIME_REVISION")

        self.settings = settings
        if settings.model_device == "cpu":
            self.model = self._load_cpu(settings)
        else:
            self.model = self._load_cuda(settings)
        presets = {voice for _, voice in self.model.list_preset_voices()}
        if set(settings.voices.values()) - presets:
            self.model.close()
            raise RuntimeError("Configured VieNeu voice preset is missing from the pinned model")
        self.sample_rate = self.model.sample_rate

    @staticmethod
    def _load_cpu(settings: WorkerSettings):
        # This runs at startup in the spawned model child, before Hugging Face imports.
        cache = cache_dir()
        os.environ["HF_HUB_CACHE"] = str(cache)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from vieneu import Vieneu

        model_path = pinned_model(cache, settings.model, settings.model_revision.lower())
        verify_pinned_codec(cache)
        return Vieneu(
            mode="v3turbo", backbone_repo=str(model_path), onnx_dir=str(model_path / ONNX_MODEL_SUBDIR),
            device="cpu", backend="onnx", precision="fp32", threads=settings.onnx_threads,
            babble_retries=settings.babble_retries,
        )

    @staticmethod
    def _load_cuda(settings: WorkerSettings, model_path=None):
        import torch
        from huggingface_hub import snapshot_download
        from vieneu import Vieneu
        from transformers.utils import logging as transformers_logging

        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA runtime is required for this VieNeu model configuration")
        transformers_logging.set_verbosity_error()
        model_path = model_path or snapshot_download(
            settings.model, revision=settings.model_revision, allow_patterns=MODEL_FILES,
        )
        codec_path = snapshot_download(
            CODEC_REPO, revision=settings.codec_revision,
            allow_patterns=["*.json", "*.py", "*.safetensors"],
        )
        # MOSS loads its Python model class from the operator-configured immutable snapshot.
        trust_value = os.environ.get("VIENEU_TRUST_REMOTE_CODE")
        os.environ["VIENEU_TRUST_REMOTE_CODE"] = "1"
        try:
            return Vieneu(
                mode="v3turbo", backbone_repo=model_path, moss_tokenizer=codec_path,
                device=settings.model_device, backend="pytorch",
                max_batch_size=settings.max_batch_size, max_streams=1,
                babble_retries=settings.babble_retries,
            )
        finally:
            if trust_value is None:
                os.environ.pop("VIENEU_TRUST_REMOTE_CODE", None)
            else:
                os.environ["VIENEU_TRUST_REMOTE_CODE"] = trust_value

    def synthesize(self, text: str, voice: str | VoiceProfile) -> np.ndarray:
        if not isinstance(voice, str):
            if self.settings.model_device == "cpu" and not self.settings.universal_cpu:
                raise ValueError("Voice cloning requires CUDA")
            validate_profile(voice)
        return self.model.infer(
            text, voice=voice, apply_watermark=False,
            max_new_frames=self.settings.max_new_frames,
            max_chars=self.settings.max_chunk_chars,
        )

    def enroll_reference(self, path: Path, denoise: bool) -> VoiceProfile:
        if self.settings.model_device == "cpu" and not self.settings.universal_cpu:
            raise ValueError("Voice cloning requires CUDA")
        # The SDK normally writes its trimmed WAV in a shared cache directory.
        # Route this intermediate into the caller's private job directory, which
        # the parent can remove even if a hard timeout terminates this process.
        original_preclean = self.model._preclean_reference_audio
        self.model._preclean_reference_audio = partial(
            original_preclean, out_path=str(path.with_name("sdk-reference.wav")),
        )
        try:
            embedding, codes = self.model.encode_reference(path, denoise=denoise)
        finally:
            del self.model._preclean_reference_audio
        if embedding is None or codes is None:
            raise ValueError("VieNeu did not return a complete voice profile")
        discrete_codes = np.asarray(codes)
        if discrete_codes.dtype.kind not in {"i", "u"}:
            raise ValueError("VieNeu reference codes must be integers")
        return validate_profile({
            "speaker_emb": np.asarray(embedding, dtype="<f4"),
            "codes": discrete_codes.astype("<i8", copy=False),
        })

    def close(self) -> None:
        self.model.close()


def _model_server(pipe: Connection, settings: WorkerSettings) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    model = None
    try:
        model = _VieNeuModel(settings)
        pipe.send(("ready", model.sample_rate))
        while True:
            request = pipe.recv()
            if request is None:
                break
            try:
                if isinstance(request, _SynthesizeRequest):
                    samples = model.synthesize(request.text, request.voice)
                    if samples.size > model.sample_rate * settings.max_audio_seconds:
                        raise ValueError("Waveform exceeds the configured limit")
                    pipe.send(("audio", samples))
                elif isinstance(request, _EnrollRequest):
                    profile = model.enroll_reference(request.wav_path, request.denoise)
                    pipe.send(("profile", profile))
                else:
                    raise ValueError("Unknown model operation")
            except Exception as error:
                # A runtime failure requires the worker supervisor to restart the model process.
                if isinstance(error, RuntimeError):
                    pipe.send(("model_unavailable", type(error).__name__))
                    return
                pipe.send(("operation_error", type(error).__name__))
    except Exception as error:
        try:
            pipe.send(("model_unavailable", type(error).__name__))
        except (OSError, EOFError):
            pass
    finally:
        if model is not None:
            model.close()
        pipe.close()


class VieNeuEngine:
    """One isolated, warmed model with a hard inference timeout."""

    def __init__(self, settings: WorkerSettings) -> None:
        self.settings = settings
        ctx = multiprocessing.get_context("spawn")
        self._pipe, child = ctx.Pipe()
        self._process = ctx.Process(target=_model_server, args=(child, settings), daemon=True)
        try:
            self._process.start()
            child.close()
            status, result = self._receive(settings.model_startup_ms)
            if status != "ready" or type(result) is not int or result < 1:
                raise EngineUnavailable(f"VieNeu startup failed ({result})")
            self.sample_rate = result
        except BaseException:
            child.close()
            self._shutdown(graceful=False)
            raise

    def _receive(self, timeout_ms: int) -> tuple:
        try:
            if self._pipe.poll(timeout_ms / 1_000):
                message = self._pipe.recv()
                if not isinstance(message, tuple) or len(message) != 2 or not isinstance(message[0], str):
                    raise EngineUnavailable("VieNeu returned an invalid model response")
                return message
        except (OSError, EOFError) as error:
            raise EngineUnavailable("VieNeu model process disconnected") from error
        raise EngineUnavailable("VieNeu model process exceeded its time limit")

    def _request(self, request: _SynthesizeRequest | _EnrollRequest, timeout_ms: int, expected: str):
        try:
            self._pipe.send(request)
            status, result = self._receive(timeout_ms)
            kind = result if isinstance(result, str) and result.isidentifier() else "invalid_response"
            if status not in {expected, "operation_error"}:
                raise EngineUnavailable(f"VieNeu model process failed ({kind})")
        except (OSError, EOFError, EngineUnavailable) as error:
            self._shutdown(graceful=False)
            raise EngineUnavailable("VieNeu model process requires a restart") from error
        if status != expected:
            raise ValueError(f"VieNeu model operation failed ({kind})")
        return result

    def synthesize(self, text: str, voice: str | VoiceProfile) -> np.ndarray:
        result = self._request(_SynthesizeRequest(text, voice), self.settings.inference_timeout_ms, "audio")
        if not isinstance(result, np.ndarray) or result.ndim != 1:
            raise ValueError("Invalid model waveform")
        return result

    def enroll_reference(self, path: Path, denoise: bool) -> VoiceProfile:
        result = self._request(_EnrollRequest(path, denoise), self.settings.clone_timeout_ms, "profile")
        return validate_profile(result)

    def _shutdown(self, *, graceful: bool) -> None:
        if self._pipe.closed:
            return
        if graceful and self._process.is_alive():
            try:
                self._pipe.send(None)
            except OSError:
                pass
        self._pipe.close()
        if self._process.pid is None:
            return
        timeout = self.settings.model_shutdown_ms / 1_000
        if graceful:
            self._process.join(timeout)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout)
        if self._process.is_alive():
            self._process.kill()
            self._process.join(timeout)

    def close(self) -> None:
        self._shutdown(graceful=True)
