import hashlib
import json
import re
from urllib.parse import parse_qs

from shared.voices import CLONE_PREFIX

from .config import Settings, VOICE_ALIASES


# ECMAScript String.trim() whitespace differs from Python str.strip().
JS_WHITESPACE = "\t\n\v\f\r \xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
DECIMAL = re.compile(r"[+-]?(?:Infinity|(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)")
RADIX = (
    (re.compile(r"0[xX][0-9a-fA-F]+"), 16),
    (re.compile(r"0[bB][01]+"), 2),
    (re.compile(r"0[oO][0-7]+"), 8),
)


def _rate(values: list[str]) -> float:
    if len(values) != 1:
        return 1.0
    value = values[0].strip(JS_WHITESPACE)
    if DECIMAL.fullmatch(value):
        return min(1.5, max(0.5, float(value) or 1.0))
    for pattern, base in RADIX:
        if pattern.fullmatch(value):
            return 1.5 if int(value, base) > 1 else 1.0
    return 1.0


def playback_parameters(query: bytes, settings: Settings) -> dict:
    # Keep duplicates and blanks until after applying the legacy coercions.
    values = parse_qs(query.decode("utf-8", "replace"), keep_blank_values=True)
    raw_text = ",".join(values.get("text", ())).strip(JS_WHITESPACE)
    text = raw_text.encode("utf-16-le")[:3_000].decode("utf-16-le", "surrogatepass")
    voice_values = values.get("v", [])
    clone_values = [value for value in voice_values if value.startswith(CLONE_PREFIX)]
    # An ambiguous reserved slug is an invalid clone selection, never a preset fallback.
    voice = CLONE_PREFIX if clone_values and len(voice_values) != 1 else (
        voice_values[0] if len(voice_values) == 1 else ""
    )
    return {
        "text": text,
        "voice": voice if voice in VOICE_ALIASES or voice.startswith(CLONE_PREFIX) else settings.default_voice,
        "speed": _rate(values.get("rate", [])),
        "gain": 1.4 if values.get("hype") == ["1"] else 1.0,
        "pitch": settings.pitch,
        "provider": "vieneu",
        "model": settings.model,
        "model_revision": settings.model_revision,
        "runtime_revision": settings.runtime_revision,
        "codec_revision": settings.codec_revision,
        "voice_profile_version": settings.voice_profile_version,
        "encoder_revision": settings.encoder_revision,
        "format": "mp3",
        "sample_rate": 24_000,
    }


def cache_digest(tenant: str, payload: dict) -> str:
    canonical = json.dumps([tenant, payload], sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()
