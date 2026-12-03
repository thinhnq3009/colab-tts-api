from urllib.parse import urlencode

import pytest

from dispatcher.config import Settings
from dispatcher.contract import cache_digest, playback_parameters


def playback(**params):
    return playback_parameters(urlencode(params).encode("ascii"), Settings())


@pytest.mark.parametrize(
    ("rate", "speed"),
    [("", 1.0), ("0", 1.0), ("bad", 1.0), ("0x20", 1.5), ("Infinity", 1.5),
     ("-Infinity", 0.5), (".25", 0.5), ("1.25e0", 1.25), (" 1.125 ", 1.125)],
)
def test_legacy_rate_parsing(rate, speed):
    assert playback(text="Synthetic cue", rate=rate)["speed"] == speed


def test_legacy_query_shape_utf16_trim_and_server_processing():
    text = "a" * 1499 + "🎶" + "trailing"
    output = playback(text="\ufeff \t" + text, v="m", hype="1", pitch="0.5")
    assert output["text"] == "a" * 1499 + "\ud83c"
    assert output["voice"] == "m"
    assert output["gain"] == 1.4
    assert output["pitch"] == 1.06
    assert output["format"] == "mp3"
    assert output["sample_rate"] == 24_000
    assert playback(text=" |^cue \t", v="unknown", hype="true")["text"] == "|^cue"
    assert playback(text="cue", v="unknown", hype="true")["voice"] == "f"
    assert playback(text="cue", v="unknown", hype="true")["gain"] == 1.0


def test_cache_partitions_render_config_and_tenant():
    request = playback(text="  Synthetic cue  ", rate="1.00")
    digest = cache_digest("tenant-a", request)
    assert cache_digest("tenant-a", playback(text="Synthetic cue")) == digest
    assert cache_digest("tenant-b", request) != digest
    for name in ("provider", "model", "model_revision", "runtime_revision", "codec_revision",
                 "voice", "voice_profile_version", "encoder_revision", "format", "sample_rate",
                 "text", "speed", "pitch", "gain"):
        assert cache_digest("tenant-a", {**request, name: "changed"}) != digest
