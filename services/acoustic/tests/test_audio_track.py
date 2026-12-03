"""Recent iPhone Camera clips put Apple's spatial audio (apple_apac) first and an AAC track after it.
ffmpeg can't decode apple_apac, so the first track it can decode is read. ffmpeg can't write apple_apac
either, so ffprobe's answer is made up here (the track list of IMG_2354.mov, a stock Camera clip)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from acoustic import audio as A
from capture import frames

IPHONE_SPATIAL = [
    {"codec_type": "audio", "codec_name": "apple_apac", "sample_rate": "48000", "channels": 4},
    {"codec_type": "audio", "codec_name": "aac", "sample_rate": "48000", "channels": 2},
]


@pytest.fixture
def ffmpeg(monkeypatch):
    """Answer ffprobe with the given tracks and ffmpeg with 10 ms of silence; keep every command."""
    calls: list[list[str]] = []

    def install(streams):
        def run(cmd, **kw):
            calls.append(list(cmd))
            if Path(cmd[0]).name == "ffprobe":
                body = {"streams": streams, "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2", "duration": "7.8"}}
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(body), stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout=np.zeros(480, np.float32).tobytes(), stderr=b"")

        monkeypatch.setattr(subprocess, "run", run)
        monkeypatch.setattr(A.shutil, "which", lambda name: f"/opt/homebrew/bin/{name}")
        return calls

    return install


def test_spatial_audio_first_reads_the_aac_track(ffmpeg):
    calls = ffmpeg(IPHONE_SPATIAL)
    assert A.audio_track(Path("IMG_2354.mov")) == (1, 48000, "aac")
    x, rate = A._read_with_ffmpeg(Path("IMG_2354.mov"))
    assert rate == 48000 and len(x) == 480
    cmd = calls[-1]
    assert Path(cmd[0]).name == "ffmpeg" and cmd[cmd.index("-map") + 1] == "0:a:1"


def test_a_clip_with_aac_first_reads_the_first_track(ffmpeg):
    ffmpeg([{"codec_name": "aac", "sample_rate": "44100"}, {"codec_name": "apple_apac", "sample_rate": "48000"}])
    assert A.audio_track(Path("IMG_2108.MOV")) == (0, 44100, "aac")


def test_only_spatial_audio_says_which_codec(ffmpeg):
    ffmpeg(IPHONE_SPATIAL[:1])
    with pytest.raises(ValueError, match="apple_apac"):
        A.audio_track(Path("x.mov"))


def test_no_sound_says_so(ffmpeg):
    ffmpeg([])
    with pytest.raises(ValueError, match="no audio track"):
        A.audio_track(Path("x.mov"))


def test_probe_reports_the_track_that_is_read(ffmpeg):
    ffmpeg([{"codec_type": "video", "codec_name": "hevc", "width": 1080, "height": 1920,
             "avg_frame_rate": "30/1", "r_frame_rate": "30/1"}, *IPHONE_SPATIAL])
    info = frames.probe("IMG_2354.mov", ffprobe="/opt/homebrew/bin/ffprobe")
    assert info["audio"]["codec"] == "aac" and info["audio"]["channels"] == 2
    assert info["video"]["codec"] == "hevc"


def test_probe_still_names_a_track_ffmpeg_cannot_read(ffmpeg):
    ffmpeg(IPHONE_SPATIAL[:1])
    assert frames.probe("x.mov", ffprobe="/opt/homebrew/bin/ffprobe")["audio"]["codec"] == "apple_apac"


# ---- pilot dry run (IMG_3522, an iPhone 17 clip, read with ffmpeg 6.1) --------------------------------
# ffmpeg 6.1 names Apple's spatial track nothing at all, only its tag "apac". When it came first, it was
# picked and the decode failed with a CalledProcessError that stopped the whole session build.

UNNAMED_SPATIAL = [
    {"codec_type": "audio", "codec_tag_string": "apac", "sample_rate": "48000", "channels": 4},
    {"codec_type": "audio", "codec_name": "aac", "codec_tag_string": "mp4a", "sample_rate": "48000", "channels": 2},
]


def test_an_unnamed_spatial_track_first_is_skipped(ffmpeg):
    calls = ffmpeg(UNNAMED_SPATIAL)
    assert A.audio_track(Path("IMG_3522.MOV")) == (1, 48000, "aac")
    A._read_with_ffmpeg(Path("IMG_3522.MOV"))
    assert calls[-1][calls[-1].index("-map") + 1] == "0:a:1"


def test_only_an_unnamed_spatial_track_says_apac(ffmpeg):
    ffmpeg(UNNAMED_SPATIAL[:1])
    with pytest.raises(ValueError, match="only sound is apac"):
        A.audio_track(Path("x.mov"))


def _failing(monkeypatch, tool: str, stderr: str):
    real = subprocess.run

    def run(cmd, **kw):
        if Path(cmd[0]).name == tool:
            raise subprocess.CalledProcessError(1, cmd, output="", stderr=stderr)
        return real(cmd, **kw)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(A.shutil, "which", lambda name: f"/usr/bin/{name}")


def test_a_clip_ffprobe_cannot_read_is_a_value_error_naming_it(monkeypatch, tmp_path):
    clip = tmp_path / "IMG_0001.MOV"
    clip.write_bytes(b"\x00\x00\x00\x18ftypqt  ")  # the first bytes of a clip still copying
    _failing(monkeypatch, "ffprobe", "IMG_0001.MOV: Invalid data found when processing input\n")
    with pytest.raises(ValueError, match=r"IMG_0001.MOV: ffprobe can't read it \(IMG_0001.MOV: Invalid data"):
        A.load_audio(clip)


def test_a_failed_decode_is_a_value_error_naming_the_track(ffmpeg, monkeypatch):
    ffmpeg(IPHONE_SPATIAL)
    probe = subprocess.run

    def run(cmd, **kw):
        if Path(cmd[0]).name == "ffmpeg":
            raise subprocess.CalledProcessError(234, cmd, output=b"", stderr=b"Decoding error\n")
        return probe(cmd, **kw)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ValueError, match=r"ffmpeg can't decode sound track 1 \(Decoding error\)"):
        A._read_with_ffmpeg(Path("IMG_2354.mov"))
