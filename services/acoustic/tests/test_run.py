"""The command line: a table, a JSON file, and refusal of slowed audio."""

from __future__ import annotations

import json
import wave

import numpy as np
from scipy.signal import resample_poly

from acoustic.run import main
from acoustic.synth import drive_session


def _write_wav(path, x, rate):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def test_run_writes_json(tmp_path, capsys):
    audio, truth = drive_session(n_hits=5, rate=48000, seed=6)
    wav = tmp_path / "session.wav"
    _write_wav(wav, audio.samples, audio.rate)
    geo = tmp_path / "session.yaml"
    geo.write_text("hand: right\nphone: {from_front_wall_m: 9.5, from_forehand_wall_m: 3.2, height_m: 1.3}\n"
                   "hitting_spot: {from_front_wall_m: 5.0, from_forehand_wall_m: 1.0}\n")
    out = tmp_path / "out.json"
    assert main([str(wav), "--geometry", str(geo), "--json", str(out)]) == 0
    result = json.loads(out.read_text())
    assert result["counts"]["hits_with_wall"] == 5
    assert all(h["label"] == "MEASURED" for h in result["hits"])
    assert "median racket-to-wall gap" in capsys.readouterr().out


def test_run_refuses_slowed_audio(tmp_path, capsys):
    audio, _ = drive_session(n_hits=5, rate=48000, seed=6)
    wav = tmp_path / "slowed.wav"
    _write_wav(wav, resample_poly(audio.samples, 4, 1), audio.rate)
    assert main([str(wav)]) == 2
    assert "REFUSED" in capsys.readouterr().err
