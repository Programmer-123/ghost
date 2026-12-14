"""The window is cut at the paired racket onset, and the wall sound is refused every way it can come in (S6).
Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from acoustic.audio import Audio
from soundprint import synth
from soundprint import window as win
from soundprint.core import SoundprintError, WallSoundError

DEV_SEED = 900100  # development and test seeds are 900000 and up, never validate's


@pytest.fixture(scope="module")
def clip():
    block = synth.draw_block(synth.MAIN, DEV_SEED, 0)
    spec = synth.draw_hit(synth.MAIN, DEV_SEED, block, 0)
    audio = synth.render(synth.MAIN, spec)
    w, hit = synth.paired_racket_window(audio)
    return audio, w, hit


def test_the_window_sits_at_the_repos_paired_racket_onset(clip):
    audio, w, hit = clip
    assert hit.racket.label == "racket" and hit.wall is not None and hit.wall.label == "wall"
    assert abs(hit.racket.t - synth.RACKET_AT_S) < 0.002
    assert w.t_onset_s == hit.racket.t
    assert len(w.x) == win.window_length(audio.rate) == round(0.042 * audio.rate)
    assert len(w.noise) == 2 and all(len(n) == len(w.x) for n in w.noise)
    a = int(round((hit.racket.t - 0.002) * audio.rate))
    assert np.array_equal(w.x, audio.samples[a : a + len(w.x)])


def test_the_wall_onset_swapped_into_a_hit_is_refused(clip):
    audio, _, hit = clip
    with pytest.raises(WallSoundError):
        win.from_hit(audio, hit, use=hit.wall)
    with pytest.raises(WallSoundError):
        win.from_event(audio, hit.wall)


def test_the_wall_time_swapped_into_a_hit_table_row_is_refused(clip):
    audio, _, hit = clip
    row = {"hit_id": "h1", "t_contact_s": hit.racket.t, "t_wall_s": hit.wall.t}
    assert win.from_row(audio, row).t_onset_s == hit.racket.t
    with pytest.raises(WallSoundError):
        win.from_row(audio, row, t_s=row["t_wall_s"])
    swapped = dict(row, t_contact_s=hit.wall.t, t_wall_s=hit.wall.t)
    with pytest.raises(WallSoundError):
        win.from_row(audio, swapped)
    with pytest.raises(WallSoundError):
        win.row_onset(row, t_s=hit.racket.t + 0.05)


def test_an_unpaired_racket_sound_is_not_used(clip):
    audio, _, hit = clip
    with pytest.raises(SoundprintError, match="not paired"):
        win.row_onset({"hit_id": "h2", "t_contact_s": hit.racket.t, "t_wall_s": None})
    with pytest.raises(SoundprintError, match="no t_contact_s"):
        win.row_onset({"hit_id": "h3", "t_contact_s": float("nan"), "t_wall_s": 1.0})


def test_a_window_off_the_end_of_the_clip_is_refused_in_plain_words():
    audio = Audio(samples=np.zeros(4800), rate=48000, source="short.wav", original_rate=48000)
    with pytest.raises(SoundprintError, match="runs off the clip"):
        win.cut(audio.samples, audio.rate, 0.09)
    assert len(win.cut(audio.samples, audio.rate, 0.05).noise) == 1  # one 42 ms stretch fits before 44 ms
    assert len(win.cut(audio.samples, audio.rate, 0.03).noise) == 0  # none fits before 24 ms
