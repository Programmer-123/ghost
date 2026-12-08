"""The MOCK racket sound model: seeded, labelled MOCK, and planting what its docstring says. Owner: aryan."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from soundprint import features as feat
from soundprint import synth
from soundprint.core import MOCK

DEV_SEED = 900300
NAMES = list(feat.FEATURES)


def test_the_same_seed_gives_the_same_clip_and_the_clip_says_mock():
    block = synth.draw_block(synth.MAIN, DEV_SEED, 0)
    spec = synth.draw_hit(synth.MAIN, DEV_SEED, block, 3)
    a, b = synth.render(synth.MAIN, spec), synth.render(synth.MAIN, spec)
    assert np.array_equal(a.samples, b.samples)
    assert MOCK in a.source
    other = synth.draw_hit(synth.MAIN, DEV_SEED, block, 4)
    assert not np.array_equal(a.samples, synth.render(synth.MAIN, other).samples)


def _frame_share(u: float, v: float, seeds: range) -> float:
    vals = []
    for s in seeds:
        block = synth.draw_block(synth.MAIN, s, 0)
        spec = replace(synth.draw_hit(synth.MAIN, s, block, 0), u_m=u, v_m=v, label_u_m=u, label_v_m=v)
        w, _ = synth.paired_racket_window(synth.render(synth.MAIN, spec))
        vals.append(feat.features(w, synth.stated_path(synth.MAIN, spec))[0][NAMES.index("frame_band")])
    return float(np.mean(vals))


def test_a_hit_near_the_frame_has_more_frame_energy_than_a_centred_one():
    seeds = range(DEV_SEED, DEV_SEED + 4)
    assert _frame_share(0.07, 0.0, seeds) > _frame_share(0.0, 0.0, seeds) + 0.3


def test_the_null_world_draws_the_label_apart_from_the_sound():
    block = synth.draw_block(synth.NULL, DEV_SEED, 0)
    specs = [synth.draw_hit(synth.NULL, DEV_SEED, block, k) for k in range(200)]
    sound = np.array([math.hypot(s.u_m, s.v_m) for s in specs])
    label = np.array([s.label_distance_m for s in specs])
    assert abs(np.corrcoef(sound, label)[0, 1]) < 0.2
    main = [synth.draw_hit(synth.MAIN, DEV_SEED, block, k) for k in range(5)]
    assert all(s.u_m == s.label_u_m and s.v_m == s.label_v_m for s in main)


def test_contacts_stay_on_the_strings_and_the_planted_sizes_are_listed():
    rng = np.random.default_rng(DEV_SEED)
    r = [math.hypot(*synth.draw_contact(synth.MAIN, rng)) for _ in range(500)]
    assert max(r) <= 0.9 * synth.MAIN.head_radius_m
    planted = synth.MAIN.planted()
    assert planted["string_hz"] == 600.0 and planted["snr_db"] == 30.0
    assert synth.MISMATCH.frame_law == "square" and not synth.MISMATCH.torsion


def test_speed_and_distance_can_be_changed_while_every_random_number_stays():
    block = synth.draw_block(synth.MAIN, DEV_SEED, 1)
    spec = synth.draw_hit(synth.MAIN, DEV_SEED, block, 0)
    quiet = synth.render(synth.MAIN, spec, speed_mps=20.0)
    loud = synth.render(synth.MAIN, spec, speed_mps=60.0)
    i = int(synth.RACKET_AT_S * synth.RATE)
    assert np.array_equal(quiet.samples[: i - 10], loud.samples[: i - 10])  # the same court noise before the hit
    assert np.std(loud.samples[i : i + 2000]) > 2.5 * np.std(quiet.samples[i : i + 2000])
