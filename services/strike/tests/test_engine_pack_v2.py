"""Pack v2: the ported seeds load and lint clean, lint names what a pack lacks, and the v1 adapter keeps every v1
pack working (same gates, same names, v1 lint still clean). Owner: aryan."""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from strike.kernel.adapt_v1 import from_v1, kit_for
from strike.kernel.labels import CANDIDATE_TAG, COEFFICIENT_LABELS
from strike.kernel.lint import lint
from strike.kernel.lint_v2 import lint_v2
from strike.kernel.pack_v2 import PackError, load_file, pack_from_dict
from strike.packs import packs
from strike.packs_v2 import DIR, NAMES, all_packs, load

# a v1 pack names no event type; the caller says it (cricket and javelin release the object, the rest hit it)
V1_EVENT = {"cricket_bowling": "release", "javelin_throw": "release"}
# the cricket specs (cricket_bowling.md, cricket_batting.md), badminton.md, golf.md and boxing.md list no candidate
# rules
NO_CANDIDATES = {"cricket_fast_bowling", "cricket_batting", "badminton_clear", "golf_7iron", "boxing"}


def raw(name: str) -> dict:
    return json.loads((DIR / f"{name}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", NAMES)
def test_ported_packs_load_and_lint_clean(name: str) -> None:
    p = load(name)
    assert p.version == 2 and p.origin == "v2" and lint_v2(p) == []
    assert "REPORT ONLY" in p.status


def test_ported_packs_keep_the_seed_ids() -> None:
    seed_ids = {"squash_forehand_drive": {
        "measures": {"face_angle_contact", "face_roll_sd", "wrist_ext_contact", "contact_vs_front_foot",
                     "front_knee_flex", "head_travel", "racket_vert_vel", "peak_order", "front_wall_strike",
                     "bounce_point"},
        "faults": {"open_face", "late_racket_up", "dropped_wrist", "contact_behind", "arm_only",
                   "straight_leg_lunge"}},
        "tennis_serve": {
        "measures": {"peak_order", "front_knee_flex_trophy", "contact_height_ratio", "toss_drift", "wrist_angle_bh",
                     "serve_landing", "ball_speed"},
        "faults": {"waiters_tray", "toss_behind", "no_leg_drive", "late_fh", "bh_flexed_wrist"}}}
    for name, want in seed_ids.items():
        p = load(name)
        assert set(p.measure_ids) == want["measures"] and {f.id for f in p.faults} == want["faults"]


def test_no_cue_is_shown_as_advice_and_candidates_carry_the_tag() -> None:
    for p in all_packs().values():
        assert p.faults and not any(f.cue_showable for f in p.faults)
        assert all(f.signed_off_by is None and f.cue_status in ("LORE", "PARAPHRASE") for f in p.faults)
        cands = [r for r in p.rules if r.kind == "candidate"]
        assert cands or p.pack in NO_CANDIDATES
        assert all(r.tag == CANDIDATE_TAG and not r.advice and r.target is None for r in cands)
        assert all(not r.advice for r in p.rules if r.kind == "style")


def test_every_coefficient_shows_a_label_basis_and_source() -> None:
    for p in all_packs().values():
        assert p.physics.coefficients
        for c in p.physics.coefficients.values():
            assert c.label in COEFFICIENT_LABELS and c.basis and c.source, c.name
            assert c.to_json()["label"] == c.label


def test_lint_names_what_a_v2_pack_lacks() -> None:
    d = raw("squash_forehand_drive")
    d["measures"][0]["unit"] = ""
    d["measures"][1]["kit"] = "telepathy"
    d["measures"][2]["event"] = "nowhere"
    d["rules"][-1]["tag"] = ""
    d["rules"][6]["target"] = 3.0  # a style rule with a target
    d["faults"][0]["cue_status"] = "SIGNED"  # signed without anyone signing it
    d["physics"]["coefficients"]["drag_cd"]["label"] = "PREDICTED"
    d["physics"]["coefficients"]["ball_mass"]["source"] = "OpenBiomechanics fit"
    d["physics"]["coefficients"]["tin_height"]["needs_check"] = True  # (T) needs a note
    d["guards"]["forbidden"].append({"text": "(", "kind": "pattern", "example": "x"})
    d["faults"][1]["drill"] = "a bigger backswing drill"
    text = " | ".join(lint_v2(pack_from_dict(d)))
    for want in ("no unit", "telepathy", "nowhere", "candidate rule needs", "style rule has grade style",
                 "SIGNED exactly", "PREDICTED", "research-only", "(T) stays ASSUMED", "does not compile",
                 "gives forbidden advice"):
        assert want in text, want


def test_a_needs_check_value_stays_assumed_with_a_note() -> None:
    d = raw("tennis_serve")
    d["physics"]["coefficients"]["iron_spin"] = {"unit": "rpm", "label": "ASSUMED", "basis": "PUBLISHED",
                                                 "source": "a spec table", "range": [6000, 7000],
                                                 "needs_check": True, "note": "(T): not re-checked"}
    assert lint_v2(pack_from_dict(d)) == []
    d["physics"]["coefficients"]["iron_spin"]["label"] = "MEASURED"
    assert any("(T)" in x for x in lint_v2(pack_from_dict(d)))


def test_the_reader_refuses_bad_files(tmp_path) -> None:
    d = raw("tennis_serve")
    with pytest.raises(PackError, match="unknown top-level"):
        pack_from_dict({**d, "surprise": 1})
    bad = copy.deepcopy(d)
    del bad["measures"][0]["unit"]
    with pytest.raises(PackError, match="unit"):
        pack_from_dict(bad)
    bad = copy.deepcopy(d)
    bad["physics"]["coefficients"]["drag_cd"]["value"] = "0.5"
    with pytest.raises(PackError, match="finite number"):
        pack_from_dict(bad)
    f = tmp_path / "broken.json"
    f.write_text("{", encoding="utf-8")
    with pytest.raises(PackError, match="can't read"):
        load_file(f)


@pytest.mark.parametrize("name", list(packs()))
def test_every_v1_pack_adapts_and_still_works(name: str) -> None:
    v1 = packs()[name]
    before = lint(v1)
    p = from_v1(v1, V1_EVENT.get(name, "impact"))
    assert lint_v2(p) == [] and before == [] and lint(v1) == []  # v1 lint untouched by the adapter
    assert p.v1 is v1 and p.origin == "v1"
    feats = [m.id for m in p.measures if m.role == "feature"]
    outs = [m.id for m in p.measures if m.role == "outcome"]
    assert tuple(feats) == v1.feature_names and tuple(outs) == v1.outcome_names
    assert [m.unit for m in p.measures] == [f.unit for f in v1.features] + [o.unit for o in v1.outcomes]
    assert len(p.guards.quality) == len(v1.gates)
    probes = [True, False, 1, 0, np.bool_(True), None, "ok", "clean", 2.0]
    for g1, g2 in zip(v1.gates, p.guards.quality):
        assert (g1.flag, g1.value, g1.reason, g1.default) == (g2.flag, g2.value, g2.reason, g2.default)
        assert [g1.passes(x) for x in probes] == [g2.passes(x) for x in probes]


def test_the_adapter_never_guesses_an_event_type_and_maps_kit_words() -> None:
    with pytest.raises(PackError):
        from_v1(packs()["squash"], "a guess")
    assert kit_for("watch on the hitting wrist") == "phone+watch" and kit_for("launch monitor") == "launch_monitor"
    assert kit_for("radar gun") == "radar" and kit_for("phone video (pose)") == "phone"
    assert kit_for("a tape measure") == "other"
