"""Real swing files to the chain's input, and the agreement with a learned model. Owner: aryan."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from gradphys import chain, io, real, sens, sim
from gradphys.errors import SwingStateError

SAMPLE = io.REPO / "data" / "samples" / "swing_sample.json"


def test_inverse_kinematics_undoes_the_forward_kinematics():
    world, x0 = sim.main_world()
    flat = chain.World(name="flat", joints=world.joints, head=world.head, anchor=(0.1, 0.9, -0.2))
    names = [j.name for j in world.joints]
    for x in sim.population(world, x0, 5, seed=43):
        rk = chain.racket(flat, x[None])
        O = rk.origins[0]
        sh, el, wr = O[names.index("shoulder_swing")], O[names.index("elbow")], O[names.index("wrist_cock")]
        hip = np.array(flat.anchor)
        R = chain.yaw(np.radians(x[0]))
        lh, rh = hip - R @ np.array([0.15, 0, 0]), hip + R @ np.array([0.15, 0, 0])
        Rt = chain.yaw(np.radians(x[0] + x[1]))
        ls = 2 * (hip + Rt @ np.array([0.0, 0.47, 0.0])) - sh  # the left shoulder mirrors the right about the spine
        P = np.stack([lh, rh, ls, sh, el, wr])
        angles, bones = real.ik(P)
        want = x[[names.index(n) for n in real.OBSERVED]]
        assert np.max(np.abs(real._wrap(angles - want))) <= 1e-9
        assert abs(bones["upper_arm"] - 0.30) <= 1e-12 and abs(bones["forearm"] - 0.26) <= 1e-12


def test_a_committed_swing_becomes_a_state():
    st = real.swing_state(io.read_swing(SAMPLE))
    assert st.ik_error_m <= 1e-9
    out = chain.outputs(st.world, st.x[None])[0]
    assert np.all(np.isfinite(out))
    assert st.launch_from.startswith("ASSUMED")
    assert set(st.sd_source.values()) == {"ASSUMED"}
    J = st.world.J
    for name, stretch in st.tails:  # each warning is the bell's height over the contact rate, and only past 10
        j = [jt.name for jt in st.world.joints].index(name)
        assert stretch > real.TAIL_STRETCH
        assert stretch == pytest.approx(np.cosh(st.x[2 * J + j] / st.x[3 * J + j]) ** 2, rel=1e-12)
    flagged = {name for name, _ in st.tails}
    for k, name in enumerate(real.OBSERVED):
        j = [jt.name for jt in st.world.joints].index(name)
        if name not in flagged:
            assert np.cosh(st.x[2 * J + j] / st.x[3 * J + j]) ** 2 <= real.TAIL_STRETCH


def test_a_left_handed_swing_is_the_mirror_of_its_right_handed_twin():
    swing = io.read_swing(SAMPLE)
    right = real.swing_state(swing, hand="R")
    twin = copy.deepcopy(swing)
    for f in twin["frames"]:
        js = [[-p[0], p[1], p[2]] for p in f["joints"]]
        for a, b in ((11, 12), (13, 14), (15, 16), (23, 24), (17, 18), (19, 20), (21, 22), (25, 26), (27, 28),
                     (29, 30), (31, 32)):
            js[a], js[b] = js[b], js[a]
        f["joints"] = js
    left = real.swing_state(twin, hand="L")
    assert np.max(np.abs(left.x - right.x)) <= 1e-6
    _, Ja = sens.jacobian(right.world, right.x)
    _, Jb = sens.jacobian(left.world, left.x)
    assert np.max(np.abs(Ja - Jb)) <= 1e-6 * np.abs(Ja).max()


def test_a_swing_without_the_racket_arm_is_refused():
    swing = io.read_swing(SAMPLE)
    for f in swing["frames"]:
        f["joints"][14] = [0.0, 0.0, 0.0]
        f["joints"][13] = [0.0, 0.0, 0.0]
    with pytest.raises(SwingStateError):
        real.swing_state(swing, hand="R")


def test_physics_fix_changes_follow_the_jacobian():
    world, x = sim.main_world()
    _, J = sens.jacobian(world, x)
    d = real.physics_fix_change(world, x, "forearm_roll_deg", 5.0, J)
    k = world.index("face.open")
    assert np.allclose(d, [J[0, k] * -1.5, -J[1, k] * -1.5])
    with pytest.raises(SwingStateError):
        real.physics_fix_change(world, x, "stance_deg", 5.0, J)


def test_agreement_counts_signs_and_ratios():
    pairs = [(np.array([1.0, -1.0]), np.array([2.0, 1.0])), (np.array([-1.0, 2.0]), np.array([-4.0, 1.0]))]
    res = real.agreement(pairs)
    assert res["wall_y_m"]["sign_agree"] == 2 and res["wall_y_m"]["of"] == 2
    assert res["wall_x_m"]["sign_agree"] == 1
    assert res["wall_y_m"]["median_ratio"] == pytest.approx(0.375)


def test_learned_change_is_none_for_a_column_the_model_does_not_read():
    def predict(Z):
        return np.stack([Z[:, 0] * 2.0, -Z[:, 0]], axis=1)

    assert real.learned_fix_change(predict, np.array([1.0]), ("elbow_deg",), "forearm_roll_deg", 5.0) is None
    got = real.learned_fix_change(predict, np.array([1.0]), ("elbow_deg",), "elbow_deg", 5.0)
    assert np.allclose(got, [10.0, -5.0])


def test_the_assumed_state_inputs_are_the_unmeasured_ones():
    st = real.swing_state(io.read_swing(SAMPLE))
    a = set(st.assumed)
    assert {"angle.wrist_cock", "angle.wrist_bend", "angle.forearm_roll", "face.open", "face.side"} <= a
    assert {f"width.{j.name}" for j in st.world.joints} <= a
    assert not a & {f"angle.{n}" for n in real.OBSERVED}
    assert any("ASSUMED" in n for n in st.notes)
