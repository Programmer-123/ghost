import numpy as np
import pytest

from body3d.angles import joint_angles, lean, separation, tilt
from body3d.camera import picture, stand
from body3d.viewpoint import UP, flat_read, truth


def person(knee=0.0, lean_deg=0.0):
    """Upright, facing +z, right knee bent and trunk leaning forward by the angles given."""
    p = np.zeros((1, 12, 3))
    x = np.array([0.15, -0.15] * 6)
    k, l = np.radians(knee), np.radians(lean_deg)
    y = [0.9 + 0.5 * np.cos(l)] * 2 + [0.9 + 0.5 * np.cos(l) - 0.3] * 2 + [0.9 + 0.5 * np.cos(l) - 0.55] * 2 + [0.9] * 2 + [0.5] * 2 + [0.1, 0.5 - 0.4 * np.cos(k)]
    p[0, :, 0], p[0, :, 1] = x, y
    p[0, :6, 2] = 0.5 * np.sin(l)
    p[0, 9, 2] = 0.0
    p[0, 11, 2] = -0.4 * np.sin(k)
    p[0, 10, 2] = -0.3  # the left foot behind, so the right leg is in front
    p[0, 11, 2] += 0.0
    return {"p": p, "f": np.array([[0.0, 0.0, 1.0]]), "arm": np.array(["r"]), "who": np.array(["x"])}


def test_true_angles_do_not_depend_on_the_camera():
    d = person(knee=40, lean_deg=20)
    for az in (0, 30, 90, 200):
        cam = stand(d["p"], d["f"], az)
        assert joint_angles(cam, "r")["knee"][0] == pytest.approx(40, abs=1e-6)


def test_side_on_a_flat_reading_is_right_and_end_on_it_is_not():
    d = person(knee=40, lean_deg=20)
    side = joint_angles(picture(stand(d["p"], d["f"], 90)), "r")["knee"][0]
    behind = joint_angles(picture(stand(d["p"], d["f"], 0)), "r")["knee"][0]
    assert side == pytest.approx(40, abs=4)
    assert behind < 15


@pytest.mark.parametrize("az", [90, 270])
def test_lean_is_forward_positive_from_both_sides(az):
    d = person(lean_deg=20)
    v, ok = flat_read(d, az)["lean"]
    assert ok[0] and v[0] == pytest.approx(20, abs=1.5)
    assert truth(d)["lean"][0] == pytest.approx(20, abs=1e-6)


def test_a_tipped_phone_moves_lean_by_the_tip():
    d = person(lean_deg=20)
    a, b = flat_read(d, 90)["lean"][0][0], flat_read(d, 90, roll=6)["lean"][0][0]
    assert abs(abs(a - b) - 6) < 1e-6


def test_separation_and_tilt():
    d = person()
    p = d["p"].copy()
    assert separation(p, UP)[0] == pytest.approx(0, abs=1e-6)
    a = np.radians(30)
    p[0, 0], p[0, 1] = [0.15 * np.cos(a), 1.4, -0.15 * np.sin(a)], [-0.15 * np.cos(a), 1.4, 0.15 * np.sin(a)]
    assert abs(separation(p, UP)[0]) == pytest.approx(30, abs=1e-6)
    assert tilt(p, UP)[0] == pytest.approx(0, abs=1e-6)
    assert lean(person(lean_deg=12)["p"], np.array([[0, 0, 1.0]]), UP)[0] == pytest.approx(12, abs=1e-6)


def fake(work, noise: float, squash: float = 1.0, seed=0):
    """Read files as bench.read writes them, for bodies whose truth is known."""
    import json

    rng = np.random.default_rng(seed)
    (work / "read").mkdir()
    for w in ("aaaa", "bbbb", "14ce", "5ff4"):
        for k in range(25):
            d = person(knee=rng.uniform(5, 80), lean_deg=rng.uniform(-5, 40))
            d["p"][0, 4:6] += rng.normal(0, 0.1, (2, 3))
            for cam, az in (("left", 60), ("mid", 95), ("right", 130)):
                p = stand(d["p"], d["f"], az, height=1.0)[0]
                go = np.array([np.sin(np.radians(az)), 0, np.cos(np.radians(az))]) * 0.2
                got = {}
                for s in (-1, 0, 1):
                    r = p + rng.normal(0, noise, p.shape)
                    r[5] = r[5] + go * s
                    r[:, 2] = (r[:, 2] - p[:, 2].mean()) * squash
                    pic = p[:, :2] / p[:, 2:] * 900
                    pic[5] += go[:2] * s * 250
                    got[str(s)] = {"mp": {"uv": pic.tolist(), "p": r.tolist(), "seen": [1.0] * 12}, "ih": {"p": r.tolist()}, "ih_lens": {"p": r.tolist()}}
                m = {"who": w, "clip": "1", "frame": k, "cam": cam, "arm": "r", "true": p.tolist(), "hand": go.tolist(), "up": [0, -1, 0], "got": got}
                (work / "read" / f"{w}-1-{k}-{cam}.json").write_text(json.dumps(m))


def test_a_good_reader_passes_and_a_flattened_one_fails(tmp_path):
    from body3d.score import evaluate, table

    good, bad = tmp_path / "good", tmp_path / "bad"
    good.mkdir(), bad.mkdir()
    fake(good, 0.004), fake(bad, 0.004, squash=0.2)
    g = evaluate(table(good, ("14ce", "5ff4")), True, boots=5)["numbers"]["knee"]["C InstantHMR"]
    b = evaluate(table(bad, ("14ce", "5ff4")), True, boots=5)["numbers"]["knee"]["C InstantHMR"]
    assert g["p90"] < 5 and g["views"] < 6 and 0.95 < g["slope"] < 1.05
    assert b["p90"] > g["p90"] * 2 and not b["PASS"]


def test_offsets_never_come_from_the_held_out_people(tmp_path):
    from body3d.score import evaluate, table

    fake(tmp_path, 0.002)
    d = table(tmp_path, ("14ce", "5ff4"))
    d["C"]["knee"] = d["C"]["knee"] + np.where(d["held"], 30.0, 0.0)
    r = evaluate(d, True, boots=5)["numbers"]["knee"]["C InstantHMR"]
    assert r["median"] > 25


def test_the_second_check_opens_only_moments_the_first_did_not():
    from body3d.bench import FPS, unseen
    from body3d.viewpoint import moments

    t = np.arange(0, 20, 1 / FPS)
    p = np.zeros((len(t), 12, 3))
    p[:, 5, 0] = 0.8 * np.sin(2 * np.pi * t)  # the right wrist, passing its fastest twice a second
    old, new = moments(p, fps=FPS), unseen(p)
    assert old and new
    assert min(abs(i - j) for i, _ in old for j, _ in new) >= 0.7 * FPS


def test_middles_of_six_know_a_moved_camera_from_a_still_one():
    from body3d.sets import middles

    rng = np.random.default_rng(3)
    truth = np.repeat(rng.uniform(0, 40, 30), 2)
    cam = np.tile(["left", "right"], 30)
    d = {"who": np.full(60, "x"), "cam": cam, "moment": np.repeat([f"m{i}" for i in range(30)], 2), "truth": {"tilt": truth},
         "B": {"tilt": truth + np.where(cam == "right", 5.0, 0.0)}}
    r = middles(d, "tilt", "B")
    assert np.allclose(r["same"][:, 0], r["same"][:, 1])
    assert np.allclose(np.abs(r["moved"][:, 0] - r["moved"][:, 1]), 5)
    assert np.allclose(r["still"][:, 0], 5)
