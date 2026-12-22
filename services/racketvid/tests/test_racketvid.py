"""All pictures here are MOCK: a drawn racket on a drawn wall. They check the code, not the accuracy on real clips."""
import numpy as np
import pytest

from racketvid.find import find_strings
from racketvid.fit import Picture, fit, plausible, starts
from racketvid.model import Camera, Motion, Shape, coverage, face_angles, outline, to_court
from racketvid.width import Reading, compare, read_swing

HIT = np.array([5.9, -4.9, 0.4])
SIDE = Camera.look_at((0.9, -0.6, 0.3), HIT, 1490.0)  # the spot the real side-on clips were filmed from
BOX = (560, 240, 800, 600)


def racket(open_deg=20.0, sideways_deg=10.0, droop_deg=20.0) -> np.ndarray:
    up, side = np.radians([open_deg, sideways_deg])
    normal = np.array([np.cos(up) * np.sin(side), np.cos(up) * np.cos(side), np.sin(up)])
    shaft = np.array([np.cos(np.radians(droop_deg)), 0, -np.sin(np.radians(droop_deg))])
    shaft -= normal * (shaft @ normal)
    shaft /= np.linalg.norm(shaft)
    return np.stack([shaft, np.cross(normal, shaft), normal], 1)


def swing(**angles) -> Motion:
    q = np.zeros(18)
    q[3:6], q[9:12], q[12:15] = [0, 0, 0.3], HIT, [0, 0.1, 0]
    return Motion(racket(**angles), q)


def wall(seed=0) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0, 2, (BOX[3], BOX[2], 3))
    return np.clip(np.array([172, 176, 178]) + noise, 0, 255).astype(np.uint8)


def photo(motion: Motion, t: float, camera=SIDE, exposure=0.001, seed=1) -> np.ndarray:
    strings, frame = coverage(camera, motion.pose, t, exposure, Shape(), BOX)
    image = wall(seed).astype(float)
    image += strings[..., None] * (np.array([140, 158, 142]) - image) * 0.8
    for piece in frame:
        image += piece[..., None] * (np.array([70, 75, 78]) - image)
    return np.clip(image, 0, 255).astype(np.uint8)


def test_the_outline_is_a_racket():
    shape = outline(Shape())
    assert shape[:, 0].max() == pytest.approx(0.686, abs=0.002)
    assert 0.17 < np.ptp(shape[:, 1]) < 0.215


def test_face_angles_read_open_and_sideways():
    assert face_angles(racket(25, -15)) == pytest.approx((25, -15), abs=1e-6)


def test_a_face_that_could_not_hit_the_front_wall_is_ruled_out():
    assert plausible(racket(20, 10))
    assert not plausible(racket(75, 10))
    assert not plausible(racket(20, 80))


def test_strings_are_found_where_the_racket_is():
    motion = swing()
    patch = find_strings(photo(motion, 0.0), wall())
    truth = SIDE.project(to_court(*motion.pose(0), np.array([[0.51, 0.0]])))[0] - BOX[:2]
    assert patch is not None and not patch.touches_edge
    assert np.hypot(*(np.array(patch.centre_px) - truth)) < 6


def test_an_empty_court_has_no_racket():
    assert find_strings(wall(3), wall()) is None


def read(motion: Motion) -> Reading:
    times = (-0.017, 0.0, 0.017)
    depth = np.linalg.norm(HIT - SIDE.centre_m)
    return read_swing([(t, find_strings(photo(motion, t, exposure=0.009), wall())) for t in times], 0.0, SIDE.focal_px / depth)


def test_a_more_closed_face_looks_wider_from_the_low_front_corner_even_when_smeared():
    normal, rolled = read(swing(open_deg=20)), read(swing(open_deg=0))
    assert normal.ratio is not None and rolled.ratio is not None
    assert rolled.ratio > normal.ratio + 0.08


def test_reading_refuses_rather_than_guesses():
    patch = find_strings(photo(swing(), 0.0), wall())
    assert read_swing([(0.0, patch)], 0.0, 235).why_not == "racket not seen in two pictures"
    assert read_swing([(0.02, patch), (0.03, patch)], 0.0, 235).why_not == "no picture close enough to the hit"
    assert read_swing([(0.0, patch), (0.017, patch)], 0.0, 235).why_not == "patch isn't moving like a racket"
    assert read_swing([(0.0, patch), (0.017, patch)], 0.0, 3000).why_not == "patch is the wrong size for a racket"


def readings(centre, count, seed):
    return [Reading(float(v)) for v in np.random.default_rng(seed).normal(centre, 0.08, count)]


def test_compare_calls_a_real_change_and_keeps_quiet_otherwise():
    assert compare(readings(0.55, 15, 1), readings(0.75, 15, 2)).verdict == "wider"
    assert compare(readings(0.75, 15, 1), readings(0.55, 15, 2)).verdict == "narrower"
    assert compare(readings(0.55, 7, 1), readings(0.75, 15, 2)).verdict == "not enough swings"
    none = [Reading(None, "racket not seen in two pictures")] * 10
    assert compare(readings(0.55, 15, 1), none).verdict == "not enough swings"


def test_compare_seldom_calls_a_change_that_is_not_there():
    calls = [compare(readings(0.58, 12, 2 * s), readings(0.58, 12, 2 * s + 1), draws=1000).verdict for s in range(100)]
    assert sum(c != "no clear change" for c in calls) <= 3


def test_starts_follow_the_shaft_in_the_picture():
    camera, rotation = SIDE, racket()
    a, b = camera.project(to_court(rotation, HIT, np.array([[0.2, 0.0], [0.6, 0.0]])))
    found = starts(camera, HIT, b - a)
    assert found
    for r in found:
        p, q = camera.project(to_court(r, HIT, np.array([[0.2, 0.0], [0.6, 0.0]])))
        cosine = (b - a) @ (q - p) / np.linalg.norm(b - a) / np.linalg.norm(q - p)
        assert cosine > 0.97


def test_fit_recovers_a_drawn_racket_from_one_side_on_phone():
    motion = swing(open_deg=22, sideways_deg=8)
    pictures = [Picture(SIDE, t, photo(motion, t, seed=i), wall(), BOX[:2]) for i, t in enumerate((0.0, -1 / 240, 1 / 240))]
    patch = find_strings(pictures[0].image, pictures[0].court)
    depth = float(((HIT - SIDE.centre_m) @ SIDE.rotation.T)[2])
    found = fit(pictures, np.add(patch.centre_px, BOX[:2]), patch.axis, depth + 0.1)
    assert found
    assert found[0].open_deg == pytest.approx(22, abs=6)
    assert found[0].sideways_deg == pytest.approx(8, abs=6)
