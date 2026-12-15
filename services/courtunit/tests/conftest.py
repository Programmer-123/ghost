"""Shared MOCK scenes for the courtunit tests: each drawn frame is judged once per test run. Owner: aryan."""

from __future__ import annotations

import pytest

from courtunit import fit, lines, place, synth


def _run(cam, camera: str, fov: float | None, seed: int = 1, **kw):
    img = synth.render(cam, seed=seed)
    feat = lines.features(img)
    f = fit.fit(feat, camera, fov)
    return place.judge(f, feat, camera, cam.width, cam.height, {"source": "MOCK"}, **kw), cam


@pytest.fixture(scope="session")
def good_a():
    return _run(synth.good_view_a(), "A", None)


@pytest.fixture(scope="session")
def dec11_a():
    return _run(synth.dec11_view_a(), "A", 69.0)


@pytest.fixture(scope="session")
def view_b():
    return _run(synth.view_b(), "B", 69.4)


@pytest.fixture(scope="session")
def placement_1x():
    """placement's ranked 1x spot (PLACEMENT.md section 5, row 2, copied as numbers): 0.40 m from the right wall,
    2.75 m behind the back wall glass, 1.90 m up, yaw -28, pitch -17. It gives up the out line."""
    from courtunit import court as ct
    from courtunit.camera import make

    cam = make(1920, 1080, 69.0, (ct.W - 0.40, 1.90, ct.L + 2.75), -28.0, -17.0)
    img = synth.render(cam, seed=2)
    feat = lines.features(img)
    return fit.fit(feat, "A", 69.0), feat
