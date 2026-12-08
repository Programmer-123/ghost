"""The line finder: finds rendered lines where the true camera puts them, and not in noise. MOCK. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from autocal import court as ct
from autocal import lines as ln
from autocal import render as rd
from autocal import solve as sv
from autocal.camera import Camera, focal_from_fov, look_at
from autocal.errors import InputError


@pytest.fixture(scope="module")
def clean():
    C = np.array([3.6, 1.3, 9.4])
    cam = Camera(f=focal_from_fov(1920, 1080, 69.4), cx=959.5, cy=539.5, R=look_at(C, [3.0, 1.0, 3.0]), C=C)
    look = rd.Look(noise_sd=3.0, blur_sd_px=1.2, shake_px=0.0, jpeg_quality=80)
    img = rd.render(cam, look, seed=3)
    return cam, img, ln.features(img)


def test_bands_and_corners_are_found_where_the_true_camera_puts_them(clean):
    cam, _img, feat = clean
    md = sv.model(0.05)
    uv, nrm, hw, vis = sv._geometry(cam, md, np.zeros(sv.N_THETA))
    idx = np.nonzero(vis)[0]
    got = ln.search(feat, uv[idx], nrm[idx], md.S.kind[idx], hw[idx], 6.0)
    ridge = md.S.kind[idx] == ct.RIDGE
    assert got.ok[ridge].mean() > 0.9
    assert abs(float(np.median(got.offset[ridge & got.ok]))) < 0.3  # px: no bias in the band centres
    assert float(np.percentile(np.abs(got.offset[ridge & got.ok]), 90)) < 1.0
    step = ~ridge & got.ok
    assert step.sum() > 50
    assert float(np.median(np.abs(got.offset[step]))) < 1.0


def test_noise_alone_is_not_lines():
    rng = np.random.default_rng(5)
    img = np.clip(200 + 14 * rng.standard_normal((540, 960, 3)), 0, 255).astype(np.uint8)
    feat = ln.features(img)
    sol = sv.solve(feat, focal_from_fov(960, 540, 69.4), True)
    assert not sol.found
    assert feat.line_share < 0.05


def test_the_median_of_frames_removes_what_moves():
    base = np.full((120, 200, 3), 220, np.uint8)
    frames = []
    for x in (10, 80, 150):
        f = base.copy()
        f[40:80, x:x + 30] = 20
        frames.append(f)
    assert np.array_equal(ln.combine(frames), base)
    with pytest.raises(InputError):
        ln.combine([])
    with pytest.raises(InputError):
        ln.combine([base, base[:, :100]])
    with pytest.raises(InputError):
        ln.features(np.zeros((10, 10), np.uint8))
