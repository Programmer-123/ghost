"""The feature contract, the STAND-IN encoder and the fake encoder. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from synthview.encoder import (CHANNELS, GRID, ContractError, FeatureSet, check_contract, fake_real_encode,
                               standin_encode, standin_frame_maps)


def test_standin_contract(small_clips):
    fs = standin_encode(small_clips[0].frames)
    assert fs.features.dtype == np.float16 and fs.features.shape == (16, GRID[0] * GRID[1] * CHANNELS)
    assert fs.meta["label"] == "STAND-IN" and fs.meta["report_only"] is True
    fake = fake_real_encode(small_clips[0].frames)
    assert fake.features.shape[1] != fs.features.shape[1] and fake.meta["label"] == "FAKE"


def test_contract_refuses_bad_features(small_clips):
    fs = standin_encode(small_clips[0].frames)
    with pytest.raises(ContractError):
        check_contract(FeatureSet(fs.features.astype(np.float32), fs.meta))
    with pytest.raises(ContractError):
        check_contract(FeatureSet(fs.features[:, :-1], fs.meta))
    bad = fs.features.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ContractError):
        check_contract(FeatureSet(bad, fs.meta))
    with pytest.raises(ContractError):
        check_contract(FeatureSet(fs.features, {k: v for k, v in fs.meta.items() if k != "grid"}))
    with pytest.raises(ContractError):
        check_contract(FeatureSet(fs.features[:-1], fs.meta))


def test_hog_and_motion_channels_mean_what_they_say():
    img = np.full((2, 360, 640, 3), 40, np.uint8)
    img[:, :, 320:] = 200  # a vertical edge at x = 320: horizontal gradient, orientation bin 0
    img[1, 100:140, 100:140] = 255  # a square appears in frame 1 only
    maps = standin_frame_maps(img)
    edge = maps[0, 5, 15]  # the cell just left of the edge (x 300 to 320 at 640 wide)
    assert np.argmax(edge[:9]) == 0 and edge[0] > 0.5
    assert maps[0, :, :, 10].max() == 0.0  # no motion on the first frame
    assert maps[1, 5:7, 5:7, 10].min() > 1.0 and maps[1, 15, 25, 10] == 0.0
    assert np.allclose(maps[0, 0, 0, 11], 120 / 765, atol=0.01)
