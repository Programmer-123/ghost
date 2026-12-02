"""The attitude-lag check (audit H4) finds a lag that was put in, and none when there is none."""

from __future__ import annotations

import numpy as np
import pytest

from sync.synth import integrate_attitude, swing_gyro_recording
from wrist.load import Recording
from wrist.stream_lag import attitude_lag, attitude_speed_dps

SWINGS = [3.0, 6.1, 9.0, 12.2, 15.0, 18.3, 21.0, 24.1, 27.0, 30.2]


def _with_attitude(lag_s: float, seed: int = 1) -> Recording:
    rec = swing_gyro_recording(SWINGS, 34.0, seed=seed)
    rec.quat = integrate_attitude(rec.t, rec.gyro, lag_s)
    return rec


@pytest.mark.parametrize("lag_ms", [0.0, 4.0, 12.0, -6.0])
def test_a_known_lag_is_recovered_within_a_millisecond(lag_ms):
    out = attitude_lag(_with_attitude(lag_ms / 1000))
    assert out is not None and out["trusted"]
    assert out["lag_ms"] == pytest.approx(lag_ms, abs=1.0)
    assert out["roll_error_deg_at_1500"] == pytest.approx(abs(out["lag_ms"]) * 1.5, abs=0.02)


def test_the_attitude_speed_matches_a_steady_turn():
    t = np.arange(0, 1, 0.01)
    gyro = np.tile([0.0, 0.0, np.radians(500.0)], (t.size, 1))
    t_mid, speed = attitude_speed_dps(t, integrate_attitude(t, gyro))
    assert np.allclose(speed, 500.0, atol=0.01) and t_mid[0] == pytest.approx(0.005)


def test_no_quaternions_or_no_swings_gives_none():
    rec = _with_attitude(0.0)
    assert attitude_lag(Recording(t=rec.t, acc=rec.acc, gyro=rec.gyro, quat=None, rate_hz=rec.rate_hz,
                                  orientation="none", mock=True, source="x")) is None
    still = Recording(t=rec.t, acc=rec.acc, gyro=rec.gyro * 0.01, quat=rec.quat, rate_hz=rec.rate_hz,
                      orientation="quaternion", mock=True, source="x")
    assert attitude_lag(still) is None
