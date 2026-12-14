"""Tests for causal.core: the Hits record and its checks. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from causal.core import NORMAL, REPORT_ONLY, CausalError, Hits


def _hits(**over):
    args = dict(session="s", label="MOCK", features=("a", "b"), outcomes=("y",), X=np.zeros((4, 2)),
                Y=np.zeros((4, 1)), block=np.array([0, 0, 1, 1]), names=("normal", "slow"), kinds=(NORMAL, "slow"),
                times=np.array([0.0, 1.0]))
    args.update(over)
    return Hits(**args)


def test_hits_accessors():
    h = _hits(X=np.arange(8.0).reshape(4, 2))
    assert h.n == 4 and h.n_blocks == 2
    assert h.counts().tolist() == [2, 2]
    assert h.normal_blocks() == [0] and h.instructed_blocks() == [1]
    assert h.x("b").tolist() == [1.0, 3.0, 5.0, 7.0]
    assert h.column("y").tolist() == [0.0] * 4
    assert REPORT_ONLY is True


@pytest.mark.parametrize("over", [{"X": np.zeros((3, 2))}, {"Y": np.zeros((4, 2))}, {"times": np.zeros(3)},
                                  {"block": np.array([0, 0, 1, 2])}, {"block": np.array([0, 0, 1, -1])}])
def test_hits_refuses_mismatched_arrays(over):
    with pytest.raises(CausalError):
        _hits(**over)


def test_error_is_a_value_error():
    assert issubclass(CausalError, ValueError)
