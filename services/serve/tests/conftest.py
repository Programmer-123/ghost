"""Shared MOCK fixtures for the serve tests. Owner: aryan."""

from __future__ import annotations

import pytest

from serve import camera as cm
from serve import homography as hg
from serve import marks, mock
from serve import table as tb
from serve import watchjoin as wj


@pytest.fixture(scope="session")
def small():
    """A small MOCK session (16 serves, bounce clicks as the table models them) with its labels, calibration, watch
    join and table."""
    s = mock.make(n_first=10, n_second=3, n_flat=3, n_damp=6, gap_s=5.0, seed=11, cam=cm.mock_camera(),
                  bounce_click="model")
    lab = marks.replay(mock.log_records(s))
    lab["meta"] = marks.check_meta(lab["meta"])
    cal = hg.calibrate(lab["court_points"], lab["meta"]["size"])
    contacts = [x["contact_frame"] / s.meta["fps"] for x in lab["serves"] if x["contact_frame"] is not None]
    join = wj.join_from_contacts(s.watch, contacts)
    table = tb.build(lab, cal, s.pose, join, mock=True)
    return {"s": s, "lab": lab, "cal": cal, "join": join, "table": table}
