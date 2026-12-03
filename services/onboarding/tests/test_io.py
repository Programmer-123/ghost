"""Reports go only where they may, as plain JSON. Owner: aryan."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from coach.hits import REPO_ROOT
from onboarding.io import OnboardingIOError, write_json


def test_reports_never_go_to_forbidden_folders(tmp_path):
    for bad in (REPO_ROOT / "data" / "raw" / "x.json", REPO_ROOT / "docs" / "showcase" / "results.json",
                REPO_ROOT / "data" / "processed" / "trials" / "x.json"):
        with pytest.raises(OnboardingIOError):
            write_json(bad, {"report_only": True})
    p = write_json(tmp_path / "r.json", {"a": math.inf, "b": np.float64(1.5), "c": {1, 2}, "report_only": True})
    assert json.loads(p.read_text()) == {"a": "never", "b": 1.5, "c": [1, 2], "report_only": True}
