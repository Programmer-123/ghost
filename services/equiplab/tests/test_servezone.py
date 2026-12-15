"""servezone is serve's zone rule, copied: the text matches serve's, and the copy gives serve's own counts on
serve's own MOCK table (serve runs in its own process; it is never imported). Owner: aryan."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from equiplab import servezone as sz

SERVICES = Path(__file__).resolve().parents[2]
SERVE = SERVICES / "serve"


def _funcs(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    out = {}
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.FunctionDef):
            out.setdefault(node.name, ast.get_source_segment(text, node))
    return out


def test_the_copied_text_is_serves():
    zone, targets, court = (p.read_text(encoding="utf-8") for p in (SERVE / "zone.py", SERVE / "targets.py",
                                                                     SERVE / "court.py"))
    ours, theirs_zone, theirs_targets = _funcs(SERVICES / "equiplab" / "servezone.py"), _funcs(SERVE / "zone.py"), \
        _funcs(SERVE / "targets.py")
    for name in ("verdict", "margins"):
        assert ours[name] == theirs_zone[name], name
    for name in ("side_lo", "side_hi", "depth_lo", "depth_hi"):
        body = lambda src: src.splitlines()[-1].strip()  # noqa: E731
        assert body(ours[name]) == body(theirs_targets[name]), name
    assert "CLOSE_K = 2.0" in zone and sz.CLOSE_K == 2.0
    assert "STANDARD_HALF_M = (0.50, 0.75)" in targets and sz.STANDARD_HALF_M == (0.50, 0.75)
    assert "SIDE_MIN_M, SIDE_MAX_M = -ct.CENTRE_LINE_HALF_M, ct.BOX_WIDTH_M" in targets
    assert "DEPTH_MAX_M = ct.SERVICE_FROM_NET_M" in targets
    assert "SERVICE_FROM_NET_M = 6.40" in court and "CENTRE_LINE_HALF_M = 0.025" in court
    assert "SINGLES_WIDTH_M = 8.23" in court and "BOX_WIDTH_M = SINGLES_WIDTH_M / 2.0" in court
    assert sz.BOX_WIDTH_M == pytest.approx(8.23 / 2)


def test_judge_rules():
    z = sz.zone_from("wide", {"side": "deuce", "from_centre_m": 3.6, "from_net_m": 5.4})
    row = {"in_out": "in", "landing_side_m": 3.6, "landing_depth_m": 5.4, "landing_sd_x_m": 0.05,
           "landing_sd_y_m": 0.19}
    assert sz.judge(row, z) == sz.IN
    assert sz.judge(dict(row, landing_depth_m=6.0), z) == sz.UNSURE  # 0.15 inside, 2 sigma is 0.38
    assert sz.judge(dict(row, landing_depth_m=7.0), z) == sz.MISS
    assert sz.judge({"in_out": "net"}, z) == sz.MISS
    assert sz.judge({"in_out": "out"}, z) == sz.NO_BOUNCE
    edge = sz.zone_from("wide", {"side": "deuce", "from_centre_m": 3.9, "from_net_m": 6.0})
    assert edge.side_hi == pytest.approx(sz.BOX_WIDTH_M) and edge.depth_hi == pytest.approx(6.40)  # lines
    with pytest.raises(sz.ZoneError):
        sz.zone_from("x", {"side": "middle", "from_centre_m": 1, "from_net_m": 1})


def test_the_copy_gives_serves_own_counts(tmp_path):
    done = subprocess.run([sys.executable, "-m", "serve", "mock", "--targets", "--run", "--out", str(tmp_path)],
                          cwd=SERVICES, capture_output=True, text=True, timeout=600, check=False)
    assert done.returncode == 0, done.stderr[-600:]
    outs = list(tmp_path.rglob("reports.json"))
    assert len(outs) == 1
    reports = json.loads(outs[0].read_text())
    table = json.loads((outs[0].parent / "table.json").read_text())
    zones = {k: sz.zone_from(k, v) for k, v in table["assumed"]["target_zones"].items()}
    mine: dict[str, Counter] = {}
    for r in table["rows"]:
        if r.get("target") in zones:
            mine.setdefault(r["target"], Counter())[sz.judge(r, zones[r["target"]])] += 1
    blocks = reports["target_practice"]["sessions"][0]["blocks"]
    assert blocks, "serve's MOCK run has no target practice"
    for b in blocks:
        t = b["tally"]
        got = mine[b["block"]]
        assert (got[sz.IN], got[sz.MISS], got[sz.UNSURE], got[sz.NO_BOUNCE]) == \
            (t["in"], t["miss"], t["unsure"], t["no_bounce"]), b["block"]
