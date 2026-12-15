"""The page's JavaScript physics against task.py: scripted pushes and a simulated person, run in node. Owner: aryan.

The physics is the <script id="teachloop-physics"> block of page/study.html, loaded as it is (no copy). When node
is not installed the tests skip; `python -m teachloop page-check` then prints the same golden values to compare
by hand in a browser console.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from teachloop.demonstrators import block, draw_person, expert
from teachloop.experiment import rng_for
from teachloop.params import Params
from teachloop.session import SCRIPTED, page_check, replay, segments_to_actions, task_settings
from teachloop.task import start_states

P = Params()
PAGE = Path(__file__).resolve().parents[1] / "page" / "study.html"
TOL = 1e-9


def node() -> str | None:
    return shutil.which("node") or next((p for p in ("/opt/node22/bin/node", "/usr/local/bin/node",
                                                     "/opt/homebrew/bin/node") if os.path.exists(p)), None)


def physics_source() -> str:
    m = re.search(r'<script id="teachloop-physics">(.*?)</script>', PAGE.read_text(encoding="utf-8"), re.S)
    assert m, "page/study.html has no <script id=\"teachloop-physics\"> block"
    return m.group(1)


RUNNER = """
const fs = require("fs");
const T = new Function(fs.readFileSync(process.argv[2], "utf8") + "\\nreturn TeachPhysics;")();
const job = JSON.parse(fs.readFileSync(0, "utf8"));
const out = job.cases.map(c => { const r = T.replay(job.params, c.start, c.actions);
  return {finalBox: r.finalBox, states: r.states, success: T.success(r.finalBox, job.params)}; });
process.stdout.write(JSON.stringify(out));
"""


def run_js(tmp_path: Path, cases: list[dict]) -> list[dict]:
    exe = node()
    if exe is None:
        pytest.skip("node is not installed, so the page's physics cannot run here: compare by hand with "
                    "`python -m teachloop page-check` in a browser console")
    (tmp_path / "physics.js").write_text(physics_source(), encoding="utf-8")
    (tmp_path / "run.js").write_text(RUNNER, encoding="utf-8")
    job = {"params": {k: v for k, v in task_settings(P).items() if k != "label"}, "cases": cases}
    res = subprocess.run([exe, str(tmp_path / "run.js"), str(tmp_path / "physics.js")], input=json.dumps(job),
                         capture_output=True, text=True, timeout=60, check=True)
    return json.loads(res.stdout)


def test_the_physics_block_has_no_numbers_of_its_own():
    """Every task setting comes from the session file (params.py), so the page cannot drift from task.py."""
    src = physics_source()
    for name in ("0.05", "0.015", "0.04", "0.4", "0.75", "0.35", "0.03", "0.15"):
        assert not re.search(rf"(?<![\d.e-]){re.escape(name)}(?![\d])", src), name


def test_scripted_pushes_match_task_py(tmp_path):
    cases = [{"start": s, "actions": segments_to_actions(segs).tolist()} for s, segs in SCRIPTED.values()]
    out = run_js(tmp_path, cases)
    moved = 0
    for (name, (start, segs)), js in zip(SCRIPTED.items(), out):
        py = replay(start, segments_to_actions(segs), P)
        assert np.abs(np.asarray(js["finalBox"]) - py).max() < TOL, name
        moved += np.abs(py - np.asarray(start[2:])).max() > 0.01
    assert moved == len(SCRIPTED)  # every scripted push really moves the box


def test_a_simulated_persons_demos_match_state_by_state(tmp_path):
    starts = start_states(6, np.random.default_rng(5), P.task)
    who = [expert(), draw_person("parity", rng_for(9, 0), P.population)]
    cases, pys = [], []
    for i, person in enumerate(who):
        d, _ = block(person, 6, rng_for(9, i + 1), P, starts=starts)
        for j in range(6):
            cases.append({"start": [*starts.pusher[j], *starts.box[j]], "actions": d.actions[j].tolist()})
            pys.append((d.states[j], d.final_box[j]))
    out = run_js(tmp_path, cases)
    from teachloop.task import success
    for js, (states, final) in zip(out, pys):
        assert np.abs(np.asarray(js["states"]) - states).max() < TOL
        assert np.abs(np.asarray(js["finalBox"]) - final).max() < TOL
        assert js["success"] == bool(success(final[None], P.task)[0])


def test_page_check_prints_the_golden_values_and_console_lines():
    text = page_check(P)
    for name, (start, segs) in SCRIPTED.items():
        box = replay(start, segments_to_actions(segs), P)
        assert f"// {name}: task.py gives [{box[0]:.12f}" in text
    assert text.count("TeachPhysics.replay(") == len(SCRIPTED)
