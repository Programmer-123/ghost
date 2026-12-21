"""BuzzCore.swift (the watch) against plan.py and watcher.py (the reference).

The names and constants are read from the Swift source everywhere. Where there is a Swift compiler (a Mac, or
SWIFTC=/path/to/swiftc) the file is compiled too, fed the same samples, and must write the same log.
"""

import json
import os
import re
import shutil
import subprocess
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from buzz import plan, sim, watcher
from buzz.trials import CHECK_KEYS, HERE, LOG_KEYS, STOPPED, TRIAL_KEYS

WATCH_SRC = Path(__file__).resolve().parents[3] / "apps" / "GhostCapture" / "GhostCaptureWatch"
CORE = (WATCH_SRC / "BuzzCore.swift").read_text()
SWIFTC = os.environ.get("SWIFTC") or shutil.which("swiftc")

MAIN = """
import Foundation
// argv: seed, then the pose (3 numbers) or nothing. stdin: t x y z per line. stdout: the log.
let args = CommandLine.arguments
let pose = args.count > 2 ? BuzzVec(x: Double(args[2])!, y: Double(args[3])!, z: Double(args[4])!) : nil
var test = BuzzTest(haptic: "notification", seed: UInt64(args[1])!, pose: pose, poseFrom: "before")
var due: [BuzzTest.Order] = []
while let line = readLine() {
    let v = line.split(separator: " ").map { Double($0)! }
    if let o = test.sample(t: v[0], now: v[0], BuzzVec(x: v[1], y: v[2], z: v[3])) { due.append(o) }
    while let o = due.first, v[0] >= o.at {
        test.played(o.index, called: v[0], returned: v[0], appState: "active")
        due.removeFirst()
    }
}
let encoder = JSONEncoder()
encoder.keyEncodingStrategy = .convertToSnakeCase
print(String(data: try! encoder.encode(test.log), encoding: .utf8)!)
"""


def _camel(key: str) -> str:
    head, *rest = key.split("_")
    return head + "".join(w[:1].upper() + w[1:] for w in rest)


def _struct(name: str) -> set[str]:
    body = re.search(rf"struct {name}: Codable \{{(.*?)\n\}}", CORE, re.S).group(1)
    return set(re.findall(r"^    var (\w+)", body, re.M))


def test_the_log_has_the_keys_the_reader_reads():
    for name, keys in (("BuzzLog", LOG_KEYS), ("BuzzTrial", TRIAL_KEYS), ("BuzzPlay", CHECK_KEYS)):
        assert _struct(name) == {_camel(k) for k in keys}
    assert f'schemaVersion = "{plan.SCHEMA}"' in CORE
    assert f'poseFrom = "{HERE}"' in CORE and f'closed = "{STOPPED}"' in CORE
    assert re.search(r"^    var buzz: BuzzLog\?", (WATCH_SRC / "WatchSidecar.swift").read_text(), re.M)


def test_the_swift_constants_are_the_python_ones():
    for name in ("MEAN_N", "JUMP_G", "BEFORE_N", "BEFORE_G", "SEARCH_N", "REFRACTORY_N", "LEARN_K", "LEARN_FROM", "LEARN_TO",
                 "LEARN_CLOSE", "NEAR_G", "HOLD_N", "LEAVE_N", "SWING_G", "SWING_N", "WAIT_S"):
        m = re.search(rf"\b{_camel(name.lower())} = ([0-9.]+)", CORE)
        assert m and float(m.group(1)) == getattr(watcher, name), name
    group = re.search(r"static let group = \[(.*?)\]", CORE).group(1).split(", ")
    assert group == [a for a, c in zip(plan.ARMS, plan.COUNTS) for _ in range(c)]
    assert f"maxDelayMs: UInt64 = {plan.MAX_DELAY_MS}" in CORE
    kinds = {watcher.READY, watcher.SWING, watcher.CONTACT, watcher.NO_CONTACT, watcher.LEARNED, watcher.LEARN_HIT}
    line = re.search(r"enum Kind: String \{ case (.*?) \}", CORE).group(1)
    assert {(p.split('"')[1] if '"' in p else p) for p in line.split(", ")} == kinds
    assert len(fields(plan.Draw)) == 4


@pytest.fixture(scope="module")
def binary(tmp_path_factory):
    if not SWIFTC:
        pytest.skip("no Swift compiler here (set SWIFTC to use one)")
    d = tmp_path_factory.mktemp("swift")
    (d / "main.swift").write_text(MAIN)
    out = d / "buzzcore"
    r = subprocess.run([SWIFTC, "-swift-version", "5", str(WATCH_SRC / "BuzzCore.swift"), str(d / "main.swift"), "-o", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return out


def _stream(seed, swings=30):
    rng = np.random.default_rng(seed)
    contacts = 2.0 + np.cumsum(rng.uniform(2.5, 5.0, swings))
    t = np.arange(int((contacts[-1] + 1.0) * 100)) / 100.0 + 0.004
    k = np.minimum(np.searchsorted(contacts + 0.6, t), swings - 1)
    gain = 1 + 0.1 * rng.standard_normal(swings)
    s = np.array([sim._wrist(ti - contacts[j], gain[j]) for ti, j in zip(t, k)]) + 0.1 * rng.standard_normal((t.size, 3))
    for c in contacts[::6]:  # some preparations with no hit: the racket goes back and comes down again
        s[(t > c - 0.4) & (t < c + 0.5)] = sim.OTHER
    return t, s


@pytest.mark.parametrize("seed,pose", [(1, None), (2, None), (3, tuple(sim.POSE)), (2**63 + 11, None)])
def test_the_watch_and_the_reference_write_the_same_log(binary, seed, pose):
    t, s = _stream(seed % 1000)
    text = "".join(f"{a!r} {b[0]!r} {b[1]!r} {b[2]!r}\n" for a, b in zip(t.tolist(), s.tolist()))
    args = [str(binary), str(seed), *(repr(float(p)) for p in pose or ())]
    log = json.loads(subprocess.run(args, input=text, capture_output=True, text=True, check=True).stdout)

    events, learned = watcher.run(t, s, pose=pose)
    want = []
    for e in events:
        if e.kind == watcher.READY:
            want.append({"ready_s": e.t})
        elif e.kind == watcher.SWING:
            want[-1]["swing_s"] = e.t
        elif e.kind in (watcher.CONTACT, watcher.NO_CONTACT):
            want[-1]["closed"] = e.kind
            if e.kind == watcher.CONTACT:
                want[-1]["contact_s"] = e.t
    assert len(want) >= 15 and {w.get("closed") for w in want} >= {watcher.CONTACT, watcher.NO_CONTACT}
    assert int(log["seed"], 16) == seed and log["pose"] == pytest.approx(learned, abs=1e-12)
    assert log["pose_from"] == ("before" if pose else HERE)
    assert [(tr["index"], tr["arm"], tr["delay_ms"]) for tr in log["trials"]] == [
        (d.index, d.arm, d.delay_ms) for d in plan.draws(seed, len(want))]
    for tr, w in zip(log["trials"], want):
        got = {k: tr.get(k) for k in ("ready_s", "swing_s", "contact_s")}
        assert got == {k: w.get(k) for k in got} and tr["closed"] == w.get("closed", STOPPED)
        if tr["arm"] == plan.EARLY and tr["closed"] != STOPPED:
            assert -1e-9 <= tr["buzz_called_s"] - tr["ready_s"] - tr["delay_ms"] / 1000 < 0.0101
        elif tr["arm"] == plan.LATE and "swing_s" in tr:
            assert tr["buzz_called_s"] >= tr["swing_s"]
        elif tr["closed"] != STOPPED:
            assert "buzz_called_s" not in tr
