"""The sandbox child: refusals, kills, and the layers underneath the code check holding on their own. Owner: aryan.

Each run starts a fresh Python process, so this file keeps to a dozen runs on a 40-hit made-up day (MOCK).
"""

from __future__ import annotations

import numpy as np

from discovery import proposers
from discovery.sandbox import Limits, ScriptedRunner, run_instrument
from discovery.tests.conftest import run_in_process

SIG = "def instrument(swing, watch, sound=None):\n"
FAST = Limits(seconds=1.5, memory_mb=300)


def _run(day, code, limits=FAST, **switches):
    return run_instrument(code, day.payload(), day.n, limits, **switches)


def test_a_scripted_instrument_gives_the_same_values_in_the_child_and_in_its_formula(small_day) -> None:
    day, _ = small_day
    from discovery.tests.conftest import Setup  # noqa: F401  (the bench below needs no tools)

    bench = proposers.Bench(day=day, tools=None, rng=np.random.default_rng(0))  # type: ignore[arg-type]
    spec = proposers.Spec(((1.0, ("lag",)), (0.5, ("sweet",)), (0.25, ("roll_peak",))))
    code = proposers.spec_code(spec)
    got = _run(day, code, Limits(seconds=20.0))
    assert got.ok, got.error
    want = proposers.spec_values(spec, day)
    assert np.array_equal(np.isnan(got.values), np.isnan(want))
    ok = np.isfinite(want)
    assert np.allclose(got.values[ok], want[ok], rtol=1e-6, atol=1e-6)
    assert np.allclose(run_in_process(code, day)[ok], want[ok], rtol=1e-6, atol=1e-6)
    del bench


def test_refused_code_never_starts_a_child(small_day) -> None:
    day, _ = small_day
    got = _run(day, "import os\n\n" + SIG + "    return 1.0\n")
    assert not got.ok and got.error.startswith("refused before running") and got.seconds < 0.5


def test_an_endless_loop_is_killed(small_day) -> None:
    day, _ = small_day
    got = _run(day, SIG + "    while True:\n        pass\n", Limits(seconds=1.0, memory_mb=300))
    assert not got.ok and "killed" in got.error and "longer than" in got.error


def test_a_huge_allocation_is_stopped(small_day) -> None:
    day, _ = small_day
    got = _run(day, "import numpy as np\n\n" + SIG + "    return float(np.ones((200000, 200000)).sum())\n")
    assert not got.ok and ("memory" in got.error or "MemoryError" in got.error), got.error


def test_with_the_code_check_off_the_import_guard_refuses_os(small_day) -> None:
    day, _ = small_day
    got = _run(day, "import os\n\n" + SIG + "    return 1.0\n", _static=False)
    assert not got.ok and "numpy and math only" in got.error


def test_with_the_code_check_off_getattr_and_open_do_not_exist(small_day) -> None:
    day, _ = small_day
    code = ("import numpy as np\n\n" + SIG + "    if swing['contact'] > 0:\n"
            "        return float(len(open('/etc/hostname').read()))\n    return float(getattr(np, 'pi'))\n")
    got = _run(day, code, _static=False)
    assert got.ok and got.swing_errors == day.n and np.isnan(got.values).all()
    assert "NameError" in got.first_error


def test_with_the_check_and_the_guard_off_the_audit_hook_still_blocks(small_day) -> None:
    day, _ = small_day
    hostile = {
        "read": SIG + "    return float(len(open('/etc/hostname').read()))\n",
        "write": SIG + "    open('x.txt', 'w').write('a')\n    return 1.0\n",
        "socket": "import socket\n\n" + SIG + "    socket.socket()\n    return 1.0\n",
        "process": "import subprocess\n\n" + SIG + "    subprocess.run(['true'])\n    return 1.0\n",
    }
    for what, code in hostile.items():
        got = _run(day, code, _static=False, _guard=False)
        blocked = (not got.ok) or (got.swing_errors == day.n and "PermissionError" in got.first_error)
        assert blocked, (what, got)


def test_a_dunder_walk_to_os_system_is_blocked_by_the_hook(small_day) -> None:
    day, _ = small_day
    code = (SIG + "    k = [c for c in ().__class__.__bases__[0].__subclasses__() if c.__name__ == '_wrap_close']\n"
            "    k[0].__init__.__globals__['system']('true')\n    return 1.0\n")
    got = _run(day, code, _static=False)
    assert (not got.ok) or (got.swing_errors == day.n and "PermissionError" in got.first_error), got


def test_a_value_that_changes_between_two_runs_is_refused(small_day) -> None:
    day, _ = small_day
    code = "import time\n\n" + SIG + "    return time.perf_counter()\n"
    got = _run(day, code, _static=False, _guard=False)
    assert not got.ok and "deterministic" in got.error


def test_the_child_sees_hits_out_of_order_but_returns_them_in_order(small_day) -> None:
    day, _ = small_day
    code = SIG + "    return float(swing['joints'][swing['contact'], 16, 1])\n"
    got = _run(day, code)
    swings, _, _ = day.materialised()
    want = np.array([s["joints"][s["contact"], 16, 1] for s in swings])
    assert got.ok and np.allclose(got.values, want)


def test_the_scripted_runner_falls_back_to_the_real_sandbox_for_unknown_code(small_day) -> None:
    day, _ = small_day
    runner = ScriptedRunner(limits=FAST)
    got = runner.run("import os\n\n" + SIG + "    return 1.0\n", day)
    assert not got.ok and got.error.startswith("refused before running")
