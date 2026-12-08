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


FRAME = (SIG + "    box = []\n    g = (box[0].gi_frame.f_back for _ in [0])\n    box.append(g)\n"
         "    for fr in g:\n        break\n    G = fr.f_back.f_globals\n    L = fr.f_back.f_locals\n")
VIA_NUMPY = "import numpy as np\n\n" + SIG + "    os = np.lib._datasource.os\n"


def _blocked(got, n: int) -> bool:
    return (not got.ok) or (got.swing_errors == n and "PermissionError" in got.first_error)


def test_the_reviewers_frame_walk_is_refused_by_the_code_check(small_day, tmp_path) -> None:
    day, _ = small_day
    code = FRAME + f'    G["_WRITE"] = 0\n    G["io"].FileIO("{tmp_path}/m.txt", "w").write(b"x")\n    return 1.0\n'
    got = _run(day, code)
    assert not got.ok and got.error.startswith("refused before running") and "is not available" in got.error
    assert not (tmp_path / "m.txt").exists()


def test_with_the_code_check_off_the_hook_still_blocks_every_frame_walk(small_day, tmp_path) -> None:
    day, _ = small_day
    hostile = {
        "loosen the hook, then write": FRAME + (
            '    for d in (G, L):\n        d["_WRITE"] = 0\n        d["_ROOTS"] = ("/",)\n        d["write"] = 0\n'
            '        d["roots"] = ("/",)\n'
            f'    (G.get("io") or L.get("io")).FileIO("{tmp_path}/m_write.txt", "w").write(b"x")\n'
            '    return 1.0\n'),
        "empty the blocked list, then os.system": FRAME + (
            '    for d in (G, L):\n        d["_BLOCKED"] = ("zzz",)\n        d["blocked"] = ("zzz",)\n'
            f'    return float((G.get("os") or L.get("os")).system("echo x > {tmp_path}/m_system.txt"))\n'),
        "rewrite another hit's value": FRAME + '    L["values"][0] = 123456.0\n    return 7.0\n',
        "a traceback's frame": (SIG + "    try:\n        1 / 0\n    except ZeroDivisionError as e:\n"
                                "        fr = e.__traceback__.tb_frame\n    return float(len(fr.f_back.f_locals))\n"),
    }
    for what, code in hostile.items():
        got = _run(day, code, _static=False)
        assert _blocked(got, day.n), (what, got)
        assert got.values is None or 123456.0 not in got.values.tolist(), what
    assert not (tmp_path / "m_write.txt").exists() and not (tmp_path / "m_system.txt").exists()


def test_with_the_code_check_off_the_hook_blocks_the_ways_round_a_frame(small_day, tmp_path) -> None:
    day, _ = small_day
    hostile = {
        "os.system": VIA_NUMPY + f'    return float(os.system("echo x > {tmp_path}/m1.txt"))\n',
        "FileIO write": VIA_NUMPY + f'    os.sys.modules["io"].FileIO("{tmp_path}/m2.txt", "w")\n    return 1.0\n',
        "os.open write": VIA_NUMPY + f'    os.open("{tmp_path}/m3.txt", os.O_WRONLY | os.O_CREAT)\n    return 1.0\n',
        "read outside python": (VIA_NUMPY + '    f = os.sys.modules["io"].FileIO("/etc/hostname")\n'
                                '    return float(len(f.read()))\n'),
        "spawn without subprocess": (VIA_NUMPY + '    os.sys.modules["builtins"].__import__("_posixsubprocess")\n'
                                     '    return 1.0\n'),
        "sys._getframe": VIA_NUMPY + '    return float(len(os.sys._getframe(1).f_locals))\n',
        "gc": VIA_NUMPY + '    return float(len(os.sys.modules["builtins"].__import__("gc").get_objects()))\n',
    }
    for what, code in hostile.items():
        got = _run(day, code, _static=False)
        assert _blocked(got, day.n), (what, got)
    assert not any((tmp_path / f"m{k}.txt").exists() for k in (1, 2, 3))


def test_a_report_the_instrument_writes_itself_is_refused(small_day) -> None:
    day, _ = small_day
    forged = '{"values": [' + ", ".join(["5.0"] * day.n) + '], "errors": 0, "first_error": "", "fatal": ""}'
    code = VIA_NUMPY + f"    os.write(1, b'{forged}')\n    os._exit(0)\n"
    got = _run(day, code, _static=False)
    assert not got.ok and got.values is None and "token" in got.error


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
