"""The ear, the radar driver on a pretend board, the notebook, the page and the box around them. Owner: aryan."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from coachkit import box, core, fakeradar, ops243, page, parts, power, scene, trigger
from coachkit.store import Store, load

BALL, STAND = parts.BALLS["tennis"], parts.TENNIS_STAND


def _samples(seed):
    return fakeradar.shots(parts.OPS243A, STAND, BALL, scene.VERDICT, core.rng_for("test", 20, seed), [],
                           rcs_dbsm=-31.0)


def _board(fake, **kw):
    return ops243.Ops243(fake.path, parts.OPS243A, label=core.MOCK, settle_s=0.05, **kw)


def _soon(true, seconds=2.0):
    end = time.monotonic() + seconds
    while not true() and time.monotonic() < end:
        time.sleep(0.01)
    return true()


# ---- the ear -----------------------------------------------------------------------------------------------------

def test_hears_each_hit_once_in_the_wind():
    rng = core.rng_for("test", 10)
    at = [1.5, 3.0, 4.2, 6.0]
    ear = trigger.Ear()
    x = trigger.mock_sound(at, [-10.0, -14.0, -12.0, -16.0], 7.0, rng)
    got = [n / trigger.RATE for block in np.array_split(x, 700) for n, _ in ear.feed(block)]
    assert len(got) == 4 and np.allclose(got, at, atol=0.004)


def test_a_quieter_court_next_door_is_left_out_after_learning():
    rng = core.rng_for("test", 11)
    ear = trigger.Ear()
    learnt = [lev for _, lev in ear.feed(trigger.mock_sound([1.2, 2.4], [-10.0, -12.0], 3.5, rng))]
    assert len(learnt) == 2
    ear.learn(learnt)
    assert ear.feed(trigger.mock_sound([1.0, 2.0], [-34.0, -36.0], 3.0, rng)) == []
    with pytest.raises(core.KitError):
        ear.learn([-20.0])


def test_the_sound_is_late_by_its_flight():
    assert trigger.late_s(3.43, card_s=0.0) == pytest.approx(0.011, abs=1e-6)


# ---- the driver ----------------------------------------------------------------------------------------------------

def test_never_listens_outside_the_uk_band():
    fake = fakeradar.FakeBoard(_samples(1))
    try:
        b = _board(fake)
        b.start()
        assert fake.heard[0] == "PI"  # transmitter off before anything else
        assert fake.heard.index("T=2") < fake.heard.index("PA")
        assert parts.uk_ok(b.radar.f_hz)
        b.arm()
        iq = b.fetch()
        assert iq.shape == (4096,) and np.std(iq) > 0
        assert set(fake.air_steps) == {2}
        b.close()
        assert _soon(lambda: not fake.on_air)
    finally:
        fake.close()


def test_a_board_that_ignores_the_frequency_stays_silent():
    fake = fakeradar.FakeBoard(_samples(2))
    fake.step_ghz = 0.0  # it says 24.125 whatever it is told
    try:
        with pytest.raises(core.KitError, match="24.125"):
            _board(fake).start()
        assert not fake.on_air and "PA" not in fake.heard
    finally:
        fake.close()


@pytest.mark.parametrize("fault,error", [("short", core.LostShot), ("garbled", core.LostShot),
                                         ("silent", core.KitError)])
def test_a_broken_reading_is_an_error_not_a_number(fault, error, monkeypatch):
    monkeypatch.setattr(ops243, "READ_S", 0.5)
    fake = fakeradar.FakeBoard(_samples(3))
    try:
        b = _board(fake)
        b.start()
        b.arm()
        fake.fault = fault
        with pytest.raises(error):
            b.fetch()
    finally:
        fake.close()


def test_the_power_switch_is_off_first_and_the_transmitter_is_told_off_before_anything_else():
    fake, calls = fakeradar.FakeBoard(_samples(4)), []
    try:
        b = _board(fake, power=lambda on: calls.append((on, len(fake.heard))))
        b.start()
        assert calls == [(False, 0), (True, 0)] and fake.heard[0] == "PI"
        b.close()
        assert calls[-1][0] is False
    finally:
        fake.close()


def test_the_power_pin_command():
    asked = []
    power.pi_pin(17, run=lambda cmd, **kw: asked.append(cmd))(True)
    assert asked == [["pinctrl", "set", "17", "op", "dh"]]
    with pytest.raises(core.KitError):
        power.pi_pin(40)

    def broken(cmd, **kw):
        raise FileNotFoundError(cmd[0])

    with pytest.raises(core.KitError, match="GPIO 17"):
        power.pi_pin(17, run=broken)(True)


def test_no_board_at_all():
    with pytest.raises(core.KitError, match="USB"):
        ops243.Ops243("/dev/there-is-no-such-radar", parts.OPS243A).start()


# ---- the notebook ------------------------------------------------------------------------------------------------

def test_pulling_the_power_loses_at_most_the_last_line(tmp_path):
    st = Store(tmp_path, core.MOCK)
    st.choose("before", "  Al   ex ")
    st.add(30.0, 0.3, "", iq=np.zeros(4096, complex))
    st.add(None, None, "no ball seen")
    st.mark(1, "in")
    st.mark(2, "out")
    st.mark(2, "")
    with st.path.open("a") as fh:
        fh.write('{"schema": "coachkit-shot-v1", "sho')
    rows = load(st.path)
    assert [(r["speed_mps"], r["mark"], r["player"]) for r in rows] == [(30.0, "in", "Al ex"), (None, "", "Al ex")]
    again = Store(tmp_path, core.MOCK)
    assert again.set_name == "before" and len(again.rows) == 2
    st.path.write_text("{oops\n" + st.path.read_text())
    with pytest.raises(core.KitError, match="line 1"):
        load(st.path)


def test_a_session_never_mixes_mock_and_measured(tmp_path):
    Store(tmp_path, core.MOCK).add(30.0, 0.3, "")
    with pytest.raises(core.KitError):
        Store(tmp_path, core.MEASURED)
    with pytest.raises(core.KitError):
        Store(tmp_path / "x", "ALMOST")


def test_marks_and_names_are_checked(tmp_path):
    st = Store(tmp_path, core.MOCK)
    for bad in ((1, "in"), (0, "in")):
        with pytest.raises(core.KitError):
            st.mark(*bad)
    st.choose("after", "=HYPERLINK(1)")
    st.add(30.0, 0.3, "")
    with pytest.raises(core.KitError):
        st.mark(1, "maybe")
    assert "'=HYPERLINK(1)" in st.csv_text()
    with pytest.raises(core.KitError):
        st.choose("during", "")


def test_the_clock_comes_from_the_phone(tmp_path):
    st = Store(tmp_path, core.MOCK)
    st.set_clock(1.9e9)
    assert abs(st.add(30.0, 0.3, "")["t_unix_s"] - 1.9e9) < 5.0
    with pytest.raises(core.KitError):
        st.set_clock(12.0)


# ---- the page ------------------------------------------------------------------------------------------------------

@pytest.fixture
def site(tmp_path):
    st = Store(tmp_path, core.MOCK)
    st.add(30.0, 0.3, "")
    server = page.serve(st, st.snapshot, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield st, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def _post(url, body, header=True):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"X-Ghost-Kit": "1"} if header else {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as exc:
        return exc.code


def test_the_page_and_its_buttons(site):
    st, url = site
    html = urllib.request.urlopen(url, timeout=5).read().decode()
    assert "In target" in html and "http://" not in html and "https://" not in html  # nothing from the internet
    assert _post(url + "/api/mark", {"shot": 1, "mark": "in"}) == 200 and st.rows[0]["mark"] == "in"
    assert _post(url + "/api/set", {"set": "after", "player": "Alex"}) == 200 and st.set_name == "after"
    now = json.loads(urllib.request.urlopen(url + "/api/now", timeout=5).read())
    assert now["label"] == core.MOCK and now["sets"]["other"]["hits"] == 0
    assert b"speed_mph" in urllib.request.urlopen(url + "/shots.csv", timeout=5).read()


def test_the_page_refuses_strangers_and_rubbish(site):
    st, url = site
    assert _post(url + "/api/mark", {"shot": 1, "mark": "in"}, header=False) == 403
    assert _post(url + "/etc/passwd", {}) == 403
    for body in (b"", b"[1]", b"{", b"x" * 5000, {"shot": 99, "mark": "in"}, {"shot": "x", "mark": "in"},
                 {"shot": None, "mark": "in"}):
        assert _post(url + "/api/mark", body) == 400
    assert _post(url + "/api/clock", {"unix_s": "nan"}) == 400
    assert st.rows[0]["mark"] == ""


# ---- the whole box -------------------------------------------------------------------------------------------------

def _sound(n, seed):
    return iter(np.array_split(trigger.mock_sound([1.0 + 2.0 * k for k in range(n)], [-12.0] * n, 2.0 * n + 0.5,
                                                  core.rng_for("test", 30, seed), wind_db=-90.0), 1000 * n))


def test_hits_go_from_sound_to_the_notebook(tmp_path):
    truth: list[float] = []
    src = fakeradar.shots(parts.OPS243A, STAND, BALL, scene.VERDICT, core.rng_for("test", 31), truth, rcs_dbsm=-31.0)
    fake = fakeradar.FakeBoard(src)
    try:
        st = Store(tmp_path, core.MOCK)
        unit = box.Box(_board(fake), _sound(3, 1), st, BALL, STAND, late_s=0.0)
        unit.clock = lambda: 0.0  # the test's sound is not in real time, so nothing piles up
        unit.run()
    finally:
        fake.close()
    assert len(st.rows) == 3
    got = [(r["speed_mps"], v) for r, v in zip(st.rows, truth) if r["speed_mps"] is not None]
    assert len(got) >= 2 and all(abs(a / b - 1) < 0.03 for a, b in got)
    assert {r["label"] for r in st.rows} == {core.MOCK}
    assert unit.ear.floor_db == (min(unit.loud) - 10.0 if len(got) == 3 else -45.0)  # learnt from real hits only
    snap = unit.snapshot()
    assert snap["verdict"] == "" and snap["state"] == "ready"


class _Broken:
    radar, label = parts.OPS243A, core.MOCK

    def __init__(self, stop):
        self.starts, self.stop = 0, stop

    def start(self):
        self.starts += 1
        if self.starts > 1:
            self.stop()

    def arm(self): ...

    def fetch(self):
        raise core.LostShot("the radar sent a broken reading: one shot is lost")

    def close(self): ...


def test_broken_readings_are_written_down_and_the_third_restarts_the_radar(tmp_path, monkeypatch):
    monkeypatch.setattr(box, "RETRY_S", 0.0)
    st = Store(tmp_path, core.MOCK)
    board = _Broken(lambda: unit.stop.set())
    unit = box.Box(board, _sound(3, 2), st, BALL, STAND, late_s=0.0)
    unit.one_hit(0.0, -20.0)
    unit.one_hit(1.0, -20.0)
    with pytest.raises(core.KitError, match="in a row"):
        unit.one_hit(2.0, -20.0)
    assert [r["speed_mps"] for r in st.rows] == [None] * 3 and "broken" in st.rows[0]["why"]


def test_a_mock_radar_cannot_write_a_measured_session(tmp_path):
    with pytest.raises(core.KitError):
        box.Box(_Broken(lambda: None), iter(()), Store(tmp_path, core.MEASURED), BALL, STAND)
