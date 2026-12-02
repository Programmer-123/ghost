"""The Apple Watch layout (WristMotion.csv) loads beside the phone layout, which keeps working."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from sync.synth import EPOCH_NS, watch_recording, write_export, write_watch_export
from sync.watch import export_start_unix_s, watch_events
from wrist.impact import G
from wrist.load import LoadError, load_recording
from wrist.watch_export import is_sensor_export, list_tables, read_table, start_unix_s, watch_layout

KNOCKS = [3.0, 3.5, 4.0, 20.0, 20.5]
KINDS = ["still", "still", "still", "swing", "swing"]


@pytest.fixture()
def truth():
    return watch_recording(KNOCKS, KINDS, duration_s=24.0, seed=4)


def test_a_wristmotion_export_in_g_loads_as_the_watch(tmp_path, truth):
    export = write_watch_export(tmp_path / "watch", truth, units="g")
    assert watch_layout(export) == "motion" and is_sensor_export(export)
    rec = load_recording(export)
    assert rec.device == "watch" and rec.rate_hz == 100.0 and rec.orientation == "quaternion"
    assert rec.mock and any("in g" in n for n in rec.notes)
    user = truth.acc - np.array([0.0, 0.0, G])
    n = min(rec.t.size, truth.t.size)
    assert np.allclose(rec.acc[:n], user[:n], atol=1e-4 * G)  # back in m/s^2, gravity removed
    assert np.allclose(rec.gyro[:n], truth.gyro[:n], atol=1e-5)
    assert np.allclose(np.linalg.norm(rec.quat, axis=1), 1.0)


def test_metres_per_second_squared_are_told_apart_by_the_gravity_columns(tmp_path, truth):
    a = load_recording(write_watch_export(tmp_path / "g", truth, units="g"))
    b = load_recording(write_watch_export(tmp_path / "ms2", truth, units="m/s^2"))
    assert any("m/s^2" in n for n in b.notes)
    assert np.allclose(a.acc, b.acc, atol=1e-4 * G)


def test_the_combined_csv_style_loads(tmp_path, truth):
    export = write_watch_export(tmp_path / "combined", truth, combined=True)
    assert "wristMotion_rotationRateX" in list_tables(export)[-1]["columns"]
    rec = load_recording(export)
    assert rec.device == "watch" and rec.quat is not None
    assert start_unix_s(export) is None  # no Unix time in this style: the sync searches wider


def test_the_watch_wins_over_the_phone_in_the_same_export_unless_asked(tmp_path, truth):
    export = write_watch_export(tmp_path / "both", truth, phone_files=True)
    assert load_recording(export).device == "watch"
    phone = load_recording(export, device="phone")
    assert phone.device == "phone" and np.allclose(phone.gyro, 0.0)
    phone_only = write_export(tmp_path / "phone", truth)
    assert load_recording(phone_only).device == "phone"
    with pytest.raises(LoadError, match="no watch motion file"):
        load_recording(phone_only, device="watch")
    with pytest.raises(ValueError):
        load_recording(export, device="tablet")


def test_split_watch_files_load_too(tmp_path, truth):
    folder = write_export(tmp_path / "split", truth)
    for old, new in (("Accelerometer", "WatchAccelerometer"), ("Gyroscope", "WatchGyroscope")):
        (folder / f"{old}.csv").rename(folder / f"{new}.csv")
    assert watch_layout(folder) == "split"
    rec = load_recording(folder)
    assert rec.device == "watch" and rec.orientation == "none"
    assert any("m/s^2" in n for n in rec.notes)
    n = min(rec.t.size, truth.t.size)
    assert np.allclose(rec.acc[:n], truth.acc[:n], atol=1e-4)


def test_rotation_rates_in_degrees_are_converted(tmp_path, truth):
    export = write_watch_export(tmp_path / "deg", truth)
    path = export / "WristMotion.csv"
    lines = path.read_text().splitlines()
    out = [lines[0]]
    for line in lines[1:]:
        cells = line.split(",")
        cells[2:5] = [f"{np.degrees(float(c)):.6f}" for c in cells[2:5]]
        out.append(",".join(cells))
    path.write_text("\n".join(out) + "\n")
    rec = load_recording(export)
    assert any("deg/s" in n for n in rec.notes)
    n = min(rec.t.size, truth.t.size)
    assert np.allclose(rec.gyro[:n], truth.gyro[:n], atol=1e-4)


def test_the_listing_start_time_and_zip_form(tmp_path, truth):
    export = write_watch_export(tmp_path / "watch", truth, battery=(0.81, 0.79))
    names = [f["name"] for f in list_tables(export)]
    assert names == ["Metadata.csv", "WatchBattery.csv", "WristMotion.csv"]
    assert list_tables(export)[2]["rows"] == truth.t.size
    assert start_unix_s(export) == pytest.approx(EPOCH_NS / 1e9, abs=1e-3)
    assert export_start_unix_s(export) == pytest.approx(EPOCH_NS / 1e9, abs=1e-3)
    battery = read_table(export, "watchbattery")
    assert battery.cols["batterylevel"].tolist() == [0.81, 0.79]
    zipped = Path(shutil.make_archive(str(tmp_path / "watch_zip"), "zip", export))
    assert load_recording(zipped).device == "watch"
    assert not is_sensor_export(tmp_path / "nothing-here")


def test_the_sync_finds_claps_and_impacts_in_a_watch_export(tmp_path, truth):
    rec = load_recording(write_watch_export(tmp_path / "watch", truth))
    found = watch_events(rec)
    assert [e.kind for e in found] == KINDS
    assert all(abs(e.t - (k + 0.0075)) < 0.006 for e, k in zip(found, KNOCKS))  # half-way up a 15 ms rise
