"""The file guards: refused places, no overwrite, labelled outputs, and the tape reader. Owner: aryan."""

from __future__ import annotations

import os

import pytest

from serve import io
from serve import labels as lb
from serve.errors import BadInputError, UnsafePathError


@pytest.mark.parametrize("where", [("data", "raw", "s", "x.json"), ("data", "processed", "trials", "x.json"),
                                   ("docs", "showcase", "x.json"), ("data", "processed", "sessions", "x.json")])
def test_refuses_to_write_in_protected_places(where):
    with pytest.raises(UnsafePathError):
        io.write_json(io.REPO.joinpath(*where), lb.stamp({}, lb.MOCK))
    assert not io.REPO.joinpath(*where).exists()


def test_never_opens_the_trials_folder(tmp_path):
    with pytest.raises(UnsafePathError):
        io.check_read(io.REPO / "data" / "processed" / "trials" / "order.json")
    with pytest.raises(BadInputError):
        io.check_read(tmp_path / "missing.json")


def test_never_overwrites_and_refuses_symlinks(tmp_path):
    p = io.write_json(tmp_path / "a.json", lb.stamp({"x": 1}, lb.MOCK))
    before = p.read_text()
    with pytest.raises(BadInputError):
        io.write_json(p, lb.stamp({"x": 2}, lb.MOCK))
    assert p.read_text() == before
    os.symlink(tmp_path / "elsewhere.json", tmp_path / "link.json")
    with pytest.raises(UnsafePathError):
        io.write_json(tmp_path / "link.json", lb.stamp({}, lb.MOCK))
    assert io.new_name(tmp_path, "a", ".json").name == "a_2.json"


def test_outputs_must_be_labelled_and_report_only(tmp_path):
    with pytest.raises(BadInputError):
        io.write_json(tmp_path / "b.json", {"x": 1})
    with pytest.raises(BadInputError):
        io.write_text(tmp_path / "b.md", "# a report with no label\n")
    io.write_text(tmp_path / "c.md", "# x (MOCK, report only)\n")
    with pytest.raises(BadInputError):
        io.out_folder(tmp_path / "file.json")


def test_tape_reader_takes_box_or_court_coordinates(tmp_path):
    p = tmp_path / "tape.csv"
    p.write_text("serve_id,from_centre_m,from_service_line_m\ns001,1.2,0.4\n", encoding="utf-8")
    assert io.read_tape(p) == [{"serve_id": "s001", "from_centre_m": 1.2, "from_service_line_m": 0.4}]
    q = tmp_path / "tape.json"
    q.write_text('{"marks": [{"serve_id": "s002", "x_m": -1.0, "y_m": 15.0}]}', encoding="utf-8")
    assert io.read_tape(q)[0]["x_m"] == -1.0
    bad = tmp_path / "bad.csv"
    bad.write_text("serve_id,from_centre_m\ns001,1.2\n", encoding="utf-8")
    with pytest.raises(BadInputError):
        io.read_tape(bad)
