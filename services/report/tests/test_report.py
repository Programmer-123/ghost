"""Tests for the session report: labels, the number check, MOCK banner, gaps, determinism, length. Owner: aryan.

They run on the coach's MOCK hit table and copies of it changed here (a session with no wall points, a table
that does not say MOCK, two dated sessions for one pupil). No API calls, no network.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from coach.hits import MOCK_FIXTURE
from report import check, coach_page, inputs, page
from report.__main__ import main, make_report
from report.build import build
from report.ledger import LABELS

WALL_COLS = ("wall_x_m", "wall_y_m", "wall_unc_m", "miss_m", "launch_elev_deg", "launch_dir_deg")
CORNERS = "wall point: court corners not in view"


@pytest.fixture(scope="module")
def mock_report() -> tuple[str, dict]:
    return make_report("mock", "P01")


def _mock_data() -> dict:
    return json.loads(MOCK_FIXTURE.read_text(encoding="utf-8"))


def _write_json_session(folder: Path, data: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "hits.json").write_text(json.dumps(data), encoding="utf-8")
    return folder


def no_wall_session(tmp: Path) -> Path:
    data = _mock_data()
    for r in data["rows"]:
        for c in WALL_COLS:
            r[c] = None
        r["clean"] = False
        r["flags"] = CORNERS
    return _write_json_session(tmp / "nowall", data)


def unlabelled_parquet(tmp: Path) -> Path:
    """The MOCK rows in a parquet whose flags don't say MOCK: read as a real (MEASURED) table."""
    rows = [dict(r, flags="") for r in _mock_data()["rows"]]
    folder = tmp / "elsewhere"
    folder.mkdir()
    path = folder / "hits.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def test_every_number_has_a_label_a_unit_and_a_source(mock_report):
    _, data = mock_report
    assert len(data["numbers"]) > 30
    for key, ent in data["numbers"].items():
        assert ent["label"] in LABELS, key
        assert ent["unit"], key
        assert ent["source"], key
        assert isinstance(ent["value"], (int, float)), key
        assert check.numerals(ent["shown"]), key


def test_mock_numbers_are_labelled_mock_or_predicted_mock(mock_report):
    _, data = mock_report
    labels = {e["label"] for e in data["numbers"].values()}
    assert "MEASURED" not in labels and "PREDICTED" not in labels
    assert "MOCK" in labels and "PREDICTED (MOCK)" in labels


def test_no_number_on_the_page_that_is_not_in_report_json(mock_report):
    text, data = mock_report
    assert check.unsourced(text, data["numbers"]) == []
    # and the check does catch one
    assert check.unsourced(text.replace("Spin", "Spin 37.5"), data["numbers"]) == ["37.5"]


def test_the_check_sets_dates_and_ids_aside():
    nums = {"a": {"shown": "42.6 m/s"}}
    assert check.unsourced("<p>5 Dec 2026, 2026-12-05, mock-2026-12-05-009, P01: 42.6 m/s</p>", nums) == []
    assert check.unsourced("<p>42.7 m/s</p>", nums) == ["42.7"]


def test_mock_banner_on_mock_data_and_not_otherwise(tmp_path, mock_report):
    text, data = mock_report
    assert data["mock"] is True
    assert 'class="mock"' in text and "Made-up demo data" in text
    real_text, real = make_report(str(unlabelled_parquet(tmp_path)), "P02")
    assert real["mock"] is False
    assert 'class="mock"' not in real_text
    assert {e["label"] for e in real["numbers"].values()} <= {"MEASURED", "PREDICTED", "ASSUMED", "COUNT"}
    assert check.unsourced(real_text, real["numbers"]) == []


def test_missing_measurements_are_shown_with_their_reason(tmp_path):
    text, data = make_report(str(no_wall_session(tmp_path)), "P03")
    whats = {n["what"]: n["why"] for n in data["not_measured"]}
    assert whats["Distance from your target on the front wall"] == CORNERS
    assert whats["Height the ball hit the front wall"] == CORNERS
    assert CORNERS in check.visible_text(text)
    assert "What we could not measure this time" in text
    assert "miss_m.all" not in data["numbers"]
    assert check.unsourced(text, data["numbers"]) == []
    # with no clean shot there is no fix, and the page says why rather than inventing one
    assert data["fix"].get("fix") is None and data["fix"]["none_why"]
    assert "No fix this time" in text
    assert any("corners of the front wall" in a for a in data["advice"])


def test_spin_and_bounce_are_always_said_when_not_measured(mock_report):
    _, data = mock_report
    whats = [n["what"] for n in data["not_measured"]]
    assert "Spin" in whats and any("bounced" in w for w in whats)


def test_the_page_makes_no_external_requests(mock_report):
    text, _ = mock_report
    assert check.external_urls(text) == []
    assert not re.search(r"(?:src|href)\s*=\s*[\"']?\s*(?:https?:)?//", text, re.I)
    assert "http://" not in text and "https://" not in text
    assert check.external_urls('<img src="https://x.test/a.png"><style>@import "//x.test/b.css"</style>') == [
        "https://x.test/a.png", "//x.test/b.css"]


def test_output_is_deterministic(tmp_path):
    for d in ("a", "b"):
        assert main(["build", "mock", "--player", "P01", "--out", str(tmp_path / d)]) == 0
    for name in ("report.html", "report.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_fits_two_a4_pages_by_budget(mock_report):
    text, data = mock_report
    assert "@page{size:A4" in text and ".p2{break-before:page" in text  # page 1 on its own sheet
    visible = re.sub(r"\s+", " ", check.visible_text(text))
    assert len(visible) < 6500  # about 2 A4 pages with the figure and the measures table
    page1 = re.sub(r"\s+", " ", check.visible_text(text[:text.index('id="page2"')]))
    assert len(page1) < 2400  # page 1 is for the player: few words (and checked by printing from Chrome)
    assert len(data["measured"]) <= 8 and len(data["not_measured"]) <= 9 and len(data["advice"]) <= 3
    assert text.count("<section") <= 9


def test_sections_and_fix_are_filled_from_the_mock_table(mock_report):
    text, data = mock_report
    for heading in ("The key improvement", "The cause and how to fix it", "See it in yourself", "Next session:",
                    "The detail", "Your one fix, in numbers", "What we measured", "Best shots against worst shots",
                    "What we could not measure this time", "Next session: try this", "How these numbers were made"):
        assert heading in text
    fix = data["fix"]
    assert fix["fix"] and fix["cue"] and not check.numerals(fix["cue"])
    assert data["numbers"]["fix.gain_middle"]["label"] == "PREDICTED (MOCK)"
    assert data["skeleton"]["label"] == "MOCK" and "typical" in data["skeleton"] and "ghost" in data["skeleton"]
    assert "<svg" in text and page.GHOST in text and page.YOU in text
    assert "swing" not in data["skeleton"]["typical"]  # the frames stay out of report.json


def test_a_saved_coach_turn_is_number_checked(tmp_path):
    sess = inputs.load("mock")
    base = build(sess, "P01")
    speed = base["numbers"]["speed_launch_mps.all"]["shown"]
    run = {"label": "RECORDED", "run_id": "r1", "session": sess.table.session, "mock": True, "live_api": False,
           "turns": [{"turn": 1, "events": [
               {"type": "text", "text": f"Your median launch was {speed}. "},
               {"type": "text", "text": "It was 99.9 m/s once. Turn more."},
               {"type": "cue", "cue": "Show your back to the wall."},
               {"type": "done", "ok": True, "cue": "Show your back to the wall."}]}]}
    path = tmp_path / "r1.json"
    path.write_text(json.dumps(run), encoding="utf-8")
    rep = build(inputs.load("mock"), "P01", coach_run_path=path)
    assert rep["coach"]["used"] and rep["coach"]["dropped"] == 1
    assert all("99.9" not in s for s in rep["coach"]["sentences"])
    text = page.render(rep)
    assert "Show your back to the wall." in text and check.unsourced(text, rep["numbers"]) == []
    other = dict(run, session="another")
    path.write_text(json.dumps(other), encoding="utf-8")
    rep2 = build(inputs.load("mock"), "P01", coach_run_path=path)
    assert rep2["coach"]["used"] is False


def test_coach_summary_across_pupils(tmp_path):
    d1 = _mock_data()
    d2 = copy.deepcopy(d1)
    for d, name in ((d1, "mock-2026-12-01"), (d2, "mock-2026-12-08")):
        d["session"]["session"] = name
        for r in d["rows"]:
            r["session"] = name
            r["hit_id"] = r["hit_id"].replace("mock-2026-12-05", name)
    for r in d2["rows"]:
        if r["miss_m"] is not None:
            r["miss_m"] = round(r["miss_m"] * 0.8, 3)
    a = _write_json_session(tmp_path / "s1", d1)
    b = _write_json_session(tmp_path / "s2", d2)
    summ = coach_page.summarise([str(b), str(a), "mock"], ["P01", "P01", "P02"])
    rows = {r["player"]: r for r in summ["pupils"]}
    assert rows["P01"]["session"] == "mock-2026-12-08" and rows["P01"]["sessions"] == 2
    ch = summ["numbers"]["P01.miss_change"]
    assert ch["label"] == "MOCK" and ch["value"] > 0
    assert rows["P02"]["change_why"].startswith("first session")
    html_text = coach_page.render(summ)
    assert check.unsourced(html_text, summ["numbers"]) == [] and 'class="mock"' in html_text
    assert main(["coach", str(a), str(b), "--players", "P01,P01", "--out", str(tmp_path / "c")]) == 0
    assert (tmp_path / "c" / "coach.html").is_file() and (tmp_path / "c" / "coach.json").is_file()


def test_bad_input_exits_2(tmp_path, capsys):
    assert main(["build", str(tmp_path / "nothing"), "--player", "P01", "--out", str(tmp_path / "o")]) == 2
    assert not (tmp_path / "o").exists()


def test_owner_lines_no_em_dashes_short_lines():
    pkg = Path(__file__).resolve().parents[1]
    for p in list(pkg.glob("*.py")) + list((pkg / "tests").glob("*.py")):
        text = p.read_text(encoding="utf-8")
        assert chr(0x2014) not in text and chr(0x2013) not in text, p.name
        assert all(len(line) <= 120 for line in text.splitlines()), p.name
        if p.name != "__init__.py" or text.strip():
            assert "Owner: aryan." in text.split('"""')[1], p.name
