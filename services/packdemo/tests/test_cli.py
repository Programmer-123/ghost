"""The command line and the page: mock then report writes a MOCK page and json, every numeral on the page is in
its ledger, the page refuses an unsourced number or a forbidden sentence, kit gaps show as NOT MEASURED, and
nothing is overwritten. Owner: aryan."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from report import check
from strike.kernel.guards import screen

from packdemo import analysis, cli, packs, page, session
from packdemo.io import REPO, PackdemoError, check_out, write_new

from packdemo.tests.conftest import write


def flat(html: str) -> str:
    """The page's visible text on one line, with no space before punctuation."""
    return re.sub(r"\s+([:,.;)])", r"\1", re.sub(r"\s+", " ", check.visible_text(html)))


def run(tmp_path: Path, name: str) -> tuple[str, dict]:
    out = tmp_path / name
    assert cli.main(["mock", "--pack", name, "--out", str(out)]) == 0
    assert cli.main(["report", str(out / "session.json"), "--out", str(out)]) == 0
    return (out / f"{name}_report.html").read_text(encoding="utf-8"), json.loads(
        (out / f"{name}_report.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", packs.PACKS)
def test_mock_then_report(tmp_path: Path, name: str) -> None:
    html, js = run(tmp_path, name)
    assert js["report_only"] is True and js["mock"] is True and js["label"] == "MOCK"
    assert "[ MOCK ]" in html and "Report only" in html
    assert check.unsourced(html, js["numbers"]) == []
    assert check.external_urls(html) == []
    assert "#FF8A3D" in html and "#5BE7F0" in html and "background:#000" in html
    for ent in js["numbers"].values():
        assert ent["label"] in ("MOCK", "ASSUMED", "COUNT", "PREDICTED (MOCK)")
    text = re.sub(r"\s+", " ", check.visible_text(html))
    assert not screen(text, packs.pack(name)).blocked  # the whole visible page passes the forbidden check
    assert "15.7 / d squared" in text and "NOT MEASURED" in text and "passes the shot gate" in text
    assert "never sets a target" in text and "unsigned lore" in text


def test_the_tennis_page(tmp_path: Path) -> None:
    html, js = run(tmp_path, packs.TENNIS)
    text = flat(html)
    for m in ("face angle contact: NOT MEASURED", "racket speed: NOT MEASURED", "ball speed: NOT MEASURED"):
        assert m in text
    assert "FROM RESEARCH, TO BE TESTED ON COURT" in text and "60 forehands" in text
    called = [r["id"] for r in js["analysis"]["own_best"] if r.get("called")]
    assert called == ["contact_in_front"]  # only the planted gap
    picked = {r["id"]: r["applies"] for r in js["analysis"]["picked"]}
    assert picked["contact_height_high_grip"] and not picked["contact_height_low_grip"]


def test_the_badminton_page(tmp_path: Path) -> None:
    html, js = run(tmp_path, packs.BADMINTON)
    text = flat(html)
    assert "Watch-first timing" in text and "face at prep: NOT MEASURED" in text and "PREDICTED (MOCK)" in text
    assert "45 of 48 overheads were timed by the watch" in text
    N = js["numbers"]
    assert N["fl.y.descent"]["value"] > 80 and N["fl.y.range"]["value"] < N["fl.nodrag"]["value"]
    assert N["fl.vt"]["shown"] == N["fl.vt.pack"]["shown"] == "8.0 m/s"
    fl = js["analysis"]["flight"]["yours"]
    assert fl["label"] == "PREDICTED" and fl["coefficients"]["drag_cd"]["basis"] == "DERIVED"
    called = [r["id"] for r in js["analysis"]["own_best"] if r.get("called")]
    assert called == ["contact_in_front"]


def test_a_number_in_the_file_is_not_used_without_the_kit(tennis) -> None:
    p = packs.pack(packs.TENNIS)
    rep = analysis.analyse(session.check(tennis, p), p)
    assert "ball_speed" in {m["id"] for m in rep["not_measured"]}
    tennis["kit"] = ["phone", "watch", "radar", "tape"]
    rep = analysis.analyse(session.check(tennis, p), p)
    assert rep["not_measured"] == []
    assert "face_angle_contact" in {r["id"] for r in rep["own_best"] if r["measured"]}


def test_the_page_refuses_an_unsourced_number_or_a_forbidden_sentence(badminton, monkeypatch) -> None:
    p = packs.pack(packs.BADMINTON)
    rep = analysis.analyse(session.check(badminton, p), p)
    real = page.gate_section
    monkeypatch.setattr(page, "gate_section", lambda N: real(N) + "<p>99 overheads</p>")
    with pytest.raises(page.PageError):
        page.render(rep, p)
    monkeypatch.setattr(page, "gate_section", real)
    page.render(rep, p)
    real_style = page.style_section
    monkeypatch.setattr(page, "style_section", lambda r, say_: real_style(r, say_) + say_("Jump higher."))
    with pytest.raises(packs.AdviceBlocked):
        page.render(rep, p)
    assert cli.main(["report", "/nonexistent/session.json", "--out", "/tmp/x"]) == 2


def test_bad_sessions_are_refused(tennis, badminton) -> None:
    t, b = packs.pack(packs.TENNIS), packs.pack(packs.BADMINTON)
    for broken, p in (({**tennis, "pack": packs.BADMINTON}, t), ({**tennis, "kind": "x"}, t),
                      ({**tennis, "player": {"level": "club", "style": {"grip": "frying_pan"}}}, t),
                      ({**badminton, "shuttle": "nylon"}, b), ({**tennis, "kit": ["camera"]}, t)):
        with pytest.raises(PackdemoError):
            session.check(json.loads(json.dumps(broken)), p)
    bad = json.loads(json.dumps(tennis))
    bad["strikes"][0]["measures"]["elbow_flex_made_up"] = 3.0
    with pytest.raises(PackdemoError):
        session.check(bad, t)


def test_nothing_is_overwritten_and_protected_folders_are_refused(tmp_path: Path, tennis) -> None:
    f = write_new(tmp_path / "a.txt", "one")
    with pytest.raises(PackdemoError):
        write_new(f, "two")
    for bad in ("data/raw/x", "data/processed/trials/x", "docs/showcase/x", "data/processed/sessions/x"):
        with pytest.raises(PackdemoError):
            check_out(REPO / bad)
    s = write(tmp_path, tennis)
    assert cli.main(["report", str(s), "--out", str(tmp_path / "o")]) == 0
    assert cli.main(["report", str(s), "--out", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o" / "tennis_forehand_report_2.html").is_file()
