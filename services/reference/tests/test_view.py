"""The reference in the Ghost page (Prompt 14, part 3): the violet skeleton beside a swing, the reference's wall
points on the front-wall panel, and the service routes the page calls. MOCK DATA, no API calls."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from coach import reference_tools as rt
from coach.hits import HitTableError
from coach.session_agent import SessionAgent
from coach.tests.test_session_agent import FakeClient
from reference.rows import mock_reference, mock_swing_for
from reference.tests.test_agent_tools import LATE, context, tools

L_HIP, R_HIP = 23, 24


@pytest.fixture(autouse=True)
def _no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (rt.REFERENCE_ENV, rt.SESSION_ENV, rt.PLAYER_ENV):
        monkeypatch.delenv(name, raising=False)


def a_swing(seed: int = 7, **extra: Any) -> dict[str, Any]:
    ref = mock_reference()
    swing = mock_swing_for(ref.rows[0], seed)
    return {**swing, "id": f"mock-swing-{seed}", **extra}


def hips(swing: dict[str, Any]) -> np.ndarray:
    J = np.array([f["joints"] for f in swing["frames"]], dtype=float)
    return (J[:, L_HIP] + J[:, R_HIP]) / 2


# ---- which reference the page shows -----------------------------------------------------------------

def test_the_page_shows_the_template_on_file_else_the_mock_set_only_when_asked(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(rt.ReferenceUnavailable, match="no reference template on file"):
        rt.view_source(tmp_path / "sessions")
    monkeypatch.setenv(rt.REFERENCE_ENV, "1")
    assert rt.view_source(tmp_path / "sessions").mock
    on_file = rt.ReferenceSource.mock_set()
    monkeypatch.setattr(rt.ReferenceSource, "on_file", classmethod(lambda cls, *a: on_file))
    assert rt.view_source(tmp_path / "sessions") is on_file  # a template on file wins over the MOCK set
    monkeypatch.setenv(rt.REFERENCE_ENV, "0")
    with pytest.raises(rt.ReferenceUnavailable, match="turned off"):
        rt.view_source(tmp_path / "sessions")


def test_an_unreadable_template_is_said_not_shown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(cls: Any, *args: Any) -> None:
        raise HitTableError("two players")

    monkeypatch.setattr(rt.ReferenceSource, "on_file", classmethod(broken))
    with pytest.raises(rt.ReferenceUnavailable, match="can't be read: two players"):
        rt.view_source(tmp_path)


def test_the_reference_is_drawn_at_your_size_following_your_hips(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(rt.REFERENCE_ENV, "1")
    swing = a_swing()
    out = rt.reference_swing_for(swing)
    assert out["label"] == "REFERENCE" and out["data_label"] == "MOCK" and out["shown_as"] == "REFERENCE · MOCK"
    assert out["player_id"] == "ref1" and out["mock"] is True
    drawn = out["swing"]
    assert len(drawn["frames"]) == len(swing["frames"])
    assert [f["t"] for f in drawn["frames"]] == [f["t"] for f in swing["frames"]]
    assert np.allclose(hips(drawn), hips(swing), atol=1e-4)  # it stands where the swing stands
    J, Y = (np.array([f["joints"] for f in s["frames"]], dtype=float) for s in (drawn, swing))
    forearm = lambda P: np.linalg.norm(P[:, 16] - P[:, 14], axis=1)  # noqa: E731
    assert np.allclose(forearm(J), np.median(forearm(Y)), rtol=0.01)  # your bone length, one for every frame


def test_a_backhand_gets_no_forehand_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(rt.REFERENCE_ENV, "1")
    with pytest.raises(ValueError, match="forehand drive"):
        rt.reference_swing_for(a_swing(side="backhand"))
    assert rt.stroke_of(a_swing(metadata={"stroke": "forehand"})) == "forehand"
    assert rt.stroke_of(a_swing()) is None


# ---- the reference's wall points on the front-wall panel ------------------------------------------------

def test_the_front_wall_shows_the_references_clean_hits_as_measured_points(tmp_path: Path) -> None:
    ref = tools(tmp_path)
    shown = ref.impl.show("wall", LATE[0], "Your last block against the target.")
    out = ref.annotate_show(shown)
    added = out["display"]["wall"]["reference"]
    assert added["label"] == "MOCK" and added["shown_as"] == "REFERENCE · MOCK" and added["x_from"] == "forehand side wall"
    clean = [r for r in ref.source.ref.rows if r.get("clean") is True and r.get("wall_x_m") is not None]
    assert [p["hit_id"] for p in added["points"]] == [str(r["hit_id"]) for r in clean]
    assert all(set(p) == {"hit_id", "wall_x_m", "wall_y_m"} for p in added["points"])
    assert "reference" not in shown["display"]["wall"]  # copied, never changed in place
    ghost_only = ref.impl.show("ghost", LATE[0], "The ghost.")
    assert ref.annotate_show(ghost_only) is ghost_only  # no front-wall panel, nothing to add


def test_the_show_tool_carries_the_reference_points_when_the_tools_are_on(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    ref = tools(tmp_path, ctx=ctx)
    agent = SessionAgent(ctx=ctx, client=FakeClient(), record=False, reference=ref)
    show = next(t for t in agent.tools if t.name == "show")
    out = json.loads(show.call({"view": "both", "hit_id": LATE[0], "caption": "Where your drives went."}))
    assert out["display"]["wall"]["reference"]["points"]
    plain = SessionAgent(ctx=context(tmp_path), client=FakeClient(), record=False, reference=None)
    show = next(t for t in plain.tools if t.name == "show")
    out = json.loads(show.call({"view": "wall", "hit_id": LATE[0], "caption": "Where your drives went."}))
    assert "reference" not in out["display"]["wall"]


# ---- the routes the page calls ---------------------------------------------------------------------------

@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """The service with a swing catalogue of two MOCK swings (one labelled a backhand), and none of this
    computer's own templates: no reference template and no PRO SHAPE template on file."""
    from pipeline.server import app
    from proshape import overlay as pro_overlay

    monkeypatch.setattr(rt.ReferenceSource, "on_file", classmethod(lambda cls, *a: None))
    monkeypatch.setattr(pro_overlay, "TEMPLATE", tmp_path / "no-pro-template.json")
    monkeypatch.setattr(pro_overlay, "COMPARE_JSON", tmp_path / "no-compare.json")

    for swing in (a_swing(7), a_swing(8, side="backhand")):
        (tmp_path / f"{swing['id']}.json").write_text(json.dumps(swing), encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps({"files": ["mock-swing-7.json", "mock-swing-8.json"]}))
    monkeypatch.setenv("GHOST_SWINGS_DIR", str(tmp_path))
    return TestClient(app)


def test_the_reference_route_draws_the_reference_beside_a_listed_swing(client: TestClient,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    r = client.get("/reference/swing/mock-swing-7")
    assert r.status_code == 404 and "no reference template on file" in r.json()["detail"]
    monkeypatch.setenv(rt.REFERENCE_ENV, "1")
    r = client.get("/reference/swing/mock-swing-7")
    assert r.status_code == 200
    body = r.json()
    assert body["shown_as"] == "REFERENCE · MOCK" and len(body["swing"]["frames"]) == len(a_swing(7)["frames"])
    assert client.get("/reference/swing/mock-swing-8").status_code == 422  # a backhand
    assert client.get("/reference/swing/not-listed").status_code == 404


def test_the_pro_shape_route_says_when_there_is_no_template(client: TestClient) -> None:
    r = client.get("/pro_shape/mock-swing-7")
    assert r.status_code == 404 and "PRO SHAPE" in r.json()["detail"]
    assert client.get("/pro_shape/mock-swing-7", params={"group": "juniors"}).status_code == 422
