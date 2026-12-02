"""Contact sheets (reference/contact_sheet.py): your five phases above the reference's. MOCK DATA, no API calls."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from reference import contact_sheet as cs
from reference.normalise import normalise
from reference.synth import synthetic_swing

cv2 = pytest.importorskip("cv2")

CLIP_W, CLIP_H = 320, 240


def side(row: str, hand: str = "R", seed: int = 0, clip: Path | None = None, mock: bool = True,
         swing: dict | None = None) -> cs.Side:
    swing = swing if swing is not None else synthetic_swing(hand=hand, seed=seed, swing_id=f"{row}-{seed}")
    return cs.Side(row, f"{row}-{seed}", swing, normalise(swing, hit_id=f"{row}-{seed}"), clip, mock)


def with_pixels(swing: dict) -> dict:
    """The swing with each frame's joints seen by a phone (px) and its frame number in the clip (clipFrame)."""
    out = json.loads(json.dumps(swing))
    for i, f in enumerate(out["frames"]):
        J = np.asarray(f["joints"], dtype=float)
        f["px"] = [[CLIP_W / 2 + 60 * x, CLIP_H / 2 + 60 * y] for x, y, _ in J]  # MediaPipe world: y down
        f["clipFrame"] = i
    return out


def write_clip(path: Path, n: int) -> Path:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (CLIP_W, CLIP_H))
    assert out.isOpened()
    for i in range(n):
        img = np.full((CLIP_H, CLIP_W, 3), (40 + i % 100, 90, 140), np.uint8)
        out.write(img)
    out.release()
    return path


def test_five_phases_in_order_and_held_when_the_swing_stops_short() -> None:
    s = side("you")
    frames = cs.phase_frames(s.norm)
    assert list(frames) == list(cs.PHASE_NAMES) == ["backswing", "top", "forward", "contact", "finish"]
    order = [frames[p]["frame"] for p in cs.PHASE_NAMES]
    assert order == sorted(order) and len(set(order)) == 5
    assert frames["contact"]["frame"] == s.norm.marks["contact"] and frames["contact"]["t_ms"] == pytest.approx(0.0)
    assert frames["top"]["phase_time"] == pytest.approx(0.0, abs=0.05) and not frames["top"]["held"]
    start = s.norm.marks["top"] - 2  # the clip starts at the top of the backswing
    cut = dict(s.swing, frames=s.swing["frames"][start:], contactFrame=s.swing["contactFrame"] - start)
    short = cs.phase_frames(normalise(cut))
    assert short["backswing"]["held"] and short["backswing"]["frame"] == 0
    assert not any(short[p]["held"] for p in ("top", "forward", "contact", "finish"))


def test_the_sheet_is_two_rows_of_five_with_no_numbers_and_a_long_edge_under_2400() -> None:
    sheet = cs.build_sheet(side("you"), side("reference", seed=3))
    h, w = sheet.image.shape[:2]
    assert max(h, w) <= cs.MAX_LONG_EDGE_PX and w == 5 * cs.PANEL_W + 6 * cs.GAP_PX
    info = sheet.info
    assert info["label"] == "MOCK" and info["phases"] == list(cs.PHASE_NAMES)
    assert set(info["panels"]) == set(cs.PANELS) and len(cs.PANELS) == 10
    assert info["rows"]["you"]["colour"] == "orange" and info["rows"]["reference"]["colour"] == "violet"
    assert info["rows"]["you"]["source"] == "skeleton"  # no px / clipFrame in a plain swing file
    assert "pixel landmarks" in info["rows"]["you"]["why_not_video"][0]
    assert "no numbers" in info["text_on_picture"]
    # The top row is drawn in orange and the bottom in violet (BGR), each only in its own row.
    top = sheet.image[cs.HEADER_PX:cs.HEADER_PX + cs.PANEL_H]
    bottom = sheet.image[cs.HEADER_PX + cs.PANEL_H + cs.GAP_PX:]
    orange, violet = np.array(cs.COLOURS["you"]), np.array(cs.COLOURS["reference"])
    assert (np.abs(top.astype(int) - orange).sum(axis=2) < 10).sum() > 500
    assert (np.abs(bottom.astype(int) - violet).sum(axis=2) < 10).sum() > 500
    assert (np.abs(top.astype(int) - violet).sum(axis=2) < 10).sum() == 0


def test_a_real_sheet_is_not_labelled_mock() -> None:
    sheet = cs.build_sheet(side("you", mock=False), side("reference", mock=False))
    assert sheet.info["label"] == "MEASURED" and "MOCK" not in sheet.info["text_on_picture"]
    with pytest.raises(cs.ContactSheetError, match="top row is you"):
        cs.build_sheet(side("reference"), side("you"))


def test_a_left_handed_reference_is_mirrored_to_swing_like_a_right_hander() -> None:
    sheet = cs.build_sheet(side("you"), side("reference", hand="L", seed=2))
    ref = sheet.info["rows"]["reference"]
    assert ref["mirrored"] is True and ref["hand"] == "L"
    assert sheet.info["rows"]["you"]["mirrored"] is False
    # A mirrored lefty draws like the righty: the two skeleton rows are near copies of each other.
    righty = cs.build_sheet(side("you"), side("reference", hand="R", seed=2)).image
    lefty = sheet.image
    rows = slice(cs.HEADER_PX + cs.PANEL_H + cs.GAP_PX, None)
    assert np.mean(np.abs(lefty[rows].astype(int) - righty[rows].astype(int))) < 3.0


def test_video_panels_come_from_the_clip_when_the_swing_file_has_pixel_landmarks(tmp_path: Path) -> None:
    swing = with_pixels(synthetic_swing(seed=4, swing_id="you-4"))
    clip = write_clip(tmp_path / "IMG_0001.avi", len(swing["frames"]))
    you = side("you", swing=swing, clip=clip, seed=4)
    sheet = cs.build_sheet(you, side("reference", seed=5))
    assert sheet.info["rows"]["you"]["source"] == "video" and sheet.info["rows"]["you"]["why_not_video"] == []
    assert sheet.info["rows"]["reference"]["source"] == "skeleton"
    # Without the clip on this computer the same file falls back to the skeleton, and says why.
    gone = cs.build_sheet(side("you", swing=swing, clip=tmp_path / "missing.avi", seed=4), side("reference", seed=5))
    assert gone.info["rows"]["you"]["source"] == "skeleton"
    assert gone.info["rows"]["you"]["why_not_video"] == ["the phone clip is not on this computer"]


def test_a_mirrored_video_panel_flips_the_picture_and_the_skeleton_together() -> None:
    img = np.zeros((CLIP_H, CLIP_W, 3), np.uint8)
    img[:, :150] = (0, 255, 0)  # the left of the frame is green
    pts: list[tuple[float, float] | None] = [None] * 33
    # The body on the left of the crop, one long arm reaching out to the right.
    for j, (x, y) in {11: (150, 80), 12: (160, 80), 14: (190, 110), 16: (230, 140), 23: (150, 150), 24: (160, 150),
                      25: (150, 190), 26: (160, 190), 27: (150, 230), 28: (160, 230)}.items():
        pts[j] = (float(x), float(y))
    plain = cs.video_panel(img, pts, (0, 0, 255), mirror=False)
    mirrored = cs.video_panel(img, pts, (0, 0, 255), mirror=True)
    assert plain.shape == mirrored.shape == (cs.PANEL_H, cs.PANEL_W, 3)
    drawn = lambda p: np.argwhere((p[:, :, 2] > 200) & (p[:, :, 1] < 60))[:, 1].mean()  # noqa: E731 - red columns
    green = lambda p: np.argwhere(p[:, :, 1] > 200)[:, 1].mean()  # noqa: E731
    assert drawn(plain) < cs.PANEL_W / 2 < drawn(mirrored)  # the skeleton's weight moves across
    assert green(plain) < cs.PANEL_W / 2 < green(mirrored)  # and the picture under it moves with it


def test_sheets_are_saved_by_content_hash_and_zoom_reads_them_back(tmp_path: Path) -> None:
    sheet = cs.build_sheet(side("you"), side("reference", seed=3))
    sid = cs.save_sheet(sheet, tmp_path, extra={"session": "mock"})
    assert cs.SHEET_ID.match(sid) and (tmp_path / f"{sid}.png").is_file()
    img, info = cs.load_sheet(tmp_path, sid)
    assert img.shape == sheet.image.shape and info["session"] == "mock" and info["sheet_id"] == sid
    assert cs.save_sheet(cs.build_sheet(side("you"), side("reference", seed=3)), tmp_path) == sid  # same picture
    whole, z = cs.zoom(tmp_path, sid, "you:contact")
    assert z["scale"] == pytest.approx(cs.ZOOM_MAX) and max(whole.shape[:2]) <= cs.ZOOM_LONG_EDGE_PX
    part, z = cs.zoom(tmp_path, sid, "reference:top", [0.25, 0.1, 0.75, 0.6])
    assert z["box"] == [0.25, 0.1, 0.75, 0.6] and z["label"] == "MOCK" and part.shape[0] > 0
    assert cs.jpeg(part)[:2] == b"\xff\xd8" and cs.png(part)[:4] == b"\x89PNG"


@pytest.mark.parametrize("panel, box, match", [
    ("you:middle", None, "panel"),
    ("you:contact", [0.5, 0.5, 0.55, 0.9], "at least"),
    ("you:contact", [0.6, 0.1, 0.2, 0.9], "left"),
    ("you:contact", [0.1, 0.1, 1.2, 0.9], "0 to 1|between"),
    ("you:contact", [0.1, 0.2, 0.3], "four"),
])
def test_zoom_refuses_a_bad_panel_or_box(tmp_path: Path, panel: str, box: list[float] | None, match: str) -> None:
    sid = cs.save_sheet(cs.build_sheet(side("you"), side("reference", seed=3)), tmp_path)
    with pytest.raises(cs.ContactSheetError, match=match):
        cs.zoom(tmp_path, sid, panel, box)


@pytest.mark.parametrize("bad", ["../../etc/passwd", "0123", "g" * 16, "", "0123456789ABCDEF"])
def test_a_sheet_id_is_sixteen_hex_characters_never_a_path(tmp_path: Path, bad: str) -> None:
    with pytest.raises(cs.ContactSheetError):
        cs.sheet_path(tmp_path, bad)
    with pytest.raises(cs.ContactSheetError):
        cs.zoom(tmp_path, bad, "you:contact")


def test_an_unknown_sheet_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(cs.ContactSheetError, match="no contact sheet"):
        cs.zoom(tmp_path, "0" * 16, "you:contact")
