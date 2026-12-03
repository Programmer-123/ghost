"""PRO SHAPE's pose on one of your swings, for the Ghost 3D view (Prompt 14). Owner: aryan.

    overlay(swing, group="all") -> {"label": "PRO SHAPE · SHAPE ONLY", "poses": [...], "group_note": ..., ...}

The pro template's pose at each phase mark (top, forward, contact, finish), placed on your hips at that mark by
proshape.compare (its overlay_mediapipe_axes), turned into the swing file's own axes (a y-up pipeline file is read
y-up: proshape.skeleton.Y_UP_FILE), then moved to where your hips are in the swing file at that frame, so it stands
where your swing stands. The page draws it as a dashed violet skeleton, labelled PRO SHAPE · SHAPE ONLY. Shape only:
no speed, timing or ball flight, and it never picks a fix. A pose that doesn't stand the way you stand at its frame
(upside down, or turned to face the other way) is never sent: ProShapeUnavailable says why.

group is the player's "compare me with" setting (all, men or women). When too few men's or women's pro swings
are on file, choose() falls back to all pros and group_note says so.

The template is data/processed/pro_shape/pro_template.json (made on the Mac by Prompt 16). Without it,
data/processed/pro_shape/compare.json (python -m proshape.compare <swing> --json ...) is used when it was made for
this swing, in whatever group it was made with, and when its pose stands the way you stand on this copy of the swing.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from proshape import PHASES
from proshape.compare import DEFAULT_TEMPLATE, compare
from proshape.shape import load_sensitivity
from proshape.skeleton import Y_UP_FILE, from_swing_json
from proshape.template import GROUPS, choose

SHOWN_AS = "PRO SHAPE · SHAPE ONLY"
TEMPLATE = DEFAULT_TEMPLATE
COMPARE_JSON = DEFAULT_TEMPLATE.parent / "compare.json"
L_SH, R_SH, L_HIP, R_HIP = 11, 12, 23, 24
SOURCE_KEYS = ("id", "url", "player", "credit", "title", "channel", "license")


class ProShapeUnavailable(LookupError):
    """Neither the PRO SHAPE template nor a compare.json for this swing is on this computer, or its pose doesn't
    stand the way you stand on this swing."""


def _finite(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _nearest_frame(frames: list[dict], t: float) -> int:
    return min(range(len(frames)), key=lambda i: abs(float(frames[i]["t"]) - t))


def _poses(swing: dict, overlay: dict[str, list], marks_t: dict[str, float], axes: str | None) -> list[dict[str, Any]]:
    """Each phase's pose at the frame nearest its mark, turned from MediaPipe's axes into the swing file's own
    (axes is how proshape read the file: "y-up" or "mediapipe"), with that frame's hip midpoint added back (the pose
    is hip-centred: proshape centres every frame on the hips before it places the pro pose)."""
    turn = [float(v) for v in Y_UP_FILE] if axes == "y-up" else [1.0, 1.0, 1.0]
    frames = swing["frames"]
    out = []
    for phase in PHASES:
        if phase not in overlay or phase not in marks_t:
            continue
        t = float(marks_t[phase])
        i = _nearest_frame(frames, t)
        J = frames[i]["joints"]
        hip = [(float(J[L_HIP][k]) + float(J[R_HIP][k])) / 2 for k in range(3)]
        joints: list[list[float] | None] = []
        for p in overlay[phase]:
            xyz = [v for v in (_finite(v) for v in p) if v is not None] if isinstance(p, (list, tuple)) else []
            joints.append([round(v * k + h, 4) for v, k, h in zip(xyz, turn, hip)] if len(xyz) == 3 == len(p) else None)
        out.append({"phase": phase, "t": round(t, 5), "frame": i, "joints": joints})
    return out


def _points(joints: list) -> np.ndarray:
    """(33, 3) floats, NaN where a joint is missing."""
    out = np.full((len(joints), 3), np.nan)
    for j, p in enumerate(joints):
        xyz = [v for v in (_finite(v) for v in p) if v is not None] if isinstance(p, (list, tuple)) else []
        if len(xyz) == 3 == len(p):
            out[j] = xyz
    return out


def _stands_like_you(swing: dict, poses: list[dict[str, Any]]) -> bool:
    """Whether every pose stands the way you stand at its frame: its torso (mid-hip to mid-shoulder) points the
    way yours does, and its hip line (left hip to right hip) runs the way yours does. proshape places the pro on
    your hips facing your way, so a pose read in the wrong axes (upside down) or made from another copy of the swing
    (turned half a turn) fails. A check either side can't make (a joint missing) is skipped."""
    for pose in poses:
        pro, you = _points(pose["joints"]), _points(swing["frames"][pose["frame"]]["joints"])
        for P, Q in (((pro[L_SH] + pro[R_SH] - pro[L_HIP] - pro[R_HIP]), (you[L_SH] + you[R_SH] - you[L_HIP] - you[R_HIP])),
                     (pro[R_HIP] - pro[L_HIP], you[R_HIP] - you[L_HIP])):
            d = float(np.dot(P, Q))
            if math.isfinite(d) and d <= 0:
                return False
    return True


def _sources(template: dict) -> list[dict[str, Any]]:
    out = []
    for s in template.get("sources") or []:
        if isinstance(s, dict):
            item = {k: s.get(k) for k in SOURCE_KEYS if s.get(k) is not None}
            url = item.get("url")
            if url is not None and not (isinstance(url, str) and url.startswith("https://")):
                item.pop("url")  # only plain https links reach the page
            out.append(item)
    return out


def _result(swing: dict, result: dict, group: str, made_from: str) -> dict[str, Any]:
    tpl = result.get("template") or {}
    # A compare.json from before proshape recorded swing_axes read every swing file in MediaPipe's axes.
    axes = result.get("swing_axes") or "mediapipe"
    return {
        "label": SHOWN_AS,
        "swing": swing.get("id"),
        "compare_me_with": group,
        "group": tpl.get("group", "all"),
        "group_note": result.get("group_note") or "",
        "n_swings": tpl.get("n_swings"),
        "n_clips": tpl.get("n_clips"),
        "status": tpl.get("status"),  # "hand-checked, N pro swings, not independently validated", or None
        "hand": result.get("hand"),
        "note": result.get("note"),
        "made_from": made_from,
        "poses": _poses(swing, result.get("overlay_mediapipe_axes") or {}, result.get("marks_t") or {}, axes),
        "sources": _sources(tpl),
    }


def overlay(swing: dict, group: str = "all", template_path: Path | None = None,
            compare_json: Path | None = None) -> dict[str, Any]:
    """The pro pose at each phase on this swing (see the module docstring). Raises ProShapeUnavailable when no
    template or matching compare.json is on file, and ValueError for a group that isn't all, men or women or a
    swing PRO SHAPE can't mark."""
    if group not in GROUPS:
        raise ValueError(f"group must be one of {list(GROUPS)}")
    meta = swing.get("metadata") if isinstance(swing.get("metadata"), dict) else {}
    if "backhand" in (swing.get("stroke"), swing.get("side"), meta.get("stroke"), meta.get("side")):
        raise ValueError("PRO SHAPE is forehand drives and this swing is labelled a backhand")
    hit = str(swing.get("id", "")).split("@")[0]  # the catalogue adds @folder when two files share a name
    template_path = TEMPLATE if template_path is None else template_path
    compare_json = COMPARE_JSON if compare_json is None else compare_json
    if Path(template_path).is_file():
        template, note = choose(template_path, group)
        track = from_swing_json(swing, id=hit)
        out = _result(swing, compare(track, template, load_sensitivity(), note=note), group, "pro template")
        if not _stands_like_you(swing, out["poses"]):
            raise ProShapeUnavailable("its pose doesn't stand the way you stand on this swing, so it isn't drawn")
        return out
    if Path(compare_json).is_file():
        saved = json.loads(Path(compare_json).read_text(encoding="utf-8"))
        if isinstance(saved, dict) and str(saved.get("swing")) == hit:
            out = _result(swing, saved, group, "compare.json")
            if not _stands_like_you(swing, out["poses"]):
                raise ProShapeUnavailable(
                    "compare.json's pose for this swing doesn't stand the way you stand on it (it was made from another "
                    "copy of the swing, or before PRO SHAPE read y-up swing files the right way up), so it isn't drawn: "
                    "run python -m proshape.compare on this swing again")
            if out["group"] != group and not out["group_note"]:
                out["group_note"] = (f"compare.json was made with {out['group']} pros and the template isn't on this "
                                     "computer, so this shows that group.")
            return out
    raise ProShapeUnavailable("no PRO SHAPE template on this computer (Prompt 16 makes it on the Mac)")


__all__ = ["COMPARE_JSON", "SHOWN_AS", "TEMPLATE", "ProShapeUnavailable", "overlay"]
