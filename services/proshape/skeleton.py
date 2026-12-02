"""One swing or clip as a Track: real time, GL world joints, right-handed.

Loads three things the same way:
- raw pose from pipeline.pose.extract_raw (a dict, or the .npz that extract.py saves)
- a Ghost swing JSON ({"fps", "frames": [{"t", "joints"}]}), e.g. swing_2115_fh.json
- any slice of the above
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from proshape.joints import L_WR, R_WR, as_righty, hip_mid, to_gl


@dataclass
class Track:
    id: str
    t: np.ndarray            # real seconds, one per frame
    world: np.ndarray        # (n, 33, 3) GL axes, hip-centred, racket hand = right
    fps_real: float          # real frames per second (file fps x slowdown)
    hand: str                # the player's real racket hand, before mirroring
    vis: np.ndarray | None = None   # (n, 33) visibility, if known
    img: np.ndarray | None = None   # (n, 33, 3) image landmarks in pixels, if known
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.t)

    def window(self, start: int, end: int) -> "Track":
        s = slice(max(0, start), min(len(self), end))
        return replace(self, t=self.t[s], world=self.world[s],
                       vis=None if self.vis is None else self.vis[s],
                       img=None if self.img is None else self.img[s],
                       meta=dict(self.meta, window=[int(s.start), int(s.stop)]))


def _prepare(world_mp: np.ndarray, vis: np.ndarray | None, hand: str) -> np.ndarray:
    W = np.array(world_mp, dtype=float, copy=True)
    if W.ndim != 3 or W.shape[1:] != (33, 3):
        raise ValueError("world landmarks must have shape (frames, 33, 3)")
    if vis is not None:
        W[np.asarray(vis) <= 0.1] = np.nan   # same cut as pipeline.pose.to_swing
    W = to_gl(W)
    W = W - hip_mid(W)[:, None, :]
    return as_righty(W, hand)


def guess_hand(world_mp: np.ndarray) -> str:
    """The wrist that moves fastest relative to the hips is the racket hand."""
    W = np.asarray(world_mp, dtype=float)
    rel = W - hip_mid(W)[:, None, :]
    speeds = {}
    for hand, j in (("R", R_WR), ("L", L_WR)):
        step = np.linalg.norm(np.diff(rel[:, j], axis=0), axis=1)
        speeds[hand] = np.nanpercentile(step, 98) if np.isfinite(step).any() else 0.0
    return "R" if speeds["R"] >= speeds["L"] else "L"


def from_raw(raw: dict, hand: str = "auto", slowdown: float = 1.0, id: str = "clip") -> Track:
    if not np.isfinite(slowdown) or slowdown <= 0:
        raise ValueError("slowdown must be a positive number")
    fps = float(raw["fps"])
    world = np.asarray(raw["world"], dtype=float)
    vis = np.asarray(raw["vis"], dtype=float) if raw.get("vis") is not None else None
    if hand == "auto":
        hand = guess_hand(world)
    img = np.asarray(raw["img"], dtype=float) if raw.get("img") is not None else None
    t = np.asarray(raw["t"], dtype=float) / slowdown
    return Track(id=id, t=t, world=_prepare(world, vis, hand), fps_real=fps * slowdown,
                 hand=hand, vis=vis, img=img,
                 meta={"fps_file": fps, "slowdown": float(slowdown),
                       "size": list(raw.get("size", []))})


def from_swing_json(d: dict, hand: str = "auto", id: str = "swing") -> Track:
    frames = d["frames"]
    world = np.array([f["joints"] for f in frames], dtype=float)
    t = np.array([f["t"] for f in frames], dtype=float)
    vis = (np.array([f["visibility"] for f in frames], dtype=float)
           if frames and "visibility" in frames[0] else None)
    if hand == "auto":
        hand = guess_hand(world)
    meta = {"fps_file": float(d["fps"]), "slowdown": 1.0}
    if "contactFrame" in d:
        meta["contact_frame"] = int(d["contactFrame"])
    return Track(id=str(d.get("id", id)), t=t, world=_prepare(world, vis, hand),
                 fps_real=float(d["fps"]), hand=hand, vis=vis, meta=meta)


EXTRA = ("main", "cut", "view")   # per-frame arrays from match footage (pose2.py)


def save_raw(raw: dict, path: str | Path, **meta) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {k: np.asarray(raw[k]) for k in EXTRA if k in raw}
    np.savez_compressed(path, t=raw["t"], img=raw["img"], world=raw["world"], vis=raw["vis"],
                        fps=float(raw["fps"]), size=np.asarray(raw.get("size", (0, 0))),
                        meta=json.dumps(meta), **extra)


def load_raw(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        raw = {k: z[k] for k in ("t", "img", "world", "vis")}
        raw["fps"] = float(z["fps"])
        raw["size"] = tuple(int(v) for v in z["size"])
        raw["meta"] = json.loads(str(z["meta"])) if "meta" in z else {}
        raw.update({k: z[k] for k in EXTRA if k in z})
    return raw


def load(path: str | Path, hand: str = "auto", slowdown: float = 1.0) -> Track:
    path = Path(path)
    if path.suffix == ".npz":
        return from_raw(load_raw(path), hand=hand, slowdown=slowdown, id=path.stem)
    if path.suffix == ".json":
        return from_swing_json(json.loads(path.read_text()), hand=hand, id=path.stem)
    raise ValueError(f"Unsupported skeleton file: {path} (use .npz from proshape.extract or a swing .json)")
