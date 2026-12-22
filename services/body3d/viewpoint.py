"""How wrong is the flat reading, from each spot the phone could stand, if the tracker made NO mistakes?

Real 3D bodies (AIST++, CC BY 4.0, 30 people filmed by nine cameras) are looked at by a made-up camera at every angle.
Whatever error is left is geometry: no better tracker can remove it from a flat reading.

    python -m body3d.viewpoint <folder with keypoints3d/ and ignore_list.txt> [--out result.json]
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from .angles import COCO, I, between, in_plane, joint_angles, lean, parts, separation
from .camera import picture, stand

UP = np.array([0.0, 1.0, 0.0])
FPS = 60


def moments(p: np.ndarray, apart: float = 1.5, fast: float = 3.0, fps: float = FPS) -> list[tuple[int, str]]:
    """Fast-hand moments in one recording (T, 12, 3 metres): the nearest thing in it to a hit."""
    out: list[tuple[float, int, str]] = []
    k = 3
    for side in "lr":
        w = p[:, I[f"{side}_wrist"]]
        v = np.full(len(w), 0.0)
        v[k:-k] = np.linalg.norm(w[2 * k:] - w[: -2 * k], axis=-1) * fps / (2 * k)
        out += [(s, i, side) for i, s in enumerate(np.nan_to_num(v)) if fast < s < 20]
    keep: list[tuple[int, str]] = []
    for _, i, side in sorted(out, reverse=True):
        if all(abs(i - j) >= apart * fps for j, _ in keep):
            keep.append((i, side))
    return keep


def load(folder: Path) -> dict[str, np.ndarray]:
    """One row a moment: the body, the way the hand is going (level), which arm, whose body."""
    skip = set((folder / "ignore_list.txt").read_text().split())
    body, forward, arm, who = [], [], [], []
    for f in sorted((folder / "keypoints3d").glob("*.pkl")):
        if f.stem in skip:
            continue
        with f.open("rb") as h:  # a published research file, checked by eye before this was run
            p = pickle.load(h)["keypoints3d_optim"][:, COCO] / 100
        for i, side in moments(p):
            if not np.isfinite(p[i - 3 : i + 4]).all():
                continue
            v = p[i + 3, I[f"{side}_wrist"]] - p[i - 3, I[f"{side}_wrist"]]
            v[1] = 0
            if np.linalg.norm(v) * FPS / 6 < 2:  # the hand must be going across, not only up or down
                continue
            body.append(p[i]), forward.append(v), arm.append(side), who.append(f.stem.split("_")[3])
    return {"p": np.array(body), "f": np.array(forward), "arm": np.array(arm), "who": np.array(who)}


def flat_read(d: dict[str, np.ndarray], azimuth: float, roll: float = 0.0) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{number: (value as it looks, may it be read)} for every moment, from one spot."""
    cam = stand(d["p"], d["f"], azimuth, roll=roll)
    pic = picture(cam)
    n = len(cam)
    front = front_leg(d)
    out = {}
    for name in ("knee", "arm_away", "elbow"):
        side = front if name == "knee" else d["arm"]
        v = {s: joint_angles(pic, s)[name] for s in "lr"}
        g = {s: in_plane(cam, s)[name] for s in "lr"}
        out[name] = (np.where(side == "l", v["l"], v["r"]), np.where(side == "l", g["l"], g["r"]))
    # Forward in the picture is the way the hand goes across it; read only when it goes mostly across.
    f = d["f"] / np.linalg.norm(d["f"], axis=-1, keepdims=True)
    across = np.sin(np.radians(azimuth))
    sign = np.full(n, 1.0 if across >= 0 else -1.0)
    t = trunk2(pic)
    out["lean"] = (np.degrees(np.arctan2(t[:, 0] * sign, -t[:, 1])), np.full(n, abs(across) >= 0.62))
    return out


def trunk2(pic: np.ndarray) -> np.ndarray:
    return (pic[:, 0] + pic[:, 1] - pic[:, 6] - pic[:, 7]) / 2


def front_leg(d: dict[str, np.ndarray]) -> np.ndarray:
    ahead = ((d["p"][:, I["l_ankle"]] - d["p"][:, I["r_ankle"]]) * d["f"]).sum(-1)
    return np.where(ahead > 0, "l", "r")


def truth(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    v = {s: joint_angles(d["p"], s) for s in "lr"}
    pick = lambda name, side: np.where(side == "l", v["l"][name], v["r"][name])
    f = d["f"] / np.linalg.norm(d["f"], axis=-1, keepdims=True)
    return {"knee": pick("knee", front_leg(d)), "arm_away": pick("arm_away", d["arm"]), "elbow": pick("elbow", d["arm"]), "lean": lean(d["p"], f, UP)}


def spread(e: np.ndarray) -> dict[str, float]:
    a = np.abs(e)
    return {"n": int(len(e)), "bias": round(float(np.median(e)), 1), "median": round(float(np.median(a)), 1), "p90": round(float(np.percentile(a, 90)), 1)} if len(e) else {"n": 0}


def report(d: dict[str, np.ndarray]) -> dict:
    t = truth(d)
    n = len(d["p"])
    out: dict = {"moments": n, "people": len(set(d["who"])), "by_spot": {}, "moved": {}, "tipped": {}}
    reads = {a: flat_read(d, a) for a in range(0, 360, 5)}
    for name in t:
        out["by_spot"][name] = {}
        for a in range(0, 181, 15):
            v, ok = reads[a][name]
            out["by_spot"][name][a] = {"read": round(float(ok.mean()), 2), **spread((v - t[name])[ok])}
        everywhere = [((v := reads[a][name])[0] - t[name], v[1]) for a in range(0, 360, 5)]
        out["by_spot"][name]["all, gated"] = spread(np.concatenate([e[ok] for e, ok in everywhere]))
        out["by_spot"][name]["all, not gated"] = spread(np.concatenate([e for e, _ in everywhere]))
        # The same body from two spots: every bit of difference is a change that never happened.
        out["moved"][name] = {}
        for step in (5, 10, 15, 20, 25, 30, 45):
            gap = []
            for a in range(0, 360, 5):
                (v1, k1), (v2, k2) = reads[a][name], reads[(a + step) % 360][name]
                gap.append((v2 - v1)[k1 & k2])
            out["moved"][name][step] = spread(np.concatenate(gap))
        out["tipped"][name] = {}
        for roll in (3, 6):
            v1, k1 = reads[90][name]
            v2, k2 = flat_read(d, 90, roll=roll)[name]
            out["tipped"][name][roll] = spread((v2 - v1)[k1 & k2])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    r = report(load(a.folder))
    text = json.dumps(r, indent=1)
    if a.out:
        a.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
