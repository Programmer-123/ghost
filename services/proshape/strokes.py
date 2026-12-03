"""Forehand or backhand, read from the swing itself.

    python -m proshape.strokes --train     # learn from court-corner calls, your own swings and your pro labels
    python -m proshape.strokes --report    # print the last training report again

Why it changed (2 Dec 2026). The first version took the racket hand per swing (the faster wrist) and called a
forehand when the racket wrist was on the racket side of the hip line at contact. Seen from behind, a backhand is
played side-on, so at contact the wrist sits on the "forehand" side of the hip line, and in a backhand the free arm
often moves faster than the racket arm, so the free arm was taken for the racket. On eight matches between
right-handers, the old labels called 7% of the swings from the backhand corners backhands.

Now:
- The racket hand comes from the clip list, per player (manifest.py), never from one swing.
- features(): the pose from 0.4 s before contact to 0.3 s after, sampled at fixed real times, in a frame where +u is
  the player's racket side as seen from where they face (camera behind: image right; camera in front: image left;
  left-handers mirrored), hip-centred, in torso lengths. Both arms as the pose model labels them, the same cues
  without labels (the higher wrist, the wrist further from the hips), world positions and shoulder and hip turn.
- A learned classifier (gradient boosting) gives P(forehand). It is trained on this computer only and saved next
  to the swings (stroke_model.pkl, git-ignored, never committed): python -m proshape.strokes --train.
- Without a trained model, the rule: the racket wrist's side of the hips 0.12 s before contact plus at contact.
- A call below MIN_CONFIDENCE is "unknown", and the swing stays out of the template.

Training data, in order of trust (weights in WEIGHTS):
1. your labels of pro swings from the label page (labelpage.py, stroke_labels.jsonl);
2. your own labelled swings (own_sources.json, a list of pose files with contact times and strokes, kept on this
   computer), capped at OWN_SHARE of the pro weight so the model is not tuned to one player;
3. court-corner calls on pro match swings (weak_label): a swing from a deep or front corner, close to a side wall,
   is a forehand on the racket side and a backhand on the other. Swings from the middle of the court get no call.
Every number in the report is leave-one-out: each match, and each of your own sources, is predicted by a model
trained without it.
"""

from __future__ import annotations

import argparse
import json
import pickle
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

OFFS = (-0.40, -0.30, -0.20, -0.12, -0.06, 0.0, 0.06, 0.12, 0.20, 0.30)   # real seconds from contact
WINDOW_S = (0.6, 0.5)            # pose read around contact (before, after)
MIN_CONFIDENCE = 0.7             # |2p - 1| below this: unknown
RULE_GAIN = 4.0                  # rule score (torso lengths) to a pseudo-probability, p = sigmoid(gain x score)
RULE_KEYS = ("t-12_rw_u", "t+0_rw_u")
MIN_TRACKED = 0.6                # share of the window with both wrists and shoulders found; below it: unknown
WEIGHTS = {"label page": 3.0, "own": 1.0, "court corner": 1.0}
OWN_SHARE = 0.25                 # own swings weigh at most this share of the pro swings in total
DEEP_Y, FRONT_Y = 7.0, 4.0       # court-corner call: behind 7 m or in front of 4 m from the front wall
SIDE_M = 2.1                     # and within 2.1 m of a side wall
COURT_W = 6.4
MATCH_S = 0.15                   # a label belongs to the swing of the same clip and player slot within this of contact

L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, NOSE = 11, 12, 13, 14, 15, 16, 23, 24, 0
_SWAP = np.arange(33)
for _a, _b in [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)] + [(i, i + 1) for i in range(11, 33, 2)]:
    _SWAP[_a], _SWAP[_b] = _b, _a


def canonical(img: np.ndarray, world: np.ndarray, hand: str, view: str) -> tuple[np.ndarray, np.ndarray]:
    """Image points as (u, v): u towards the player's racket side, v up. World points as (x, y, z): x the player's
    racket side, y up, z the way a player facing the front wall faces. view is where the camera stands."""
    uv = np.stack([img[..., 0], -img[..., 1]], axis=-1).astype(float)
    xyz = np.stack([world[..., 0], -world[..., 1], world[..., 2]], axis=-1).astype(float)
    if view == "front":
        uv[..., 0] *= -1
        xyz[..., 0] *= -1
        xyz[..., 2] *= -1
    if hand == "L":
        uv, xyz = uv[..., _SWAP, :], xyz[..., _SWAP, :]
        uv[..., 0] *= -1
        xyz[..., 0] *= -1
    elif hand != "R":
        raise ValueError("hand must be 'R' or 'L'")
    return uv, xyz


def _at(t: np.ndarray, X: np.ndarray, tq: np.ndarray, max_gap_s: float = 0.1) -> np.ndarray:
    """X (n, ...) at times tq, linear between tracked frames, NaN outside them or across longer gaps."""
    flat = X.reshape(len(X), -1)
    out = np.full((len(tq), flat.shape[1]), np.nan)
    idx = np.flatnonzero(np.isfinite(flat).all(axis=1))
    if len(idx) >= 2:
        ts = t[idx]
        for k, q in enumerate(tq):
            j = int(np.searchsorted(ts, q))
            if j < len(ts) and abs(ts[j] - q) < 1e-9:
                out[k] = flat[idx[j]]
            elif 0 < j < len(ts) and ts[j] - ts[j - 1] <= max_gap_s:
                w = (q - ts[j - 1]) / (ts[j] - ts[j - 1])
                out[k] = (1 - w) * flat[idx[j - 1]] + w * flat[idx[j]]
    return out.reshape((len(tq),) + X.shape[1:])


def _pick(a: np.ndarray, b: np.ndarray, key) -> tuple[np.ndarray, np.ndarray]:
    ka, kb = key(a), key(b)
    return (a, b) if np.nan_to_num(ka, nan=-np.inf) >= np.nan_to_num(kb, nan=-np.inf) else (b, a)


def features(img, world, t_real, i_contact: int, hand: str = "R", view: str = "behind",
             vis=None) -> dict[str, float] | None:
    """Stroke features for the swing whose contact is frame i_contact. img/world/vis are whole clips or windows;
    t_real is real seconds per frame. None when the torso is never found around contact."""
    t = np.asarray(t_real, dtype=float)
    tc = float(t[i_contact])
    a, b = int(np.searchsorted(t, tc - WINDOW_S[0])), int(np.searchsorted(t, tc + WINDOW_S[1], side="right"))
    t = t[a:b]
    img = np.array(img[a:b], dtype=float)
    world = np.array(world[a:b], dtype=float)
    if vis is not None:
        bad = np.asarray(vis[a:b]) <= 0.1            # the same cut as pipeline.pose.to_swing
        img[bad], world[bad] = np.nan, np.nan
    if len(t) < 3:
        return None
    uv, xyz = canonical(img, world, hand, view)
    hip_uv, sh_uv = (uv[:, L_HIP] + uv[:, R_HIP]) / 2, (uv[:, L_SH] + uv[:, R_SH]) / 2
    hip_x, sh_x = (xyz[:, L_HIP] + xyz[:, R_HIP]) / 2, (xyz[:, L_SH] + xyz[:, R_SH]) / 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tor_px = np.nanmedian(np.linalg.norm(sh_uv - hip_uv, axis=1))
        tor_m = np.nanmedian(np.linalg.norm(sh_x - hip_x, axis=1))
    if not (np.isfinite(tor_px) and tor_px > 0 and np.isfinite(tor_m) and tor_m > 0):
        return None
    U = (uv - hip_uv[:, None, :]) / tor_px
    W = (xyz - hip_x[:, None, :]) / tor_m
    Uq, Wq = _at(t, U, tc + np.array(OFFS)), _at(t, W, tc + np.array(OFFS))
    f: dict[str, float] = {}
    for k, off in enumerate(OFFS):
        p = f"t{int(round(off * 100)):+d}"
        u, x = Uq[k], Wq[k]
        hi, lo = _pick(u[R_WR], u[L_WR], lambda q: q[1])
        far, near = _pick(u[R_WR], u[L_WR], lambda q: np.linalg.norm(q))
        f.update({p + "_hi_u": hi[0], p + "_hi_v": hi[1], p + "_lo_u": lo[0], p + "_lo_v": lo[1],
                  p + "_far_u": far[0], p + "_far_v": far[1], p + "_near_u": near[0],
                  p + "_rw_u": u[R_WR][0], p + "_rw_v": u[R_WR][1], p + "_lw_u": u[L_WR][0], p + "_lw_v": u[L_WR][1],
                  p + "_re_u": u[R_EL][0], p + "_le_u": u[L_EL][0], p + "_nose_u": u[NOSE][0],
                  p + "_sh_du": u[R_SH][0] - u[L_SH][0], p + "_hip_du": u[R_HIP][0] - u[L_HIP][0]})
        hiw, _ = _pick(x[R_WR], x[L_WR], lambda q: q[1])
        f.update({p + "_rw_x": x[R_WR][0], p + "_rw_y": x[R_WR][1], p + "_rw_z": x[R_WR][2],
                  p + "_lw_x": x[L_WR][0], p + "_lw_y": x[L_WR][1], p + "_lw_z": x[L_WR][2],
                  p + "_hiw_x": hiw[0], p + "_hiw_z": hiw[2]})
        shv, hpv = x[R_SH] - x[L_SH], x[R_HIP] - x[L_HIP]
        f[p + "_sh_yaw"], f[p + "_hip_yaw"] = np.arctan2(shv[2], shv[0]), np.arctan2(hpv[2], hpv[0])
        for name, axis, mid in (("sh", shv, (x[R_SH] + x[L_SH]) / 2), ("hipl", hpv, np.zeros(3))):
            flat = axis * np.array([1.0, 0.0, 1.0])
            n = np.linalg.norm(flat)
            f[p + f"_rw_along_{name}"] = float(np.dot(x[R_WR] - mid, flat / n)) if n > 1e-6 else np.nan
    for name, lo_s, hi_s in (("pre", -0.5, 0.0), ("post", 0.0, 0.4)):
        m = (t >= tc + lo_s) & (t <= tc + hi_s)
        both = np.concatenate([U[m][:, R_WR], U[m][:, L_WR]])
        if len(both) and np.isfinite(both[:, 1]).any():
            j = int(np.nanargmax(both[:, 1]))
            f[name + "_top_u"], f[name + "_top_v"], f[name + "_top_is_rw"] = both[j, 0], both[j, 1], float(j < m.sum())
        for nm, joint in (("rw", R_WR), ("lw", L_WR)):
            v = U[m][:, joint, 1]
            f[f"{name}_{nm}_maxv"] = np.nanmax(v) if np.isfinite(v).any() else np.nan
        hd = U[m][:, R_HIP, 0] - U[m][:, L_HIP, 0]
        f[name + "_hip_order"] = np.nanmean(np.sign(hd)) if np.isfinite(hd).any() else np.nan
    f["tracked"] = float(np.isfinite(U[:, [R_WR, L_WR, R_SH, L_SH]]).all(axis=(1, 2)).mean())
    return {k: float(v) if v is not None and np.isfinite(v) else float("nan") for k, v in f.items()}


def rule_p(f: dict[str, float]) -> float:
    """P(forehand) from the side rule; NaN when the racket wrist is lost at both times."""
    vals = [f.get(k, float("nan")) for k in RULE_KEYS]
    if not any(np.isfinite(v) for v in vals):
        return float("nan")
    score = float(np.nansum(vals))
    return float(1 / (1 + np.exp(-RULE_GAIN * score)))


def call(f: dict[str, float] | None, model: dict | None = None) -> dict:
    """{"shot", "p_forehand", "shot_from", "shot_why"} for one swing's features."""
    if f is None:
        return {"shot": "unknown", "p_forehand": None, "shot_from": "none", "shot_why": "torso not found"}
    if f.get("tracked", 0.0) < MIN_TRACKED:
        return {"shot": "unknown", "p_forehand": None, "shot_from": "none",
                "shot_why": f"arms found in {f.get('tracked', 0.0):.0%} of the swing"}
    if model is not None:
        x = np.array([[f.get(k, float("nan")) for k in model["names"]]], dtype=float)
        p, source = float(model["model"].predict_proba(x)[0, 1]), "model"
    else:
        p, source = rule_p(f), "rule"
    if not np.isfinite(p):
        return {"shot": "unknown", "p_forehand": None, "shot_from": source, "shot_why": "racket wrist lost"}
    if abs(2 * p - 1) < MIN_CONFIDENCE:
        return {"shot": "unknown", "p_forehand": p, "shot_from": source, "shot_why": f"unsure (P forehand {p:.2f})"}
    return {"shot": "forehand" if p > 0.5 else "backhand", "p_forehand": p, "shot_from": source, "shot_why": ""}


def weak_label(floor, hand: str) -> str | None:
    """Court-corner call for a player of this hand, or None (middle of the court, or no floor position).
    floor is (x from the left wall seen from behind, y from the front wall), in metres (court.py)."""
    if floor is None or hand not in ("R", "L"):
        return None
    x, y = float(floor[0]), float(floor[1])
    if FRONT_Y <= y <= DEEP_Y:
        return None
    right, left = x > COURT_W - SIDE_M, x < SIDE_M
    if not (right or left):
        return None
    return "forehand" if (right if hand == "R" else left) else "backhand"


# --- the model -------------------------------------------------------------------------------------------------


def model_path(out_dir: Path) -> Path:
    return Path(out_dir) / "stroke_model.pkl"


def load_model(path: Path) -> dict | None:
    """The classifier trained on this computer by --train, or None. Only ever a file this code wrote."""
    path = Path(path)
    if not path.is_file():
        return None
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _classifier():
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          l2_regularization=1.0, random_state=0)


def fit(rows: list[dict]) -> tuple[dict, dict]:
    """rows: {"f": features, "y": "forehand"|"backhand", "group", "kind", "w"}. Returns (model, report).
    The report is leave-one-group-out: every row is predicted by a model that never saw its group."""
    rows = [r for r in rows if r["f"] is not None and r["y"] in ("forehand", "backhand")]
    if len({r["y"] for r in rows}) < 2 or len({r["group"] for r in rows}) < 2:
        raise ValueError("need both strokes and at least two groups to train")
    names = sorted({k for r in rows for k in r["f"]})
    X = np.array([[r["f"].get(k, np.nan) for k in names] for r in rows], dtype=float)
    y = np.array([r["y"] == "forehand" for r in rows], dtype=int)
    w = np.array([r["w"] for r in rows], dtype=float)
    groups = np.array([r["group"] for r in rows])
    p = np.full(len(y), np.nan)
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        if len(np.unique(y[tr])) < 2:
            continue
        p[te] = _classifier().fit(X[tr], y[tr], sample_weight=w[tr]).predict_proba(X[te])[:, 1]
    report = {"trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "rows": len(rows),
              "by_kind": {}, "by_group": {}, "min_confidence": MIN_CONFIDENCE}
    pred = np.where(np.abs(2 * p - 1) < MIN_CONFIDENCE, -1, (p > 0.5).astype(int))
    rule = np.array([rule_p(r["f"]) for r in rows])
    rule_pred = np.where(np.isfinite(rule), (rule > 0.5).astype(int), -1)

    def score(mask) -> dict:
        n = int(mask.sum())
        called = mask & (pred >= 0)
        out = {"n": n, "called": int(called.sum()),
               "agree_when_called": float((pred[called] == y[called]).mean()) if called.any() else None,
               "agree_all": float(((p[mask] > 0.5).astype(int) == y[mask]).mean()) if n else None,
               "rule_agree": float((rule_pred[mask] == y[mask]).mean()) if n else None}
        for cls, val in (("forehand", 1), ("backhand", 0)):
            c = called & (y == val)
            out[f"{cls}_right"] = float((pred[c] == val).mean()) if c.any() else None
            out[f"{cls}_called"] = int(c.sum())
            out[f"{cls}_caught"] = float((pred[c] == val).sum() / (mask & (y == val)).sum()) if (mask & (y == val)).any() else None
            out[f"{cls}_n"] = int((mask & (y == val)).sum())
        return out

    kinds = np.array([r["kind"] for r in rows])
    for k in np.unique(kinds):
        report["by_kind"][str(k)] = score((kinds == k) & np.isfinite(p))
    for g in np.unique(groups):
        report["by_group"][str(g)] = dict(score((groups == g) & np.isfinite(p)), kind=str(kinds[groups == g][0]))
    model = {"model": _classifier().fit(X, y, sample_weight=w), "names": names, "report": report}
    return model, report


def report_md(report: dict) -> str:
    pct = lambda v: "n/a" if v is None else f"{v:.0%}"   # noqa: E731
    out = ["# Stroke classifier: forehand or backhand", "",
           f"Trained {report['trained_at']} on {report['rows']} swings. Every number is leave-one-out: each match "
           "and each of your own sources is predicted by a model that never saw it. Court-corner calls are themselves "
           "a guess (a deep corner beside a side wall), so agreement with them understates and overstates in places; "
           "your labels from the label page are the real test.", "",
           f"A call needs P(forehand) of at least {(1 + MIN_CONFIDENCE) / 2:.0%} either way; the rest is unknown "
           "and stays out of the template.", "",
           "The last column is the side rule alone (the fallback without a model), on every swing, with no \"unknown\".", "",
           "| source | swings | called | agree when called | forehands right when called (of all) | backhands right when called (of all) | side rule alone |",
           "|---|---|---|---|---|---|---|"]
    for name, s in list(report["by_kind"].items()) + list(report["by_group"].items()):
        cls = {c: f"{pct(s[c + '_right'])} of {s.get(c + '_called', '?')} ({pct(s.get(c + '_caught'))} of {s[c + '_n']})"
               for c in ("forehand", "backhand")}
        out.append(f"| {name} | {s['n']} | {s['called']} | {pct(s['agree_when_called'])} | {cls['forehand']} | "
                   f"{cls['backhand']} | {pct(s['rule_agree'])} |")
    return "\n".join(out) + "\n"


# --- training rows ---------------------------------------------------------------------------------------------


def _key(clip: str, slot, t_clip: float) -> str:
    return f"{clip}|{'' if slot is None else int(slot)}|{float(t_clip):.2f}"


def swing_key(clip: str, swing: dict) -> str:
    """A swing's name that survives reruns (ids change when swings are found again): clip, player slot, contact time."""
    return _key(clip, swing.get("slot"), swing["t_clip"])


def label_for(index: dict, clip: str, swing: dict, tol: float = MATCH_S) -> dict | None:
    """Your label for this swing: same clip and slot, nearest contact within tol (ids and keys can move by a frame
    when swings are found again)."""
    cands = index.get((clip, swing.get("slot")), [])
    if not cands:
        return None
    best = min(cands, key=lambda r: abs(float(r["t_clip"]) - float(swing["t_clip"])))
    return best if abs(float(best["t_clip"]) - float(swing["t_clip"])) <= tol else None


def hand_known(swing: dict) -> bool:
    """The hitter's racket hand is known: set in clips.json, voted clearly, or read from the shirt colour."""
    return (swing.get("hand") in ("R", "L") and swing.get("hand_from") != "unknown"
            and not any("racket hand unclear" in r for r in swing.get("reasons") or []))


def pro_rows(summaries: list[dict], raw_dir: Path, page_labels: dict[str, dict] | None = None) -> list[dict]:
    """Court-corner calls and label-page labels on pro swings, with features from the saved pose. Swings whose
    hitter's hand is not known are left out: their features and corner calls would be read for the wrong hand."""
    from proshape.skeleton import load_raw

    index: dict = {}
    for r in (page_labels or {}).values():
        if "clip" in r and "t_clip" in r:
            index.setdefault((r["clip"], r.get("slot")), []).append(r)
    by_clip: dict[str, list[dict]] = {}
    for s in summaries:
        for w in s.get("swings", []):
            lab = label_for(index, s["clip"], w)
            corner = weak_label(w.get("floor"), w.get("hand"))
            if (lab or corner) and hand_known(w):
                by_clip.setdefault(s["clip"], []).append(dict(w, _label=lab, _corner=corner, _view=s.get("view") or "behind"))
    rows = []
    for clip, swings in by_clip.items():
        path = Path(raw_dir) / f"{clip}.npz"
        if not path.exists():
            continue
        raw = load_raw(path)
        two = np.asarray(raw["world"]).ndim == 4
        for w in swings:
            slot = w.get("slot")
            img = raw["img"][:, slot] if two else raw["img"]
            world = raw["world"][:, slot] if two else raw["world"]
            vis = raw["vis"][:, slot] if two else raw["vis"]
            view = "front" if w["_view"] == "front" else "behind"
            f = features(img, world, np.asarray(raw["t"]) / float(w.get("slowdown") or 1.0), int(w["peak_frame"]),
                         w["hand"], view, vis)
            if w["_label"]:
                rows.append({"f": f, "y": w["_label"]["stroke"], "group": clip, "kind": "label page",
                             "w": WEIGHTS["label page"]})
            elif w["_corner"]:
                rows.append({"f": f, "y": w["_corner"], "group": clip, "kind": "court corner",
                             "w": WEIGHTS["court corner"] * (1.0 if w.get("ok") else 0.5)})
    return rows


def own_rows(sources_path: Path) -> list[dict]:
    """Your own labelled swings. sources_path is a JSON list of
    {"name", "pose": npz path, "time": "t" or "t_play", "slowdown", "view": "behind"|"front", "hand",
     "swings": [{"t": playback seconds of contact, "stroke": "forehand"|"backhand"}]}."""
    path = Path(sources_path)
    if not path.is_file():
        return []
    rows = []
    for src in json.loads(path.read_text()):
        pose = Path(src["pose"]).expanduser()
        if not pose.is_file():
            continue
        with np.load(pose, allow_pickle=False) as z:
            t_play = np.asarray(z[src.get("time", "t")], dtype=float)
            img, world = np.asarray(z["img"], float), np.asarray(z["world"], float)
            vis = np.asarray(z["vis"], float) if "vis" in z else None
        t_real = t_play / float(src.get("slowdown", 1.0))
        racket = R_WR if src.get("hand", "R") == "R" else L_WR
        for s in src["swings"]:
            i = int(np.clip(np.searchsorted(t_play, float(s["t"])), 0, len(t_play) - 1))
            if abs(t_play[i] - float(s["t"])) > 0.25:
                continue
            i = _speed_peak(t_real, img, i, racket)
            rows.append({"f": features(img, world, t_real, i, src.get("hand", "R"), src.get("view", "behind"), vis),
                         "y": s["stroke"], "group": f"own: {src['name']}", "kind": "own", "w": WEIGHTS["own"]})
    return rows


def _speed_peak(t_real: np.ndarray, img: np.ndarray, i: int, joint: int, win_s: float = 0.08) -> int:
    """The racket wrist's image-speed peak within win_s real seconds of frame i (the given contacts are close)."""
    a = max(1, int(np.searchsorted(t_real, t_real[i] - win_s)))
    b = int(np.searchsorted(t_real, t_real[i] + win_s, side="right"))
    sp = np.linalg.norm(np.diff(img[a - 1:b, joint, :2], axis=0), axis=1)
    return a + int(np.nanargmax(sp)) if np.isfinite(sp).any() else i


def cap_own(rows: list[dict], share: float = OWN_SHARE) -> list[dict]:
    """Scale your own swings so they weigh at most `share` of the pro swings in total."""
    pro = sum(r["w"] for r in rows if r["kind"] != "own")
    own = sum(r["w"] for r in rows if r["kind"] == "own")
    if own > 0 and pro > 0 and own > share * pro:
        k = share * pro / own
        rows = [dict(r, w=r["w"] * k) if r["kind"] == "own" else r for r in rows]
    return rows


def main() -> None:
    from proshape.extract import OUT_DIR, RAW_DIR
    from proshape.labelpage import labels_path, read_labels

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--own", default=str(OUT_DIR / "own_sources.json"), help="your own labelled swings (JSON)")
    a = ap.parse_args()
    report_path = OUT_DIR / "stroke_report.md"
    if a.train:
        summaries = json.loads((OUT_DIR / "swings.json").read_text())
        rows = cap_own(pro_rows(summaries, RAW_DIR, read_labels(labels_path(OUT_DIR))) + own_rows(Path(a.own)))
        model, report = fit(rows)
        with open(model_path(OUT_DIR), "wb") as fh:
            pickle.dump(model, fh)
        (OUT_DIR / "stroke_report.json").write_text(json.dumps(report, indent=1))
        report_path.write_text(report_md(report))
        print(report_md(report))
        print(f"Model: {model_path(OUT_DIR)} (this computer only). Run python -m proshape.run --skip-fetch to use it.")
    elif a.report:
        print(report_path.read_text() if report_path.exists() else "No report yet: python -m proshape.strokes --train")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
