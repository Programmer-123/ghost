"""Is a pro swing a real shot? Pose evidence, a small model trained on match footage, and a flag with a reason.

    python -m proshape.hits --train     # learn from the match footage in swings.json (never from your labels)
    python -m proshape.hits --report    # print the last training report again

Why. Swing candidates come from the player pipeline's own finder (pipeline.segment.find_swings, unchanged here): any
fast racket-hand movement counts. On aryan's labels (3 Dec 2026) a third of the swings that passed every quality
check were not shots (a coach gesturing, a slow replay, the player waiting, a tracking glitch), and in a sixth the
label page showed the contact far from where it was. The racket hand's peak speed alone does not separate them.

The evidence, read from the pose around each candidate (features):
- the shape of the racket hand's speed curve, 0.6 s before to 0.5 s after the peak, as a share of the peak: a stroke
  builds up speed over a tenth of a second or more and slows after contact, a tracking glitch is a lone spike;
- the free hand's speed against the racket hand's, how far the racket hand travels, whether the finder saw a
  backswing and follow-through, how much the hips move (the step) and the shoulders turn;
- the whole-body pose window the stroke classifier reads (strokes.features);
- the phase marks and tracking quality the swing already has.

The model (gradient boosting, like the stroke classifier) is trained on this computer from match footage only,
with labels the code makes itself (pseudo_labels): a swing that rally.mark_hits keeps, whose neighbours in the rally
are the opponent's swings 0.35 to 3 s either side, counts as a shot; a swing mark_hits drops because the player
stands near the middle line (waiting at the T) counts as no shot. Your label-page labels are never used, so they stay
a fair test. The threshold keeps KEEP_PSEUDO_SHOTS of those pseudo-shots, each predicted by a model that never saw
its match.

The flag (mark): when P(shot) is below the threshold, real_shot False with not_real_why. Nothing is deleted. The
template (match.wanted) and the label page (labelpage.candidates) leave flagged swings out. Without a trained model
every swing keeps real_shot True and p_hit None, as before.

Measured on aryan's 150 labels (3 Dec 2026, on top of mark_hits; match swings judged by a model trained without
their match, solo clips never in training): every clean swing kept (37 of 37 random picks, 42 of 42 overall),
not-a-shot swings kept 36 -> 22, wrong player 12 -> 6, contact far from the mark 10 -> 8 (PROSHAPE.md).

Not done here: when the label page showed the contact "way earlier" than marked, the stroke had usually been found
twice (its follow-through became a second candidate 0.5 to 0.9 s after the first). Keeping only the likelier of a
player's two swings that close fixed 2 of those but dropped 3 clean swings, so that rule is not in.
"""

from __future__ import annotations

import argparse
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pipeline.segment import _swing_pattern, _wrist_track, wrist_speed
from proshape.court import MID_X
from proshape.joints import L_HIP, L_SH, L_WR, R_HIP, R_SH, R_WR
from proshape.rally import MAX_GAP_S, MIN_GAP_S, NEAR_MID_M, mark_hits

CURVE_S = (-0.80, 0.60)                    # speed curve read around the peak, real seconds
STEP_S = 0.04
MODEL_S = (-0.60, 0.48)                    # the part of the curve the model sees
RATIOS = (-0.40, -0.30, -0.20, -0.12, -0.08, 0.08, 0.12, 0.20, 0.30, 0.40)
PATH_S = (-0.50, 0.35)                     # window for hand travel, hip move and shoulder turn
MAX_GAP_CURVE_S = 0.15                     # no curve value across a tracking gap longer than this
KEEP_PSEUDO_SHOTS = 0.9                    # the threshold keeps this share of pseudo-shots (leave-one-match-out)


def _grid() -> np.ndarray:
    return np.round(np.arange(CURVE_S[0], CURVE_S[1] + 1e-9, STEP_S), 3)


def signals(raw: dict, hand: str, slowdown: float = 1.0) -> dict:
    """Per-frame signals of one player for the whole clip (computed once, read by every swing)."""
    rw, fw = (R_WR, L_WR) if hand == "R" else (L_WR, R_WR)
    img = np.asarray(raw["img"], dtype=float)
    world = np.asarray(raw["world"], dtype=float)
    vis = np.asarray(raw["vis"], dtype=float) if raw.get("vis") is not None else None
    r = {"fps": float(raw["fps"]), "t": np.asarray(raw["t"], dtype=float), "img": img, "world": world}
    if vis is not None:
        r["vis"] = vis
    m, W = img.copy(), world.copy()
    if vis is not None:
        m[~(vis > 0.1)] = np.nan
        W[~(vis > 0.1)] = np.nan
    hip = (m[:, L_HIP, :2] + m[:, R_HIP, :2]) / 2
    sh = (m[:, L_SH, :2] + m[:, R_SH, :2]) / 2
    with np.errstate(invalid="ignore"):
        lengths = np.linalg.norm(sh - hip, axis=1)
    torso = float(np.nanmedian(lengths)) if np.isfinite(lengths).any() else float("nan")
    wsh = W[:, R_SH] - W[:, L_SH]
    yaw = np.unwrap(np.nan_to_num(np.arctan2(wsh[:, 2], wsh[:, 0]), nan=0.0))
    yaw[~np.isfinite(wsh).all(axis=1)] = np.nan
    return {"t": r["t"] / slowdown, "fps_real": r["fps"] * slowdown, "slowdown": slowdown,
            "sp": wrist_speed(r, wrist=rw, slowdown=slowdown), "fsp": wrist_speed(r, wrist=fw, slowdown=slowdown),
            "track": _wrist_track(r, rw, slowdown), "hip": hip / torso, "yaw": yaw,
            "shw": np.linalg.norm(m[:, R_SH, :2] - m[:, L_SH, :2], axis=1) / torso,
            "whigh": (sh[:, 1] - m[:, rw, 1]) / torso}


def _interp(t: np.ndarray, y: np.ndarray, at: np.ndarray) -> np.ndarray:
    ok = np.isfinite(y)
    if ok.sum() < 2:
        return np.full(len(at), np.nan)
    ts = t[ok]
    out = np.interp(at, ts, y[ok], left=np.nan, right=np.nan)
    j = np.searchsorted(ts, at)
    inside = (j > 0) & (j < len(ts))
    gap = np.zeros(len(at), bool)
    gap[inside] = ts[j[inside]] - ts[j[inside] - 1] > MAX_GAP_CURVE_S
    out[gap] = np.nan
    return out


def _nanmax(x: np.ndarray) -> float:
    return float(np.nanmax(x)) if np.isfinite(x).any() else float("nan")


def features(sig: dict, swing: dict, stroke_f: dict | None = None) -> dict[str, float]:
    """Evidence that one candidate is a shot: scalars, the speed curves (as a share of the peak) and, when given, the
    stroke classifier's pose window (prefixed pose:). Every value is a float, NaN when not measurable."""
    t, p = sig["t"], int(swing["peak_frame"])
    tp = float(t[p])
    grid = _grid()
    curve = _interp(t, sig["sp"], tp + grid)
    free = _interp(t, sig["fsp"], tp + grid)
    pk = float(sig["sp"][p]) if np.isfinite(sig["sp"][p]) and sig["sp"][p] > 0 else float("nan")

    def band(c, lo, hi):
        return _nanmax(c[(grid >= lo - 1e-9) & (grid <= hi + 1e-9)])

    f = {"peak": pk}
    exact = _interp(t, sig["sp"], tp + np.array(RATIOS))
    for o, v in zip(RATIOS, exact):
        f[f"r{o:+.2f}"] = v / pk
    f["prior_max"] = band(curve, -0.80, -0.16) / pk
    f["prior_max_near"] = band(curve, -0.50, -0.16) / pk
    f["after_max"] = band(curve, 0.16, 0.60) / pk
    f["free_ratio"] = band(free, -0.12, 0.12) / pk
    f["free_ratio_wide"] = band(free, -0.40, 0.40) / band(curve, -0.40, 0.40)
    f["tracked"] = float(np.isfinite(curve).mean())
    f["pattern"] = float(_swing_pattern(sig["track"], p, sig["fps_real"]))
    a, b = int(np.searchsorted(t, tp + PATH_S[0])), int(np.searchsorted(t, tp + PATH_S[1]))
    seg = sig["track"][a:b + 1]
    seg = seg[np.isfinite(seg).all(axis=1)]
    f["wrist_extent"] = float(np.ptp(seg, axis=0).max()) if len(seg) > 2 else float("nan")
    f["wrist_path"] = float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()) if len(seg) > 2 else float("nan")
    hs = sig["hip"][a:b + 1]
    hs = hs[np.isfinite(hs).all(axis=1)]
    f["hip_move"] = float(np.linalg.norm(hs[-1] - hs[0])) if len(hs) > 2 else float("nan")
    f["hip_extent"] = float(np.ptp(hs, axis=0).max()) if len(hs) > 2 else float("nan")
    for name, x in (("yaw_range", sig["yaw"]), ("shw_range", sig["shw"])):
        seg1 = x[a:b + 1]
        f[name] = float(np.nanmax(seg1) - np.nanmin(seg1)) if np.isfinite(seg1).sum() > 2 else float("nan")
    f["shw_at"] = float(sig["shw"][p])
    f["wrist_high_at"] = float(sig["whigh"][p])
    f["wrist_high_max"] = _nanmax(sig["whigh"][a:b + 1])
    marks, q = swing.get("marks") or {}, swing.get("quality") or {}
    for k in ("top_to_contact_s", "swing_s", "forward_s"):
        f[k] = marks.get(k)
    for k in ("arm_visibility", "max_jump_torso", "facing"):
        f["q_" + k] = q.get(k)
    sel = (grid >= MODEL_S[0] - 1e-9) & (grid <= MODEL_S[1] + 1e-9)
    for o, v, w in zip(grid[sel], curve[sel], free[sel]):
        f[f"c{o:+.2f}"] = v / pk
        f[f"f{o:+.2f}"] = w / pk
    for k, v in (stroke_f or {}).items():
        f["pose:" + k] = v
    return {k: float(v) if v is not None and np.isfinite(v) else float("nan") for k, v in f.items()}


# --- pseudo-labels from match footage --------------------------------------------------------------------------


def pseudo_labels(swings: list[dict]) -> dict[str, int]:
    """Swing id -> 1 (a shot) or 0 (no shot) for one match clip's swings, from the rally alone (module notes).
    mark_hits runs on copies, so the swings are not changed."""
    sw = [{k: s.get(k) for k in ("id", "slot", "t_clip", "floor")} for s in swings if s.get("slot") is not None]
    mark_hits(sw)
    sw.sort(key=lambda s: s["t_clip"])
    hits = [s for s in sw if s["hit"]]

    def alternate(a, b):
        return (a is not None and b is not None and a["slot"] != b["slot"]
                and MIN_GAP_S <= abs(b["t_clip"] - a["t_clip"]) <= MAX_GAP_S)

    out = {}
    for i, s in enumerate(hits):
        prv = hits[i - 1] if i else None
        nxt = hits[i + 1] if i + 1 < len(hits) else None
        if alternate(prv, s) and alternate(s, nxt):
            out[s["id"]] = 1
    for s in sw:  # dropped, and standing near the middle line: the player waiting at the T
        if not s["hit"] and s.get("floor") is not None and abs(float(s["floor"][0]) - MID_X) < NEAR_MID_M:
            out[s["id"]] = 0
    return out


# --- the model ---------------------------------------------------------------------------------------------------


def model_path(out_dir: Path) -> Path:
    return Path(out_dir) / "hit_model.pkl"


def load_model(path: Path) -> dict | None:
    """The model trained on this computer by --train, or None. Only ever a file this code wrote."""
    path = Path(path)
    if not path.is_file():
        return None
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _classifier():
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                                          l2_regularization=1.0, random_state=0)


def _auc(y: np.ndarray, p: np.ndarray) -> float | None:
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return None
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def fit(rows: list[dict]) -> tuple[dict, dict]:
    """rows: {"f": features, "y": 1|0, "group": match}. Returns (model, report). The report and the threshold are
    leave-one-match-out: each match's pseudo-labels are predicted by a model trained without it."""
    rows = [r for r in rows if r["f"] is not None and r["y"] in (0, 1)]
    groups = np.array([r["group"] for r in rows])
    y = np.array([r["y"] for r in rows], dtype=int)
    if len(np.unique(y)) < 2 or len(np.unique(groups)) < 2:
        raise ValueError("need shots and no-shots from at least two matches to train")
    names = sorted({k for r in rows for k in r["f"]})
    X = np.array([[r["f"].get(k, np.nan) for k in names] for r in rows], dtype=float)
    p = np.full(len(y), np.nan)
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        if len(np.unique(y[tr])) == 2:
            p[te] = _classifier().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    done = np.isfinite(p)
    threshold = float(np.quantile(p[done & (y == 1)], 1 - KEEP_PSEUDO_SHOTS))
    report = {"trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "shots": int((y == 1).sum()), "no_shots": int((y == 0).sum()), "threshold": threshold,
              "keep_pseudo_shots": KEEP_PSEUDO_SHOTS, "auc": _auc(y[done], p[done]),
              "no_shots_below": float((p[done & (y == 0)] < threshold).mean()), "by_match": {}}
    def share(sel: np.ndarray, above: bool) -> float | None:
        return float(((p[sel] >= threshold) == above).mean()) if sel.any() else None

    for g in np.unique(groups):
        m = (groups == g) & done
        report["by_match"][str(g)] = {"shots": int((y[m] == 1).sum()), "no_shots": int((y[m] == 0).sum()),
                                      "auc": _auc(y[m], p[m]), "shots_kept": share(m & (y == 1), True),
                                      "no_shots_flagged": share(m & (y == 0), False)}
    model = {"model": _classifier().fit(X, y), "names": names, "threshold": threshold, "report": report}
    return model, report


def predict(model: dict, feats: list[dict[str, float]]) -> np.ndarray:
    """P(shot) for each feature dict."""
    X = np.array([[f.get(k, np.nan) for k in model["names"]] for f in feats], dtype=float)
    return model["model"].predict_proba(X)[:, 1] if len(X) else np.zeros(0)


def mark(swings: list[dict], model: dict | None) -> None:
    """Set p_hit, real_shot and (when False) not_real_why on every swing in place. Only swings with features
    ("_hit_f", set by swings.analyse) are judged; the rest keep real_shot True. Without a model nothing is flagged."""
    for s in swings:
        s["real_shot"], s["p_hit"] = True, None
        s.pop("not_real_why", None)
    judged = [s for s in swings if s.get("_hit_f") is not None]
    if model is None or not judged:
        return
    thr = float(model["threshold"])
    for s, p in zip(judged, predict(model, [s["_hit_f"] for s in judged])):
        s["p_hit"] = float(p)
        if p < thr:
            s["real_shot"] = False
            s["not_real_why"] = f"the pose does not look like a shot (P shot {p:.2f}, below {thr:.2f})"


# --- training rows ---------------------------------------------------------------------------------------------


def clip_features(raw: dict, swings: list[dict], view: str = "behind") -> dict[str, dict[str, float]]:
    """Swing id -> features for the given swings of one clip, from its saved pose (single or two players)."""
    from proshape import strokes
    from proshape.pose2 import is_two, slot_raw

    out, cache = {}, {}
    two = is_two(raw)
    for s in swings:
        if not s.get("marks"):
            continue
        slot = s.get("slot")
        r = slot_raw(raw, int(slot)) if two else raw
        hand, sd = s.get("hand") or "R", float(s.get("slowdown") or 1.0)
        key = (slot, hand, sd)
        if key not in cache:
            cache[key] = signals(r, hand, sd)
        sf = strokes.features(r["img"], r["world"], np.asarray(r["t"]) / sd, int(s["peak_frame"]), hand,
                              "front" if view == "front" else "behind", r.get("vis"))
        out[s["id"]] = features(cache[key], s, sf)
    return out


def training_rows(summaries: list[dict], raw_dir: Path) -> list[dict]:
    """Pseudo-labelled swings of every match clip in swings.json, with features from the saved pose."""
    from proshape.skeleton import load_raw

    rows = []
    for c in summaries:
        if c.get("shots") != "mixed":
            continue
        labels = pseudo_labels(c.get("swings", []))
        path = Path(raw_dir) / f"{c['clip']}.npz"
        if not labels or not path.exists():
            continue
        feats = clip_features(load_raw(path), [s for s in c["swings"] if s["id"] in labels], c.get("view") or "behind")
        rows += [{"f": f, "y": labels[i], "group": c["clip"]} for i, f in feats.items()]
    return rows


def report_md(report: dict) -> str:
    pct = lambda v: "n/a" if v is None else f"{v:.0%}"   # noqa: E731
    num = lambda v: "n/a" if v is None else f"{v:.2f}"   # noqa: E731
    out = ["# Hit check: is a pro swing a real shot?", "",
           f"Trained {report['trained_at']} on match footage only: {report['shots']} swings the rally says were shots "
           f"and {report['no_shots']} swings by the player waiting at the T (pseudo-labels, never your labels). Every "
           "number is leave-one-match-out.", "",
           f"Threshold P(shot) {report['threshold']:.2f}: it keeps {pct(report['keep_pseudo_shots'])} of the "
           f"pseudo-shots and flags {pct(report['no_shots_below'])} of the waiting player's swings. AUC "
           f"{num(report['auc'])}.", "",
           "| match | shots | no shots | AUC | shots kept | no shots flagged |", "|---|---|---|---|---|---|"]
    for g, s in report["by_match"].items():
        out.append(f"| {g} | {s['shots']} | {s['no_shots']} | {num(s['auc'])} | {pct(s['shots_kept'])} | "
                   f"{pct(s['no_shots_flagged'])} |")
    return "\n".join(out) + "\n"


def main() -> None:
    from proshape.extract import OUT_DIR, RAW_DIR

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    report_path = OUT_DIR / "hit_report.md"
    if a.train:
        summaries = json.loads((OUT_DIR / "swings.json").read_text())
        model, report = fit(training_rows(summaries, RAW_DIR))
        with open(model_path(OUT_DIR), "wb") as fh:
            pickle.dump(model, fh)
        (OUT_DIR / "hit_report.json").write_text(json.dumps(report, indent=1))
        report_path.write_text(report_md(report))
        print(report_md(report))
        print(f"Model: {model_path(OUT_DIR)} (this computer only). Run python -m proshape.run --skip-fetch to use it.")
    elif a.report:
        print(report_path.read_text() if report_path.exists() else "No report yet: python -m proshape.hits --train")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
