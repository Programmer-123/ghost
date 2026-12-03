"""Which shot did a pro play when the next ball cannot say? P(straight drive) for a forehand, inert until trained.

    python -m proshape.shots --train      # learn from your label-page shot types, check them, write the report
    python -m proshape.shots --report     # print the last training report again
    python -m proshape.shots --comments   # how each label-page comment is read (not a shot, wrong player, ...)

Why. The template wants straight forehand drives only. In match play the shot comes from the next ball
(rally.label_rally). After the who-hit rule it names about a third of the shot types aryan gave on the label page,
nearly all right; the rest stay unknown and out of the template. A first try on aryan's Mac (3 Dec 2026, 37 match
shot types) showed the danger: the rule plus a model named 21 shots (15 right) against the rule's 13 (12 right), but
the model's own 8 calls were only 3 right, and 18 of the 29 shots the rule leaves unknown were not a shot or the
wrong player. So this model is built to abstain:
- only a real hit by the right player reaches it: a forehand that passes every check (ok, hand known), that
  rally.mark_hits kept as a hit, that the hit check (hits.py) did not flag, and, in match play, hit from behind the
  short line (match.wanted asks the same of the next ball's straight drives);
- it only ever says "straight drive" (P at or above a high-precision threshold) or nothing; it never names another
  shot and never makes a swing less wanted;
- its own calls, where the rule says unknown, are scored on your labels, each match predicted by a model that never
  saw it, and it fills intents only when that precision passes a gate (MIN_FILL_PRECISION on at least
  MIN_FILL_CALLS calls; the training report decides, per kind of footage). With the gate closed it writes P to
  swings.json and changes nothing.
One class (straight drive or not), no coarser classes: 37 match shot types cannot support more.

Evidence per swing (features):
- the stroke classifier's pose window (strokes.features, unchanged), prefixed pose:;
- the racket hand's direction at and just after contact, from that window (it is already in the racket-side frame);
- the swing's phase marks, P(forehand) and the who-hit score;
- match play only: where the hitter stands and on which side (racket side positive), the opponent's next hit (side
  relative to the hitter, depth, how long after) when there is one, and where both players stand at contact and
  0.4, 0.8 and 1.2 s later (the opponent moves towards the ball even when their next swing was not found), with the
  share of main-camera frames in that time.

Training labels (match footage only; solo clips are never in training, so they are a separate test):
- your label-page shot types, weight LABEL_W: "straight drive" is 1, any other shot type is 0, and a label whose
  comment says no shot or wrong player is 0 too (a call there would put a non-shot in the template). A forehand or
  backhand with no shot type has no shot label: it is predicted and counted, not trained on.
- optionally (--no-weak to leave out) the next-ball rule's own calls on real hits, weight WEAK_W. The rule names
  12 of 13 right on your labels, so its calls are good but not certain, and there are far more of them than labels;
  WEAK_W = 0.5 against LABEL_W = 3.0 keeps your labels in charge where they disagree. The rule's own inputs (the
  next hit's place and timing) are hidden in these rows: the model is only ever used where the rule is silent, so
  it must learn the other cues (pose, the opponent's movement), not copy the rule.
The threshold is the lowest of 0.50, 0.55, ... 0.90 at which the rule's calls, each match predicted without it, are
WEAK_PRECISION straight drives when called (at least MIN_WEAK_CALLS calls); without weak labels it is
DEFAULT_THRESHOLD. Your labels are never used to pick it, so they stay a fair test of it.

Where it is used. run.process calls mark() after the hit check: P(straight drive) as p_drive and drive_call on every
eligible swing. match.set_intent then calls use_call(): where the clip list and the next ball say unknown and the
gate for that kind of footage is open, the intent becomes a straight drive with intent_from "shot model". The
environment switch PROSHAPE_SHOT_MODEL decides how far it goes:
  fill      (default) only where the shot is unknown;
  override  also where the next ball names another shot (the old call is kept as rule_intent). Not the default: the
            rule is right 12 times in 13 on your labels and the model has not been shown to beat it;
  off       the model is ignored.
Your own labels (label.py) still beat both. Without shot_model.pkl nothing changes. report.md says which way the
shot played was decided and how many intents came from the model; shot_report.md has the measurements.

Labels are matched to swings by clip, player slot and contact time within strokes.MATCH_S, as everywhere else. After
a pose rerun some labels match no swing: they are counted and printed, never dropped silently.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from proshape.court import COURT_W, MID_X, SHORT_Y
from proshape.label import TRUST_MIN
from proshape.rally import DRIVE, MAX_GAP_S, MIN_GAP_S, _nearest_floor, player_floors
from proshape.strokes import MATCH_S, hand_known

SHOT_DRIVE = "straight drive"          # the label page's name for it (labelpage.SHOT_TYPES)
LABEL_W = 3.0                          # a label-page shot type
WEAK_W = 0.5                           # a next-ball rule call (module notes)
WEAK_PRECISION = 0.95                  # the threshold makes the rule's calls this precise, leave-one-match-out
MIN_WEAK_CALLS = 20
THRESHOLDS = tuple(np.round(np.arange(0.50, 0.901, 0.05), 2))
DEFAULT_THRESHOLD = 0.8                # GUESS: used only when there are no weak labels
MIN_FILL_PRECISION = TRUST_MIN         # the gate: the bar label.py sets for the rule's straight drives (80%) ...
MIN_FILL_CALLS = 10                    # ... on at least this many of the model's own calls (37 match shot types exist)
OPP_AT_S = (0.0, 0.4, 0.8, 1.2)        # both players' floor positions this long after contact
OPP_WITHIN_S = 0.2                     # a player not tracked then takes their nearest position this close in time
DIRS = (("t-6", "t+0"), ("t+0", "t+6"), ("t+0", "t+12"), ("t+0", "t+20"), ("t+6", "t+20"))   # strokes.OFFS names
ENV = "PROSHAPE_SHOT_MODEL"
MODES = ("fill", "override", "off")
CLASSES = ("not a shot", "wrong player", "timing far", "clean")
NOT_SHOT = ("no shot", "not a shot", "no swing", "not a swing", "no hit", "not a hit", "replay", "gesture", "waiting",
            "start of a swing", "glitch")
WRONG_PLAYER = ("wrong player", "other player", "opponent", "wrong person", "wrong guy", "boxed")
TIMING = ("earlier", "later", "too early", "too late", "timing", "way before", "way after")
NAN = float("nan")


class NotEnoughLabels(ValueError):
    """Too few shot types to train: no model is written."""


def _num(v) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return NAN
    return x if np.isfinite(x) else NAN


# --- which swings reach the model ---------------------------------------------------------------------------------


def eligible(s: dict, domain: str) -> bool:
    """A real hit by the right player, a forehand, usable: the only swings the model ever judges (module notes)."""
    if not s.get("ok") or s.get("shot") != "forehand" or not hand_known(s):
        return False
    if s.get("hit") is False or s.get("real_shot") is False:
        return False
    if s.get("floor") is not None:
        return float(s["floor"][1]) >= SHORT_Y
    return domain == "solo"


def domain_of(shots: str | None) -> str:
    return "match" if shots == "mixed" else "solo"


# --- features -----------------------------------------------------------------------------------------------------


def next_hit(swing: dict, swings: list[dict]) -> dict | None:
    """The first hit after this swing (MIN_GAP_S to MAX_GAP_S later, either player), skipping swings marked not a hit
    or not a real shot. None for a solo clip or when there is none."""
    if swing.get("slot") is None:
        return None
    t0 = float(swing["t_clip"])
    later = [s for s in swings if s is not swing and s.get("slot") is not None and s.get("hit", True)
             and s.get("real_shot") is not False and MIN_GAP_S <= float(s["t_clip"]) - t0 <= MAX_GAP_S]
    return min(later, key=lambda s: float(s["t_clip"])) if later else None


def features(swing: dict, swings: list[dict], stroke_f: dict | None = None, floors: np.ndarray | None = None,
             t: np.ndarray | None = None, view_ok: np.ndarray | None = None) -> dict[str, float]:
    """Evidence for one swing (module notes). swings: every swing of its clip. floors/t: rally.player_floors and the
    frame times, for match clips. Every value is a float, NaN when not measurable."""
    sf = stroke_f or {}
    f: dict = {"pose:" + k: v for k, v in sf.items()}
    for a, b in DIRS:
        d = {ax: _num(sf.get(f"{b}_rw_{ax}")) - _num(sf.get(f"{a}_rw_{ax}")) for ax in ("x", "y", "z", "u", "v")}
        name = f"dir{a[1:]}{b[1:]}"
        f.update({f"{name}_{ax}": v for ax, v in d.items()})
        f[f"{name}_ang"] = float(np.arctan2(d["x"], d["z"])) if np.isfinite([d["x"], d["z"]]).all() else NAN
    marks = swing.get("marks") or {}
    for k in ("top_to_contact_s", "swing_s", "forward_s"):
        f["m_" + k] = marks.get(k)
    f["p_forehand"], f["hit_score"] = swing.get("p_forehand"), swing.get("hit_score")
    side = NAN
    if swing.get("floor") is not None:
        x, y = float(swing["floor"][0]), float(swing["floor"][1])
        f.update(h_x=(x - MID_X) * (-1.0 if swing.get("hand") == "L" else 1.0), h_y=y, h_mid=abs(x - MID_X),
                 h_wall=min(x, COURT_W - x))
        side = float(np.sign(x - MID_X)) or NAN

    def same(px: float) -> float:            # > 0: on the hitter's side of the court
        return (float(px) - MID_X) * side

    if swing.get("slot") is not None:
        nxt = next_hit(swing, swings)
        theirs = nxt is not None and nxt.get("slot") != swing.get("slot")
        f["n_has"], f["n_self"] = float(theirs), float(nxt is not None and not theirs)
        if theirs:
            f["n_gap"] = float(nxt["t_clip"]) - float(swing["t_clip"])
            if nxt.get("floor") is not None:
                f.update(n_same=same(nxt["floor"][0]), n_y=float(nxt["floor"][1]),
                         n_mid=abs(float(nxt["floor"][0]) - MID_X))
    if floors is not None and t is not None and swing.get("slot") is not None:
        slot, t0 = int(swing["slot"]), float(swing["t_clip"])
        other = next((k for k in range(floors.shape[1]) if k != slot), None)
        for dt in OPP_AT_S:
            i = int(np.clip(np.searchsorted(t, t0 + dt), 0, len(t) - 1))
            for who, k in (("o", other), ("h", slot)):
                p = None if k is None else _nearest_floor(floors, t, i, k, OPP_WITHIN_S)
                if p is not None:
                    f[f"{who}{int(round(dt * 10))}_same"], f[f"{who}{int(round(dt * 10))}_y"] = same(p[0]), float(p[1])
        last = int(round(OPP_AT_S[-1] * 10))
        for who in ("o", "h"):
            for ax in ("same", "y"):
                f[f"{who}_move_{ax}"] = _num(f.get(f"{who}{last}_{ax}")) - _num(f.get(f"{who}0_{ax}"))
        if view_ok is not None:
            sel = (t >= t0) & (t <= t0 + OPP_AT_S[-1])
            f["view_after"] = float(np.mean(view_ok[sel])) if sel.any() else NAN
    return {k: _num(v) for k, v in f.items()}


def hide_rule_inputs(f: dict[str, float] | None) -> dict[str, float] | None:
    """A weak-label row without the next hit's place and timing (the rule's own inputs)."""
    return None if f is None else {k: (NAN if k.startswith("n_") else v) for k, v in f.items()}


def clip_features(raw: dict, todo: list[dict], swings: list[dict], view: str = "behind", court=None) -> dict:
    """Swing id -> features for the swings in todo, from the clip's saved pose (single or two players)."""
    from proshape import strokes
    from proshape.pose2 import is_two, slot_raw

    two = is_two(raw)
    t = np.asarray(raw["t"], dtype=float)
    floors = player_floors(court, raw["img"]) if two and court is not None else None
    view_ok = None
    if two and (raw.get("main") is not None or raw.get("cut") is not None):
        view_ok = np.ones(len(t), bool)
        if raw.get("main") is not None:
            view_ok &= np.asarray(raw["main"], bool)
        if raw.get("cut") is not None:
            view_ok &= ~np.asarray(raw["cut"], bool)
    out = {}
    for s in todo:
        if s.get("peak_frame") is None:
            continue
        r = slot_raw(raw, int(s["slot"])) if two and s.get("slot") is not None else raw
        hand = s.get("hand") if s.get("hand") in ("R", "L") else "R"
        sf = strokes.features(r["img"], r["world"], np.asarray(r["t"]) / float(s.get("slowdown") or 1.0),
                              int(s["peak_frame"]), hand, "front" if view == "front" else "behind", r.get("vis"))
        out[s["id"]] = features(s, swings, sf, floors, t, view_ok)
    return out


# --- the model ----------------------------------------------------------------------------------------------------


def model_path(out_dir: Path) -> Path:
    return Path(out_dir) / "shot_model.pkl"


def load_model(path: Path) -> dict | None:
    """The model trained on this computer by --train, or None. Only ever a file this code wrote."""
    path = Path(path)
    if not path.is_file():
        return None
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _classifier():
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10,
                                          l2_regularization=1.0, random_state=0)


def predict(model: dict, feats: list[dict[str, float]]) -> np.ndarray:
    """P(straight drive) for each feature dict."""
    X = np.array([[f.get(k, NAN) for k in model["names"]] for f in feats], dtype=float)
    return model["model"].predict_proba(X)[:, 1] if len(X) else np.zeros(0)


def choose_threshold(p: np.ndarray, y: np.ndarray, kind: np.ndarray) -> tuple[float, str]:
    """The lowest threshold at which the rule's calls (weak rows, leave-one-match-out) are WEAK_PRECISION straight
    drives when called. Never from your labels."""
    weak = (kind == "weak") & np.isfinite(p)
    if weak.sum() < MIN_WEAK_CALLS or not (y[weak] == 1).any():
        return DEFAULT_THRESHOLD, "no weak labels to set it: a fixed first guess"
    for thr in THRESHOLDS:
        sel = weak & (p >= thr)
        if sel.sum() >= MIN_WEAK_CALLS and y[sel].mean() >= WEAK_PRECISION:
            return float(thr), (f"the lowest at which the next-ball rule's calls, each match predicted without it, are "
                                f"{WEAK_PRECISION:.0%} straight drives when called ({int(sel.sum())} calls)")
    return float(THRESHOLDS[-1]), f"the rule's calls never reached {WEAK_PRECISION:.0%}: the strictest threshold"


def fit(rows: list[dict]) -> tuple[dict, list[dict]]:
    """rows: {"f", "y": 1|0|None, "w", "group", "kind": "label"|"weak"}. Trains on rows with y and features. Every row
    with features gets "p": from a model trained without its group when its group is in training (each match
    predicted without it), else from the final model (solo clips). Returns (model, rows)."""
    rows = [r for r in rows if r.get("f") is not None]
    train = [r for r in rows if r.get("y") in (0, 1)]
    y = np.array([r["y"] for r in train], dtype=int)
    groups = np.array([r["group"] for r in train])
    if len(np.unique(y)) < 2 or len(np.unique(groups)) < 2:
        raise NotEnoughLabels("need straight drives and other shots from at least two matches to train")
    names = sorted({k for r in train for k, v in r["f"].items() if np.isfinite(v)})   # an all-NaN column breaks

    def X(rs):                                                                          # some scikit-learn versions
        return np.array([[r["f"].get(k, NAN) for k in names] for r in rs], dtype=float)

    Xt, w = X(train), np.array([r["w"] for r in train], dtype=float)
    final = _classifier().fit(Xt, y, sample_weight=w)
    for g in np.unique(groups):
        tr = groups != g
        mine = [r for r in rows if r["group"] == g]
        cols = np.isfinite(Xt[tr]).any(axis=0)
        if len(np.unique(y[tr])) == 2:
            clf = _classifier().fit(Xt[tr][:, cols], y[tr], sample_weight=w[tr])
            p = clf.predict_proba(X(mine)[:, cols])[:, 1]
            for r, v in zip(mine, p):
                r["p"] = float(v)
    trained = set(groups.tolist())
    rest = [r for r in rows if r["group"] not in trained]
    for r, v in zip(rest, final.predict_proba(X(rest))[:, 1] if rest else []):
        r["p"] = float(v)
    p_tr = np.array([r.get("p", NAN) for r in train], dtype=float)
    threshold, how = choose_threshold(p_tr, y, np.array([r["kind"] for r in train]))
    model = {"model": final, "names": names, "threshold": threshold, "threshold_from": how,
             "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "rows": {k: int(sum(r["kind"] == k for r in train)) for k in ("label", "weak")}}
    return model, rows


# --- using it -----------------------------------------------------------------------------------------------------


def mode_from_env() -> str:
    m = os.environ.get(ENV, "").strip().lower()
    return m if m in MODES else "fill"


def mark(swings: list[dict], model: dict | None, raw: dict | None = None, clip=None, court_file=None,
         mode: str | None = None) -> dict:
    """Set p_drive and drive_call on every eligible swing of one clip, and the private _drive_use that set_intent
    reads (only when the gate for this kind of footage is open). Returns what was decided, for report.md. Without a
    model nothing is set."""
    for s in swings:
        for k in ("p_drive", "drive_call", "_drive_use"):
            s.pop(k, None)
    mode = mode or mode_from_env()
    if model is None or mode == "off":
        return {"mode": "none" if model is None else "off"}
    domain = domain_of(getattr(clip, "shots", None))
    gate = (model.get("gate") or {}).get(domain) or {}
    todo = [s for s in swings if eligible(s, domain)]
    feats: dict = {}
    if todo and raw is not None:
        from proshape import court as court_mod
        from proshape.pose2 import is_two

        court = court_mod.load(court_file) if court_file and Path(court_file).exists() and is_two(raw) else None
        feats = clip_features(raw, todo, swings, getattr(clip, "view", "behind"), court)
    p = predict(model, [feats.get(s.get("id")) or features(s, swings) for s in todo])
    thr = float(model["threshold"])
    for s, v in zip(todo, p):
        s["p_drive"], s["drive_call"] = round(float(v), 3), bool(v >= thr)
        if s["drive_call"] and gate.get("open"):
            s["_drive_use"] = mode
    return {"mode": mode, "domain": domain, "gate_open": bool(gate.get("open")), "gate": gate.get("text", "not scored"),
            "calls": int(sum(s.get("drive_call", False) for s in todo)), "judged": len(todo)}


def use_call(swing: dict) -> None:
    """Called at the end of match.set_intent: the model's straight-drive call becomes the intent where the shot is
    unknown, or with PROSHAPE_SHOT_MODEL=override also where the next ball names another shot."""
    use = swing.get("_drive_use")
    if not use or swing.get("intent") == DRIVE:
        return
    if swing.get("intent") == "unknown" or (use == "override" and swing.get("intent_from") == "next ball"):
        if swing.get("intent") != "unknown":
            swing["rule_intent"] = swing["intent"]
        swing["intent"], swing["intent_from"] = DRIVE, "shot model"


def report_lines(summaries: list[dict]) -> list[str]:
    """For report.md: which way the shot played was decided."""
    checks = [s["shot_check"] for s in summaries if s.get("shot_check")]
    if not checks:
        return []
    by: dict[str, int] = {}
    for s in summaries:
        for w in s.get("swings", []):
            if w.get("intent_from"):
                by[w["intent_from"]] = by.get(w["intent_from"], 0) + 1
    modes = {c["mode"] for c in checks}
    if modes == {"none"}:
        head = ("Shot played: the clip list and the next ball (rally.py) alone; no shot model trained "
                "(python -m proshape.shots --train).")
    elif modes == {"off"}:
        head = f"Shot played: the clip list and the next ball alone; the shot model is switched off ({ENV}=off)."
    else:
        gates = {}
        for c in checks:
            if "domain" in c:
                gates[c["domain"]] = f"{'open' if c['gate_open'] else 'closed'} ({c['gate']})"
        over = "override" in modes
        head = ("Shot played: the clip list and the next ball; where they say unknown"
                + (", or the next ball names another shot (override)," if over else "")
                + " the shot model's straight-drive calls (shots.py, shot_report.md), only where its own calls passed "
                f"the gate of {MIN_FILL_PRECISION:.0%} right on {MIN_FILL_CALLS} or more: "
                + ", ".join(f"{d} {g}" for d, g in sorted(gates.items())) + ". "
                + f"{by.get('shot model', 0)} intents came from the model.")
    return [head, "Intent decided by: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items(), key=lambda kv: -kv[1]))
            + ".", ""]


# --- your labels --------------------------------------------------------------------------------------------------


def label_class(rec: dict) -> str:
    """not a shot, wrong player, timing far or clean, read from the label and its comment (the classes PR #38
    uses, in that order). A skip with no comment is not a shot. It reads free text: check it with --comments."""
    c = str(rec.get("comment") or "").lower()
    if any(k in c for k in NOT_SHOT):
        return "not a shot"
    if any(k in c for k in WRONG_PLAYER):
        return "wrong player"
    if any(k in c for k in TIMING):
        return "timing far"
    return "clean" if rec.get("stroke") in ("forehand", "backhand") else "not a shot"


def label_truth(rec: dict, cls: str) -> int | None:
    """1 straight drive, 0 another shot or no shot by the right player, None when no shot type was given."""
    if cls in ("not a shot", "wrong player"):
        return 0
    st = rec.get("shot_type") or ""
    return None if not st else int(st == SHOT_DRIVE)


def _weak_y(s: dict) -> int | None:
    lab = (s.get("outcome") or {}).get("label", "unknown")
    if lab == "unknown" or s.get("hit") is False or s.get("real_shot") is False:
        return None
    return int(lab == DRIVE)


def rule_intent(swing: dict, shots: str) -> tuple[str, str]:
    """The shot played without the model: your label, the clip list or the next ball (match.set_intent)."""
    from proshape.match import set_intent

    if swing.get("intent_from") == "your label":
        return swing["intent"], "your label"
    probe = {k: swing[k] for k in ("outcome",) if k in swing}
    set_intent(probe, shots)
    return probe["intent"], probe["intent_from"]


def _kept(swing: dict, intent: str, intent_from: str) -> bool:
    from proshape.match import wanted

    return wanted(dict(swing, intent=intent, intent_from=intent_from))[0]


def train(summaries: list[dict], records: list[dict], raw_dir: Path, court_for, weak: bool = True) -> tuple[dict, dict]:
    """Model and report from swings.json and stroke_labels.jsonl (module notes)."""
    from proshape import court as court_mod
    from proshape.labelpage import find_swing, index_swings, latest
    from proshape.skeleton import load_raw

    kind = {c["clip"]: domain_of(c.get("shots")) for c in summaries}
    by_slot = index_swings(summaries)
    labelled, unmatched = {}, []
    for r in latest(records).values():
        if "clip" not in r or "t_clip" not in r:
            continue
        cls = label_class(r)
        w = find_swing(by_slot, r["clip"], r.get("slot"), float(r["t_clip"]))
        miss = {"clip": r["clip"], "domain": kind.get(r["clip"], "solo"), "cls": cls, "pick": r.get("pick", "random"),
                "t_clip": float(r["t_clip"]), "slot": r.get("slot")}
        if w is None or (r["clip"], w["id"]) in labelled:
            unmatched.append(dict(miss, why="no swing" if w is None else "same swing as another label"))
            continue
        labelled[(r["clip"], w["id"])] = dict(r, _cls=cls)
    rows, items, cands, before = [], [], [], 0
    for c in summaries:
        clip, dom, sw = c["clip"], kind[c["clip"]], c.get("swings", [])
        intents = {s["id"]: rule_intent(s, c.get("shots", "unknown")) for s in sw}
        before += sum(_kept(s, *intents[s["id"]]) for s in sw)
        lab = [s for s in sw if (clip, s["id"]) in labelled]
        wk = [s for s in sw if weak and dom == "match" and (clip, s["id"]) not in labelled and _weak_y(s) is not None]
        el = [s for s in sw if eligible(s, dom)]
        todo = list({s["id"]: s for s in lab + wk + el}.values())
        path = Path(raw_dir) / f"{clip}.npz"
        if not todo:
            continue
        feats = {}
        if path.exists():
            cp = Path(court_for(clip))
            court = court_mod.load(cp) if cp.exists() else None
            feats = clip_features(load_raw(path), todo, sw, c.get("view") or "behind", court)
        for s in lab:
            r = labelled[(clip, s["id"])]
            it = {"clip": clip, "domain": dom, "pick": r.get("pick", "random"), "cls": r["_cls"],
                  "y": label_truth(r, r["_cls"]), "eligible": eligible(s, dom), "rule_from": intents[s["id"]][1],
                  "rule_drive": intents[s["id"]][0] == DRIVE, "rule_known": intents[s["id"]][0] != "unknown",
                  "kept_before": _kept(s, *intents[s["id"]]), "kept_model": _kept(s, DRIVE, "shot model"),
                  "has_f": s["id"] in feats, "why_out": _why_out(s, dom)}
            items.append(it)
            rows.append({"f": feats.get(s["id"]), "y": it["y"] if dom == "match" else None, "w": LABEL_W,
                         "group": clip, "kind": "label", "item": it})
        for s in wk:
            rows.append({"f": hide_rule_inputs(feats.get(s["id"])), "y": _weak_y(s), "w": WEAK_W, "group": clip,
                         "kind": "weak"})
        for s in el:
            i, frm = intents[s["id"]]
            if s["id"] in feats and (i == "unknown" or frm == "next ball"):
                cands.append({"clip": clip, "domain": dom, "f": feats[s["id"]], "unknown": i == "unknown",
                              "rule_drive": i == DRIVE, "kept_before": _kept(s, i, frm),
                              "kept_model": _kept(s, DRIVE, "shot model")})
    model, rows = fit(rows)
    for r in rows:
        if "item" in r:
            r["item"]["p"] = r.get("p")
    p = predict(model, [c["f"] for c in cands])
    for c, v in zip(cands, p):
        c["p"] = float(v)
    report = evaluate(items, cands, model["threshold"], unmatched, template_before=before)
    report.update(trained_at=model["trained_at"], rows=model["rows"], threshold_from=model["threshold_from"],
                  weak=weak, label_w=LABEL_W, weak_w=WEAK_W, n_features=len(model["names"]))
    model["gate"], model["report"] = report["gate"], report
    return model, report


def _why_out(s: dict, dom: str) -> str:
    if s.get("hit") is False:
        return "not a hit (who hit it)"
    if s.get("real_shot") is False:
        return "flagged by the hit check"
    if not s.get("ok") or not hand_known(s):
        return "failed a quality check"
    if s.get("shot") != "forehand":
        return f"stroke called {s.get('shot')}"
    if s.get("floor") is None and dom == "match":
        return "feet not on the court map"
    if s.get("floor") is not None and float(s["floor"][1]) < SHORT_Y:
        return "in front of the short line"
    return ""


# --- the check on your labels -------------------------------------------------------------------------------------


def _pr(sub: list[dict], call) -> dict:
    known = [i for i in sub if i["y"] is not None]
    calls = [i for i in known if call(i)]
    right = sum(i["y"] == 1 for i in calls)
    drives = sum(i["y"] == 1 for i in known)
    return {"calls": len(calls), "right": int(right), "precision": right / len(calls) if calls else None,
            "recall": right / drives if drives else None,
            "calls_no_type": sum(1 for i in sub if i["y"] is None and call(i))}


def evaluate(items: list[dict], cands: list[dict], threshold: float, unmatched: list[dict] = (),
             template_before: int | None = None) -> dict:
    """items: your labelled swings with "p" (each match predicted without it, solo by the final model). cands:
    eligible swings of every clip with "p" from the final model (what the run would do). Returns the report."""
    def own_at(thr):
        return lambda i: bool(i["eligible"] and not i["rule_known"] and i.get("p") is not None and i["p"] >= thr)

    own = own_at(threshold)

    def rule(i):
        return i["rule_drive"]

    def both(i):
        return i["rule_drive"] or own(i)

    def override(i):                         # PROSHAPE_SHOT_MODEL=override: the model beats the rule's other shot
        return bool(i["eligible"] and i["rule_known"] and not i["rule_drive"] and i.get("rule_from") == "next ball"
                    and i.get("p") is not None and i["p"] >= threshold)

    match = [i for i in items if i["domain"] == "match"]
    solo = [i for i in items if i["domain"] == "solo"]
    subsets = [("match, all", match)] + [(c, [i for i in match if i["clip"] == c]) for c in
                                         sorted({i["clip"] for i in match})] + [("solo, all", solo)]
    shot_rows = [{"subset": n, "labels": len(s), "typed": sum(i["y"] is not None for i in s),
                  "drives": sum(i["y"] == 1 for i in s), "rule": _pr(s, rule), "own": _pr(s, own),
                  "both": _pr(s, both)} for n, s in subsets]
    gate = {}
    for dom, sub in (("match", match), ("solo", solo)):
        o = _pr(sub, own)
        ok = o["precision"] is not None and o["precision"] >= MIN_FILL_PRECISION and o["calls"] >= MIN_FILL_CALLS
        gate[dom] = dict(o, open=bool(ok), text=f"{o['right']} of {o['calls']} right")
    class_rows = []
    for n, sub in (("random, solo", [i for i in solo if i["pick"] == "random"]),
                   ("random, match", [i for i in match if i["pick"] == "random"]),
                   ("random, all", [i for i in items if i["pick"] == "random"]), ("all labels", items)):
        for when, keep in (("next-ball rule", lambda i: i["kept_before"]),
                           ("+ shot model", lambda i: i["kept_before"] or (own(i) and i["kept_model"]))):
            kept = [i for i in sub if keep(i)]
            cl = {k: sum(i["cls"] == k for i in kept) for k in CLASSES}
            class_rows.append({"subset": n, "when": when, "labels": len(sub), "kept": len(kept), **cl,
                               "clean_all": sum(i["cls"] == "clean" for i in sub),
                               "clean_precision": cl["clean"] / len(kept) if kept else None,
                               "clean_drive": sum(i["cls"] == "clean" and i["y"] == 1 for i in kept),
                               "clean_other_shot": sum(i["cls"] == "clean" and i["y"] == 0 for i in kept)})
    sweep = [{"threshold": float(t), **{d: _pr(s, own_at(t)) for d, s in (("match", match), ("solo", solo))}}
             for t in THRESHOLDS]
    fill = [c for c in cands if c["unknown"] and not c["kept_before"] and c["kept_model"] and c["p"] >= threshold]
    over = [c for c in cands if not c["unknown"] and not c["rule_drive"] and c["kept_model"] and c["p"] >= threshold]
    by_clip: dict[str, int] = {}
    for c in fill:
        by_clip[c["clip"]] = by_clip.get(c["clip"], 0) + 1
    um: dict[str, dict[str, int]] = {}
    for u in unmatched:
        um.setdefault(u["domain"], {}).setdefault(u["cls"], 0)
        um[u["domain"]][u["cls"]] += 1
    out_why: dict[str, int] = {}
    for i in items:
        if not i["rule_known"] and i["y"] is not None and not i["eligible"]:
            out_why[i["why_out"] or "other"] = out_why.get(i["why_out"] or "other", 0) + 1
    return {"threshold": float(threshold), "gate": gate, "override": {d: _pr(s, override) for d, s in
                                                                    (("match", match), ("solo", solo))},
            "shot_type": shot_rows, "classes": class_rows, "sweep": sweep,
            "template": {"before": template_before, "fill_added": len(fill),
                         "fill_added_by_domain": {d: sum(c["domain"] == d for c in fill) for d in ("match", "solo")},
                         "fill_added_by_clip": by_clip, "override_added": len(over)},
            "labels": {"matched": len(items), "unmatched": len(unmatched), "unmatched_by": um,
                       "unmatched_list": list(unmatched),
                       "no_features": sum(not i.get("has_f", True) for i in items),
                       "rule_unknown_not_reaching_model": out_why},
            "gate_rule": {"min_precision": MIN_FILL_PRECISION, "min_calls": MIN_FILL_CALLS}}


def report_md(rep: dict) -> str:
    pct = lambda v: "n/a" if v is None else f"{v:.0%}"   # noqa: E731

    def pr(d):
        return f"{d['right']}/{d['calls']} ({pct(d['precision'])}), recall {pct(d['recall'])}"

    g, lab, tp = rep["gate"], rep["labels"], rep["template"]
    out = ["# Shot model: was it a straight drive?", "",
           f"Trained {rep['trained_at']} on match footage: {rep['rows']['label']} of your label-page shot types "
           f"(weight {rep['label_w']:g}) and {rep['rows']['weak']} next-ball rule calls (weight {rep['weak_w']:g}, the "
           "rule's own inputs hidden)" + ("" if rep["weak"] else " (--no-weak: none)") + f"; {rep['n_features']} "
           "features. Match labels are each predicted by a model that never saw their match. Solo clips are never "
           "in training: they are the separate test.", "",
           f"Threshold P(straight drive) {rep['threshold']:.2f}: {rep['threshold_from']}.", "",
           "## How the shot played is decided", "",
           f"The clip list and the next ball first. Where they say unknown, the model's straight-drive call is used "
           f"only when its own calls (rule unknown, scored on your labels) are at least "
           f"{rep['gate_rule']['min_precision']:.0%} right on {rep['gate_rule']['min_calls']} or more. Default "
           f"{ENV}=fill (unknown only); override also replaces the rule's other shots; off ignores the model.", "",
           "| footage | model's own calls | right | precision | gate |", "|---|---|---|---|---|"]
    for d in ("match", "solo"):
        out.append(f"| {d} | {g[d]['calls']} | {g[d]['right']} | {pct(g[d]['precision'])} | "
                   f"{'open: fills unknown intents' if g[d]['open'] else 'closed: changes nothing'} |")
    ov = rep["override"]["match"]
    out += ["", f"Calls on labels without a shot type (not scored): match {g['match']['calls_no_type']}, solo "
                f"{g['solo']['calls_no_type']}. With override (not the default; same gate), the model would also turn "
                f"{ov['calls']} of the next ball's other shots on your labels into straight drives, {ov['right']} of "
                "them right.", "",
            "## Straight drive on your labels (right/called, precision, recall)", "",
            "| subset | labels | with a shot type | straight drives | next-ball rule alone | model's own calls | "
            "rule + model |", "|---|---|---|---|---|---|---|"]
    for r in rep["shot_type"]:
        out.append(f"| {r['subset']} | {r['labels']} | {r['typed']} | {r['drives']} | {pr(r['rule'])} | "
                   f"{pr(r['own'])} | {pr(r['both'])} |")
    out += ["", "A label whose comment says no shot or wrong player counts as not a straight drive.", "",
            "## Template swings among your labels (classes as in PR #38)", "",
            "\"+ shot model\" is what the template would hold if the model's calls were used, gate or not.", "",
            "| subset | intent from | labels | kept | not a shot | wrong player | timing far | clean kept | clean "
            "precision | clean, straight drive | clean, other shot |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["classes"]:
        out.append(f"| {r['subset']} | {r['when']} | {r['labels']} | {r['kept']} | {r['not a shot']} | "
                   f"{r['wrong player']} | {r['timing far']} | {r['clean']}/{r['clean_all']} | "
                   f"{pct(r['clean_precision'])} | {r['clean_drive']} | {r['clean_other_shot']} |")
    added, by_dom = tp["fill_added_by_clip"], tp["fill_added_by_domain"]
    out += ["", "## Template change (every swing in swings.json, the model trained on every match)", "",
            f"Template swings with the clip list and the next ball: {tp['before']}. The model's calls would add "
            f"{tp['fill_added']} (match {by_dom['match']}, solo {by_dom['solo']})"
            + (": " + ", ".join(f"{k} {v}" for k, v in sorted(added.items())) if added else "")
            + f"; override would add {tp['override_added']} more. Only footage whose gate is open changes "
            "(table above). Check them with python -m proshape.labelpage --template after the rebuild.", "",
            "## Labels", "",
            f"{lab['matched']} labels matched a swing (same clip and player slot, contact within {MATCH_S:g} s); "
            f"{lab['unmatched']} matched none and are left out of every number above: "
            + ("; ".join(f"{d}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())) for d, c in
                         sorted(lab["unmatched_by"].items())) or "none") + "."]
    for u in lab["unmatched_list"]:
        out.append(f"- unmatched: {u['clip']} slot {u['slot']} at {u['t_clip']:.2f} s ({u['cls']}, {u['pick']}): "
                   f"{u['why']}")
    if lab["no_features"]:
        out.append(f"- {lab['no_features']} matched labels have no pose file here, so no model prediction.")
    if lab["rule_unknown_not_reaching_model"]:
        out.append("- Shot-typed labels where the rule says unknown and the model is not asked: " + ", ".join(
            f"{k} {v}" for k, v in sorted(lab["rule_unknown_not_reaching_model"].items(), key=lambda kv: -kv[1])) + ".")
    out += ["", "## Threshold sweep: the model's own calls (right/called)", "", "| threshold | match | solo |",
            "|---|---|---|"]
    for s in rep["sweep"]:
        out.append(f"| {s['threshold']:.2f} | {s['match']['right']}/{s['match']['calls']} | "
                   f"{s['solo']['right']}/{s['solo']['calls']} |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None, out_dir: Path | None = None, raw_dir: Path | None = None) -> int:
    from proshape import court as court_mod
    from proshape.extract import OUT_DIR, RAW_DIR
    from proshape.labelpage import labels_path, latest, read_records

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--comments", action="store_true", help="how each label comment is read")
    ap.add_argument("--no-weak", action="store_true", help="train on your labels only, no next-ball rule calls")
    a = ap.parse_args(argv)
    out = Path(out_dir) if out_dir else OUT_DIR
    raw = Path(raw_dir) if raw_dir else (RAW_DIR if out_dir is None else out / "raw")
    report_path = out / "shot_report.md"
    if a.train:
        summaries = json.loads((out / "swings.json").read_text())
        records = read_records(labels_path(out))
        try:
            model, rep = train(summaries, records, raw, lambda cid: court_mod.court_dir(out) / f"{cid}.json",
                               weak=not a.no_weak)
        except NotEnoughLabels as exc:
            print(f"Not trained: {exc}. Label more shot types on the label page (python -m proshape.labelpage).")
            return 1
        with open(model_path(out), "wb") as fh:
            pickle.dump(model, fh)
        (out / "shot_report.json").write_text(json.dumps(rep, indent=1))
        report_path.write_text(report_md(rep))
        print(report_md(rep))
        print(f"Model: {model_path(out)} (this computer only). Run python -m proshape.run --skip-fetch to use it, "
              "then python -m proshape.labelpage --template to check the template.")
    elif a.report:
        if not report_path.exists():
            print("No shot model trained yet: python -m proshape.shots --train. Until then the clip list and the next "
                  "ball alone decide the shot played.")
        else:
            print(report_path.read_text())
            if not model_path(out).exists():
                print(f"No {model_path(out).name} here, so the run does not use a shot model.")
    elif a.comments:
        seen: dict[tuple[str, str, str], int] = {}
        for r in latest(read_records(labels_path(out))).values():
            if "stroke" in r:
                k = (label_class(r), str(r.get("stroke")), str(r.get("comment") or ""))
                seen[k] = seen.get(k, 0) + 1
        for (cls, stroke, comment), n in sorted(seen.items()):
            print(f"{cls:12s} | {stroke:8s} | {n:3d} | {comment}")
    else:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
