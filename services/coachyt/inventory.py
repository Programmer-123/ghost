"""Count what the labels hold, before any test is designed and before any model exists. Read only, counts only.
Owner: aryan.

    python -m coachyt inventory --data <youtube_poc folder>

Prints one JSON object with no video id, link, title, channel name or caption in it. Free-text labels written by the
checking model (body part, stroke) are listed only when at least MIN_SHOWN rows share them.
"""

from __future__ import annotations

import collections
from pathlib import Path

import numpy as np

from coachyt import files, vocab

MIN_SHOWN = 5
WRISTS = (15, 16)


def _count(values) -> dict:
    return dict(collections.Counter(str(v) for v in values).most_common())


def _cross(rows: list[dict], a: str, b: str) -> dict:
    out: dict[str, dict] = {}
    for r in rows:
        d = out.setdefault(str(r[a]), {})
        d[str(r[b])] = d.get(str(r[b]), 0) + 1
    return out


def _pct(x, qs=(5, 25, 50, 75, 95)) -> list[float]:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    return [round(float(q), 3) for q in np.percentile(x, qs)] if len(x) else []


def _concentration(rows: list[dict]) -> dict:
    per = np.array(sorted(collections.Counter(r["group"] for r in rows).values(), reverse=True) or [0])
    return {"groups": int((per > 0).sum()), "videos": len({r["video"] for r in rows}),
            "clips": len({r["skeleton"] for r in rows}), "rows_per_group_pct": _pct(per),
            "largest_group": int(per[0]), "top10_share": round(float(per[:10].sum() / max(1, per.sum())), 3)}


def _pose_stats(root: Path, rows: list[dict], sample: int) -> dict:
    seen, stats = set(), []
    for r in rows:  # rows are already in a fixed shuffled order
        if len(stats) >= sample:
            break
        if r["skeleton"] in seen:
            continue
        seen.add(r["skeleton"])
        p = files.load_pose(root / "pose" / r["skeleton"])
        if p is None:
            stats.append(None)
            continue
        w, t = p["world"], p["t"]
        ok = np.isfinite(w[:, 0, 0])
        with np.errstate(all="ignore"):
            dt = np.diff(t)
            v = np.linalg.norm(np.diff(w[:, WRISTS], axis=0), axis=2) / np.where(dt > 0, dt, np.nan)[:, None]
            fast = np.nanpercentile(v, 95) if np.isfinite(v).any() else np.nan
        stats.append({"frames": len(t), "dt": float(np.median(dt)), "len_s": float(t[-1] - t[0]),
                      "posed": float(ok.mean()),
                      "legs_vis": float(np.median(p["vis"][ok][:, 25:29])) if ok.any() else np.nan,
                      "wrist_vis": float(np.median(p["vis"][ok][:, 15:17])) if ok.any() else np.nan,
                      "wrist95": float(fast), "on_screen": r["on_screen"], "sport": r["sport"]})
    good = [s for s in stats if s]
    out = {"asked": len(stats), "unreadable": len(stats) - len(good)}
    for k in ("frames", "dt", "len_s", "posed", "legs_vis", "wrist_vis", "wrist95"):
        out[k] = _pct([s[k] for s in good])
    for f in ("on_screen", "sport"):
        out[f"wrist95_by_{f}"] = {v: _pct([s["wrist95"] for s in good if s[f] == v], (25, 50, 75))
                                  for v in sorted({str(s[f]) for s in good})}
    return out


def _agreement(root: Path, second: str) -> dict:
    """How often two checking models agree about the same clip (first look v `second`)."""
    a = {r["key"]: r for r in files.read_jsonl(root / "judged.jsonl")}
    pairs = [(a[r["key"]], r) for r in files.read_jsonl(root / second) if r.get("key") in a]
    both = [(x, y) for x, y in pairs if x.get("usable") and y.get("usable")]
    out: dict = {"pairs": len(pairs), "both_usable": len(both)}
    if not pairs:
        return out
    out["agree_usable"] = round(float(np.mean([x.get("usable") == y.get("usable") for x, y in pairs])), 3)
    for f in ("frames_show", "phase", "on_screen", "sport"):
        out[f"agree_{f}"] = round(float(np.mean([x.get(f) == y.get(f) for x, y in both])), 3) if both else None
    bg = [(vocab.body_group(x.get("body_part")), vocab.body_group(y.get("body_part"))) for x, y in both]
    out["agree_body_group"] = round(float(np.mean([p == q for p, q in bg])), 3) if bg else None
    out["frames_show_first_v_second"] = _count(f"{x.get('frames_show')}|{y.get('frames_show')}" for x, y in both)
    ff = [(x["frames_show"], y["frames_show"]) for x, y in both
          if x.get("frames_show") in ("fault", "fix") and y.get("frames_show") in ("fault", "fix")]
    out["fault_fix_only"] = {"n": len(ff), "agree": round(float(np.mean([p == q for p, q in ff])), 3) if ff else None}
    return out


def _blind(root: Path, rows: list[dict], name: str) -> dict:
    """Does the fault-or-fix label survive when the caption is hidden? Counts of label|answer, and the match rate.

    With `name` the control file (another clip's stills), the match rate shows how far good guessing alone gets.
    """
    label = {r["key"]: r for r in rows if r["frames_show"] in ("fault", "fix")}
    got = [(label[a["key"]], a) for a in files.read_jsonl(root / name) if a.get("key") in label]
    out: dict = {"asked": len(got), "marked": sum(bool(a.get("marked")) for _, a in got)}
    for who, use in (("all", lambda r: True), ("learners", lambda r: r["on_screen"] == "student"),
                     ("others", lambda r: r["on_screen"] != "student")):
        pairs = [(r["frames_show"], a["answer"]) for r, a in got if use(r) and not a.get("marked")]
        clear = [(x, y) for x, y in pairs if y in ("fault", "fix")]
        out[who] = {"label_v_blind": _count(f"{x}|{y}" for x, y in pairs), "clear": len(clear),
                    "match": round(float(np.mean([x == y for x, y in clear])), 3) if clear else None}
    return out


def inventory(root: Path, sample: int = 400, before: Path | None = None) -> dict:
    every = files.load_rows(root, usable_only=False, before=before)
    rows = [r for r in every if r["usable"]]
    for r in rows:
        r["body_group"], r["family"] = vocab.body_group(r["body_part"]), vocab.stroke_family(r["stroke"])
    ff = [r for r in rows if r["frames_show"] in ("fault", "fix")]
    student = [r for r in rows if r["on_screen"] == "student"]
    by_clip: dict[str, list[dict]] = {}
    for r in rows:
        by_clip.setdefault(r["skeleton"], []).append(r)
    many = [v for v in by_clip.values() if len(v) > 1]
    parts = collections.Counter(str(r["body_part"]).lower().strip() for r in rows)
    missed = collections.Counter(str(r["body_part"]).lower().strip() for r in rows if r["body_group"] is None)
    strokes = {s: {k: n for k, n in collections.Counter(str(r["stroke"]).lower() for r in rows if r["sport"] == s)
                   .most_common(12) if n >= MIN_SHOWN} for s in sorted({str(r["sport"]) for r in rows})}
    # how often one coach shows only faults or only fixes: a model could then learn the coach, not the movement
    per: dict[str, list[int]] = {}
    for r in ff:
        per.setdefault(r["group"], []).append(int(r["frames_show"] == "fault"))
    big = [np.mean(v) for v in per.values() if len(v) >= 5]
    pro = files.read_jsonl(root / "pro" / "labels.jsonl")
    cand_pro = {str(c.get("id")): c for c in files.read_jsonl(root / "pro" / "candidates.jsonl")}
    out = {
        "what": "counts only, before any model", **files.PROVENANCE,
        "rows": {"checked": len(every), "usable": len(rows)}, "all": _concentration(rows),
        "fault_fix": {**_concentration(ff), "rows": len(ff)},
        "student": {**_concentration(student), "rows": len(student)},
        "by": {f: _count(r[f] for r in rows) for f in ("sport", "frames_show", "on_screen", "phase", "scope",
                                                       "level_hint", "confidence", "body_group", "family")},
        "cross": {"frames_show_x_on_screen": _cross(rows, "frames_show", "on_screen"),
                  "frames_show_x_sport": _cross(rows, "frames_show", "sport"),
                  "frames_show_x_body": _cross(ff, "frames_show", "body_group"),
                  "sport_x_body": _cross(rows, "sport", "body_group")},
        "searched_sport_differs": round(float(np.mean([r["sport"] != r["searched_sport"] for r in rows] or [0])), 3),
        "clips_with_several_rows": {"clips": len(many), "rows": sum(map(len, many)),
                                    "same_body_group": round(float(np.mean([len({r["body_group"] for r in v}) == 1
                                                                            for v in many] or [0])), 3),
                                    "same_frames_show": round(float(np.mean([len({r["frames_show"] for r in v}) == 1
                                                                             for v in many] or [0])), 3)},
        "fault_share_per_coach_pct": _pct(big), "coaches_with_5_fault_or_fix": len(big),
        "body_part_strings": {k: n for k, n in parts.most_common(90) if n >= MIN_SHOWN},
        "body_part_no_group": {k: n for k, n in missed.most_common(40) if n >= MIN_SHOWN},
        "body_part_no_group_rows": sum(missed.values()), "strokes": strokes,
        "pose": _pose_stats(root, rows, sample),
        "audit": _agreement(root, "judged_audit.jsonl"), "second_look": _agreement(root, "judged_opus.jsonl"),
        "blind": _blind(root, rows, "judged_blind.jsonl"),
        "blind_wrong_stills": _blind(root, rows, "judged_blind_control.jsonl"),
        "pro": {"strokes": len(pro), "videos": len({r.get("video") for r in pro}),
                "players": len({r.get("player") for r in pro}),
                "channels": len({files.norm(cand_pro.get(str(r.get("video")), {}).get("channel")) for r in pro}),
                "sport": _count(r.get("sport") for r in pro), "fps_pct": _pct([r.get("fps") for r in pro]),
                "posed_pct": _pct([r.get("posed_share") for r in pro])},
    }
    if before:  # channels that had no clip in the older copy: nothing learned from it can have touched them
        new = [r for r in rows if r["fresh"]]
        out["fresh"] = {**_concentration(new), "rows": len(new), "on_screen": _count(r["on_screen"] for r in new),
                        "fault_fix": _count(r["frames_show"] for r in new if r["frames_show"] in ("fault", "fix")),
                        "learner_fault_fix": _count(r["frames_show"] for r in new if r["on_screen"] == "student"
                                                    and r["frames_show"] in ("fault", "fix")),
                        "learner_blind": _count(r["blind"] for r in new if r["on_screen"] == "student")}
    return out
