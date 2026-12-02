"""Check the shot labels by eye: how often does the next-ball rule agree with you?

    python -m proshape.label --n 50      # watch 50 match forehands and key in the shot (about 15 min)
    python -m proshape.label --score     # agreement between you and the rule
    python -m proshape.label --unknown   # label forehands whose shot nobody knows (e.g. slow-motion clips)

Your labels also count as the shot played: on the next python -m proshape.run, a
swing you called a straight drive can go into the template even from a clip whose
shots are unknown, and a swing you called something else is kept out even if the
rule called it a straight drive.

Each swing plays on a loop from 1 s before contact to 2.5 s after, with an orange
box on the player who hits. You see the clip on your own computer only. Keys:

  s  straight drive        c  crosscourt drive     l  lob (either way)
  d  straight drop         b  boast or crosscourt drop
  v  volley or anything else                        x  can't tell (skipped)
  q  save and stop (run it again to carry on)

Labels go to data/processed/pro_shape/labels.csv (git-ignored). The rule's own
label is never shown while you label.

What matters most is precision for straight drives: of the swings the rule calls
a straight drive, the share you also call one, because those are the swings in
the template. TRUST_MIN is the bar; below it the report says the template is not
trusted yet.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np

from proshape.rally import DRIVE

KEYS = {"s": DRIVE, "c": "crosscourt-drive", "l": "lob", "d": "straight-drop",
        "b": "boast-or-cross-drop", "v": "other", "x": "skip"}
TRUST_MIN = 0.8
PRE_S, POST_S = 1.0, 2.5
DRIVE_SHARE = 0.6        # share of the sample the rule calls a straight drive
FIELDS = ["swing", "clip", "you", "rule"]


def _coarse(label: str) -> str:
    """Put the rule's labels on the same scale as the keys."""
    return "lob" if label.endswith("-lob") else label


def candidates(summaries: list[dict], unknown: bool = False) -> list[dict]:
    """Usable forehands to label: from match play with a label from the rule, or (unknown=True)
    from clips whose shots nobody knows."""
    out = []
    for s in summaries:
        for w in s.get("swings", []):
            if w.get("shot") != "forehand" or not w.get("ok"):
                continue
            lab = (w.get("outcome") or {}).get("label")
            if unknown and s.get("shots") == "unknown":
                out.append(dict(w, clip=s["clip"], outcome={"label": "unknown"}))
            elif not unknown and s.get("shots") == "mixed" and lab and lab != "unknown":
                out.append(dict(w, clip=s["clip"]))
    return out


def hand_labels(path: Path) -> dict[str, str]:
    """Swing id -> your label, for run.py (skips "can't tell")."""
    return {r["swing"]: r["you"] for r in read_labels(path) if r["you"] != "skip"}


def sample(cands: list[dict], n: int, done: set[str], seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    todo = [c for c in cands if c["id"] not in done]
    drives = [c for c in todo if c["outcome"]["label"] == DRIVE]
    others = [c for c in todo if c["outcome"]["label"] != DRIVE]
    rng.shuffle(drives)
    rng.shuffle(others)
    k = min(len(drives), int(round(n * DRIVE_SHARE)))
    pick = drives[:k] + others[:n - k]
    if len(pick) < n:
        pick += drives[k:k + n - len(pick)]
    rng.shuffle(pick)
    return pick


def read_labels(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def score(rows: list[dict]) -> dict:
    """Agreement between your labels and the rule's, skipping 'can't tell'."""
    rows = [r for r in rows if r["you"] != "skip" and r["rule"] != "unknown"]
    pairs = [(r["you"], _coarse(r["rule"])) for r in rows]
    called = [y for y, rule in pairs if rule == DRIVE]
    yours = [rule for y, rule in pairs if y == DRIVE]
    confusion: dict[str, dict[str, int]] = {}
    for y, rule in pairs:
        confusion.setdefault(rule, {}).setdefault(y, 0)
        confusion[rule][y] += 1
    precision = (sum(y == DRIVE for y in called) / len(called)) if called else None
    recall = (sum(rule == DRIVE for rule in yours) / len(yours)) if yours else None
    agree = (sum(y == rule for y, rule in pairs) / len(pairs)) if pairs else None
    return {"labelled": len(rows), "rule_called_drive": len(called),
            "drive_precision": precision, "drive_recall": recall, "all_agree": agree,
            "trusted": bool(precision is not None and precision >= TRUST_MIN and len(called) >= 20),
            "trust_min": TRUST_MIN, "confusion_rule_vs_you": confusion}


def _box(img_frame: np.ndarray) -> tuple[int, int, int, int] | None:
    pts = img_frame[:, :2]
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 5:
        return None
    (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
    pad = 0.15 * max(x1 - x0, y1 - y0)
    return int(x0 - pad), int(y0 - pad), int(x1 + pad), int(y1 + pad)


def play(video: Path, swing: dict, raw2: dict, slot: int) -> str | None:
    """Loop one swing until a key is pressed. Returns the label, or None to quit."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    t0, t1 = max(0.0, swing["t_clip"] - PRE_S), swing["t_clip"] + POST_S
    frames = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t0 * fps))
    t_raw = np.asarray(raw2["t"])
    for i in range(int(t0 * fps), int(t1 * fps)):
        ok, frame = cap.read()
        if not ok:
            break
        k = int(np.clip(np.searchsorted(t_raw, i / fps), 0, len(t_raw) - 1))
        if i / fps <= swing["t_clip"] + 0.2:   # mark the hitter until just after contact
            pts = raw2["img"][k, slot] if np.asarray(raw2["img"]).ndim == 4 else raw2["img"][k]
            b = _box(pts)
            if b:
                cv2.rectangle(frame, b[:2], b[2:], (61, 138, 255), 3)
        frames.append(frame)
    cap.release()
    if not frames:
        return "skip"
    win = "Which shot? s c l d b v x, q to stop"
    legend = "s straight drive  c crosscourt  l lob  d straight drop  b boast/cross drop  v other  x can't tell  q stop"
    i = 0
    while True:
        f = frames[i % len(frames)].copy()
        cv2.putText(f, legend, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow(win, f)
        key = cv2.waitKey(int(1000 / fps)) & 0xFF
        if key == ord("q"):
            cv2.destroyAllWindows()
            return None
        if key < 128 and chr(key) in KEYS:
            return KEYS[chr(key)]
        i += 1


def main() -> None:
    from proshape.extract import OUT_DIR, RAW_DIR
    from proshape.fetch import CLIP_DIR, local_file
    from proshape.manifest import MANIFEST_PATH, load as load_manifest
    from proshape.skeleton import load_raw

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--unknown", action="store_true", help="label forehands from clips whose shots are unknown")
    ap.add_argument("--manifest", default=str(MANIFEST_PATH))
    a = ap.parse_args()
    labels_path = OUT_DIR / "labels.csv"
    if a.score:
        result = score(read_labels(labels_path))
        (OUT_DIR / "label_score.json").write_text(json.dumps(result, indent=1))
        p = result["drive_precision"]
        print(f"{result['labelled']} swings labelled; the rule called {result['rule_called_drive']} straight drives.")
        print(f"Of those, you agreed on {p:.0%}." if p is not None else "No straight drives labelled yet.")
        print("Trusted." if result["trusted"] else
              f"Not trusted yet (need at least {TRUST_MIN:.0%} on at least 20 of the rule's straight drives).")
        return
    summaries = json.loads((OUT_DIR / "swings.json").read_text())
    done = {r["swing"] for r in read_labels(labels_path)}
    todo = sample(candidates(summaries, unknown=a.unknown), a.n, done)
    if not todo:
        print("Nothing to label: run python -m proshape.run on match clips first.")
        return
    clips = {c.id: c for c in load_manifest(a.manifest)}
    raws: dict[str, dict] = {}
    new = not labels_path.exists()
    with open(labels_path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for k, s in enumerate(todo):
            clip = clips.get(s["clip"])
            video = local_file(clip, CLIP_DIR) if clip else None
            if video is None:
                print(f"{s['id']}: clip not on disk, skipped")
                continue
            raws.setdefault(s["clip"], load_raw(RAW_DIR / f"{s['clip']}.npz"))
            print(f"{k + 1}/{len(todo)}  {s['id']}")
            you = play(video, s, raws[s["clip"]], int(s.get("slot", 0)))
            if you is None:
                break
            w.writerow({"swing": s["id"], "clip": s["clip"], "you": you, "rule": s["outcome"]["label"]})
            fh.flush()
    print("Saved. Run python -m proshape.label --score")


if __name__ == "__main__":
    main()
