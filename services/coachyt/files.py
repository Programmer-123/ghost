"""Read the clip labels, the checking model's answers and the skeletons made by the YouTube dataset run. Read only.
Owner: aryan.

The dataset lives on aryan's Mac in data/processed/strokebank/youtube_poc/ (git-ignored). Files used here:
  labels.jsonl      one row per caption sentence that sounds like advice (skeleton file name, times, video, channel)
  judged.jsonl      one row per label that a vision model checked (usable, fault or fix, body part, phase, ...)
  judged_opus.jsonl the same check by a second, stronger model (it may be missing or only part done)
  judged_blind.jsonl  fault, fix, neither or can't tell, from stills and two neutral descriptions, without the caption
  candidates.jsonl and learner_candidates.jsonl  one row per video found (only to spot a video uploaded twice)
  pose/<name>.npz   fps, t, img, world (T, 33, 3), vis (T, 33), size
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

PROVENANCE = {"derived_from": "youtube_poc", "product_use": "coaching_model_only_no_media"}
JUDGED_FIELDS = ("sport", "stroke", "body_part", "phase", "frames_show", "on_screen", "scope", "level_hint",
                 "confidence", "caption_matches_frames", "usable", "cue", "fault")  # cue and fault stay in memory

FOUND = ("candidates.jsonl", "learner_candidates.jsonl")


def read_jsonl(path: Path) -> list[dict]:
    """Rows of a .jsonl file. A last line that is still being written by a running job is skipped, not an error."""
    if not path.exists():
        return []
    rows = []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise ValueError(f"{path.name}: line {i + 1} is not valid JSON") from None
    return rows


def key_of(label: dict) -> str:
    """The key the checking step used for a label row."""
    return f"{label['skeleton']}#{label['advice_t'][0]}"


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def channel_groups(labels: list[dict], candidates: list[dict]) -> dict[str, str]:
    """video id -> group. Clips of one group never sit on both sides of a split.

    A group is a channel. Two channels are joined when they posted what looks like the same video: the same title of
    four or more words and a length within 2 seconds. A video with no channel name is its own group.
    """
    parent: dict[str, str] = {}

    def find(a: str) -> str:
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    chan, meta = {}, {str(c.get("id")): c for c in candidates}
    for r in labels:
        v = str(r["video"])
        c = norm(r.get("channel") or meta.get(v, {}).get("channel") or "")
        chan[v] = f"channel:{c}" if c else f"video:{v}"
        find(chan[v])
    by_title: dict[str, list[tuple[float, str]]] = {}
    for v in chan:
        title = norm(meta.get(v, {}).get("title") or "")
        if len(title.split()) >= 4 and meta[v].get("duration"):
            by_title.setdefault(title, []).append((float(meta[v]["duration"]), v))
    for same in by_title.values():
        same.sort()
        for (d0, a), (d1, b) in zip(same, same[1:]):
            if d1 - d0 <= 2.0:
                parent[find(chan[a])] = find(chan[b])
    return {v: find(c) for v, c in chan.items()}


def load_rows(root: Path, usable_only: bool = True, before: Path | None = None) -> list[dict]:
    """Labels joined to their checks, in a fixed order. Each row gets `group` (see channel_groups).

    Where the second, stronger model has looked at the clip too, its answer is the label, and `agreed` says whether
    the two looks gave the same fault-or-fix answer and the same usable answer (None when only one model looked).
    `blind` is the answer given from stills without the caption (None when nobody asked) and `marked` says whether the
    coach had drawn on the picture, which could have helped. `before` is an older copy of the dataset: `fresh` is
    then True for rows of channels that had no clip at all in that copy, so nothing learned from it can have touched
    them. (A carried copy has it already.)
    """
    first = {r["key"]: r for r in read_jsonl(root / "judged.jsonl")}
    second = {r["key"]: r for r in read_jsonl(root / "judged_opus.jsonl")}
    judged = {**first, **second}
    blind = {r["key"]: r for r in read_jsonl(root / "judged_blind.jsonl")}
    labels = read_jsonl(root / "labels.jsonl")
    old = read_jsonl(before / "labels.jsonl") if before else []
    found = [c for r in (before, root) if r for f in FOUND for c in read_jsonl(r / f)]
    group = channel_groups([*old, *labels], found)
    known = {group[str(r["video"])] for r in old}
    rows = []
    for lab in labels:
        j = judged.get(key_of(lab))
        if j is None or (usable_only and not j.get("usable")):
            continue
        a, b = first.get(key_of(lab)), second.get(key_of(lab))
        same = None if a is None or b is None else all(a.get(f) == b.get(f) for f in ("usable", "frames_show"))
        rows.append({"key": key_of(lab), "agreed": same, "skeleton": lab["skeleton"], "video": str(lab["video"]),
                     "group": group[str(lab["video"])], "advice_t": [float(x) for x in lab["advice_t"]],
                     "advice_in_clip": [float(x) - float((lab.get("window_s") or [0.0])[0]) for x in lab["advice_t"]],
                     "searched_sport": lab.get("sport", ""), "lane": lab.get("lane", ""),
                     "blind": blind.get(key_of(lab), {}).get("answer"),
                     "marked": bool(blind.get(key_of(lab), {}).get("marked")),
                     "fresh": bool(lab.get("fresh") or (before and group[str(lab["video"])] not in known)),
                     **{f: j.get(f) for f in JUDGED_FIELDS}})
    rows.sort(key=lambda r: hashlib.sha1(r["key"].encode()).hexdigest())  # stable, and not grouped by video
    return rows


def load_pose(path: Path) -> dict | None:
    """One skeleton file, or None when it is missing, unreadable or has under 8 frames."""
    try:
        with np.load(path, allow_pickle=False) as z:
            out = {"fps": float(z["fps"]), "t": np.asarray(z["t"], float), "world": np.asarray(z["world"], np.float32),
                   "vis": np.asarray(z["vis"], np.float32), "img": np.asarray(z["img"], np.float32),
                   "size": np.asarray(z["size"], float)}
    except (OSError, KeyError, ValueError, EOFError):
        return None
    ok = out["world"].ndim == 3 and out["world"].shape[1:] == (33, 3) and len(out["t"]) == len(out["world"]) >= 8
    return out if ok else None


def canonical(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def stamp(obj: dict) -> str:
    """Short checksum of a result, so a copy pasted from the Mac can be checked against the original."""
    return hashlib.sha256(canonical(obj).encode()).hexdigest()[:16]
