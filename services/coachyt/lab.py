"""Many ideas, one honest test. Owner: aryan.

A quarter of the channels, and every channel found after 21 Dec 2026, are locked away. Ideas are tried on the rest
with five folds by channel, and every try is written to lab/log.jsonl, so the number of tries is known. When one idea
is chosen, `final` trains it on all the open channels and scores the locked ones. It runs once for each fixed copy of
the data and refuses to run again.

    python -m coachyt.lab try   --data <dataset> --work <own folder> --method trees_measures [--seed 0]
    python -m coachyt.lab table --work <own folder>
    python -m coachyt.lab final --data <dataset> --work <own folder> --method trees_measures

A method is a function in a methods_*.py file, marked with @method(...). It gets the rows it may learn from and the
rows to answer, and returns, for each question it answers, one line of chances per row: fault (fix, fault) and body
(one column per body part). The cue sentence is never given to a method: `Side` does not hold it.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from coachyt import features, files, folds, measures, run, score, signals, simple, vocab
from coachyt.pack import FPS

LOCK = 4  # one channel in this many
ANSWERS = {"fault": 2, "body": len(vocab.BODY_GROUPS), "phase": len(run.PHASES)}
METHODS: dict[str, tuple] = {}
CLEAR = {"fault": 1, "fix": 0}
UNCHECKED = {"fault": 0.72, "fix": 0.92}  # how often the caption's label proved right where the stills could tell
STILLS = (1.25, 3.75, 6.25, 8.75)  # seconds into the clip at which the four stills were taken


def locked(row: dict) -> bool:
    """Is this row's channel kept for the final test? Decided by the channel's code alone, so it never changes."""
    n = int(hashlib.sha256(f"coachyt locked {row['group']}".encode()).hexdigest()[:8], 16)
    return bool(row["fresh"]) or n % LOCK == 0


def method(name: str, knows: tuple[str, ...] = ("place", "part")):
    """Register a method. `knows` says what it is told besides the movement: place (sport and stroke), part (body part
    and phase), lines (which measurements the fault is about, and which way) and lines2 (the same with the second,
    richer menu of `signals.py`, written from what the fault and the fix look like). The no-movement method it is
    compared with is told exactly the same."""
    def add(f):
        if name in METHODS:
            raise ValueError(f"two methods called {name}")
        METHODS[name] = (f, tuple(knows))
        return f
    return add


def load_methods() -> None:
    for p in sorted(Path(__file__).parent.glob("methods_*.py")):
        __import__(f"coachyt.{p.stem}")


class Rows:
    """A table of arrays with one line per row."""

    def __len__(self) -> int:
        return len(self.group)

    def take(self, at: np.ndarray):
        return type(self)(**{f.name: None if (v := getattr(self, f.name)) is None else v[at]
                             for f in dataclasses.fields(self)})

    @property
    def place(self) -> np.ndarray:
        return self.sport * len(run.FAMILIES) + self.family


@dataclasses.dataclass
class Side(Rows):
    """Some rows with everything a method may look at. `fault` is what the body shows, 1 fault, 0 fix, -1 neither or
    not known: the stills answer where that was clear, otherwise the caption's label. `w` is a weight."""
    x: np.ndarray  # (rows, 150, 21, 3) half floats, 15 frames a second, torso lengths, facing forward
    mask: np.ndarray
    feats: np.ndarray  # features.table
    table: np.ndarray  # measures.clip_table for every row: (rows, columns, moments)
    read: np.ndarray  # signals.readings for every row: (rows, columns, moments)
    time: np.ndarray  # signals.over_time for every row: (rows, 150, columns), half floats
    sport: np.ndarray
    family: np.ndarray
    body: np.ndarray
    phase: np.ndarray
    said: np.ndarray  # (rows, 2) seconds into the clip between which the coach says the cue
    lines: np.ndarray  # object array: [[column, moment, direction], ...] of the fault, from its text
    lines2: np.ndarray  # the same with the columns and moments of signals.py
    lines3: np.ndarray  # [[column, moment, value with the fault, value when right, 1 to 3 how sure], ...]
    ask: np.ndarray  # a code for the question: rows with the same one were asked the same thing about other clips
    group: np.ndarray
    video: np.ndarray
    screen: np.ndarray  # coach_demo, student, pro_player or multiple
    fault: np.ndarray | None  # None on the rows to answer
    clear: np.ndarray | None  # only the answer from stills without the caption: 1, 0, or -1 when not clear or not asked
    marked: np.ndarray  # the coach had drawn on the stills
    own: np.ndarray  # False: another coach's question, put to this clip's stills. No bar is judged on those
    view: np.ndarray  # how far the player stands side on: 0 facing the camera or away, 1 side on, NaN not known
    seen: np.ndarray  # (rows, 21) how sure the pose model was of each joint, 0 to 1, NaN not known
    stills: np.ndarray  # (rows, 4, 2) for up to four stills: seconds into the clip, and 1 fault, 0 fix, NaN can't tell
    near: np.ndarray  # (rows, 4, columns) signals.over_time around each still
    clip: np.ndarray  # which clip of clips.npz, to find it in Spare.eyes
    w: np.ndarray

    def unlabelled(self) -> "Side":
        return dataclasses.replace(self, fault=None, clear=None, marked=np.zeros(len(self), bool),
                                   stills=np.full_like(self.stills, np.nan))


@dataclasses.dataclass
class Asked(Rows):
    """Every question that was put to the four stills of a clip with one person, the ones nobody could answer too.
    From those a method can learn when a question can be answered at all."""
    near: np.ndarray  # as in Side
    clip: np.ndarray
    say: np.ndarray  # (rows, 4) 1 fault, 0 fix, -1 can't tell
    view: np.ndarray
    sport: np.ndarray
    family: np.ndarray
    body: np.ndarray
    phase: np.ndarray
    lines3: np.ndarray
    group: np.ndarray
    own: np.ndarray


@dataclasses.dataclass
class Spare:
    """What else there is to learn from, from channels the test does not hold: movement without labels (unlabelled
    clips and professional strokes), and every question put to the stills. `eyes` is what an open picture model sees
    in the stills of every clip, by `Side.clip`: a description to read, never a label."""
    x: np.ndarray
    mask: np.ndarray
    group: np.ndarray
    asked: Asked | None = None
    eyes: np.ndarray | None = None  # eyes.py: (clips, 4, spots, width), NaN where there was no still

    def without(self, groups: set[str]) -> "Spare":
        keep, gone = ~np.isin(self.group, sorted(groups)), sorted(groups)
        return Spare(self.x[keep], self.mask[keep], self.group[keep], None if self.asked is None else
                     self.asked.take(np.flatnonzero(~np.isin(self.asked.group, gone))), self.eyes)


def load(root: Path, work: Path) -> tuple[Side, Spare, np.ndarray]:
    """Every row, the spare movement, and which rows are locked. Measured once, then kept in lab/cache.npz."""
    rows, d, extra = run.prepare(root, work)
    said = np.array([r["advice_in_clip"][:2] for r in rows], np.float32)
    code = b"".join((Path(m.__file__).read_bytes() for m in (features, measures, signals)))
    hands = left_hands([r["skeleton"] for r in rows], work)
    look = _look(rows, work, d["mask"])
    stamp = hashlib.sha256(d["x"].tobytes() + said.tobytes() + code + repr(hands).encode()
                           + look["sure"].tobytes()).hexdigest()
    cache, got = work / "lab" / "cache.npz", None
    if cache.exists():
        with np.load(cache) as z:
            if str(z["stamp"]) == stamp:
                got = {k: z[k] for k in ("feats", "table", "read", "time")}
    if got is None:
        got = _in_parts(_measure, (d["x"], d["mask"], said, hands, look["sure"]), len(rows))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, stamp=stamp, **got)

    def lines(name: str, field: str) -> np.ndarray:
        have, at = {r["key"]: r[field] for r in files.read_jsonl(work / name)}, np.empty(len(rows), object)
        at[:] = [have.get(r["key"], []) for r in rows]
        return at

    shown, w = np.asarray(d["fault"]).copy(), np.asarray(d["w"]).copy()
    at = {r["key"]: i for i, r in enumerate(rows)}
    own, other, stills = {}, [], np.full((len(rows), 4, 2), np.nan, np.float32)
    many = files.read_jsonl(work / "many.jsonl")
    for r in many:
        if r["key"] in at and r["own"]:
            own[r["key"]] = r
            stills[at[r["key"]]] = _stills(r)
        elif r["key"] in at and set(r["say"]) & set(CLEAR) and vocab.body_group(r["body_part"]) and r["phase"] in \
                run.PHASES:
            other.append(r)
    clear, marked = np.full(len(rows), -1), np.zeros(len(rows), bool)
    for i, r in enumerate(rows):
        first, again = CLEAR.get(r["blind"], -1), whole(own[r["key"]]["say"]) if r["key"] in own else -1
        clear[i] = first if again in (-1, first) else again if first == -1 else -1  # two clear looks must agree
        marked[i] = r["marked"] or (r["key"] in own and own[r["key"]]["marked"])
        if clear[i] >= 0:
            shown[i] = clear[i]
        elif r["blind"] == "neither" or first != again and -1 not in (first, again):
            shown[i] = -1
        elif r["frames_show"] in UNCHECKED:
            w[i] *= UNCHECKED[r["frames_show"]]
    side = Side(d["x"], d["mask"], **got, sport=d["sport"], family=d["family"], body=d["body"], phase=d["phase"],
                said=said, lines=lines("measured.jsonl", "measures"), lines2=lines("lines2.jsonl", "lines"),
                lines3=lines("lines3.jsonl", "lines"), ask=np.array([r["key"] for r in rows]),
                group=np.array([r["group"] for r in rows]), video=d["video"],
                screen=np.array([str(r["on_screen"]) for r in rows]), fault=shown, clear=clear, marked=marked, w=w,
                own=np.ones(len(rows), bool), stills=stills, near=near_stills(got["time"]), view=look["view"],
                seen=look["seen"], clip=_clips(rows, work))
    asked = _asked(side, [r for r in many if r["key"] in at], at, work)
    if other:
        side = _with_others(side, other, at, *({r["key"]: r["lines"] for r in files.read_jsonl(work / f)}
                                               for f in ("lines2.jsonl", "lines3.jsonl")))
    eyes = np.load(work / "eyes.npy", mmap_mode="r") if (work / "eyes.npy").exists() else None
    return side, Spare(extra["x"], extra["mask"], extra["group"], asked, eyes), np.array(
        [*(locked(r) for r in rows), *(locked(rows[at[r["key"]]]) for r in other)], bool)


def _clips(rows: list[dict], work: Path) -> np.ndarray:
    with np.load(work / "clips.npz") as z:
        at = {str(n): i for i, n in enumerate(z["names"])}
    return np.array([at[r["skeleton"]] for r in rows])


def _measure(x: np.ndarray, mask: np.ndarray, said: np.ndarray, hands: list, sure: np.ndarray) -> dict:
    """Everything that is read off the skeletons, for some of the clips."""
    over = signals.all_over_time(x, mask, hands, sure)
    return {"feats": features.table(x, mask), "time": over,
            "table": np.stack([measures.clip_table(a, m, tuple(s)) for a, m, s in zip(x, mask, said)]),
            "read": np.stack([signals.readings(a.astype(np.float32), tuple(s)) for a, s in zip(over, said)])}


def _in_parts(f, data: tuple, n: int, size: int = 250) -> dict:
    """f over slices of the data, on every processor, joined again in order."""
    cut = range(0, n, size)
    if n <= size:
        parts = [f(*data)]
    else:
        with ProcessPoolExecutor(os.cpu_count()) as pool:
            parts = list(pool.map(f, *([v[a:a + size] for a in cut] for v in data)))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def left_hands(clips: list[str], work: Path) -> list[bool | None]:
    """Does the player hit with the left hand? Read from the stills, or told by the player. None when nobody said."""
    if not (work / "hands.jsonl").exists():
        return [None] * len(clips)
    left = {r["skeleton"]: r["hand"] == "left" for r in files.read_jsonl(work / "hands.jsonl")}
    return [left.get(c) for c in clips]


def _look(rows: list[dict], work: Path, mask: np.ndarray) -> dict[str, np.ndarray]:
    """How the camera saw each clip. sure: (rows, frames, 21), 0 to 1. Without look.npz every joint counts as seen."""
    view, sure = np.full(len(rows), np.nan, np.float32), np.ones((*mask.shape, 21), np.float16)
    if (work / "look.npz").exists():
        with np.load(work / "look.npz") as z:
            facing, seen, have = z["facing"], z["seen"], z["have"]
        for i, k in enumerate(_clips(rows, work)):
            if have[k] and mask[i].any():
                view[i], sure[i] = np.abs(np.sin(facing[k][mask[i]].astype(float))).mean(), seen[k] / 15
    mean = np.stack([a[m].astype(np.float32).mean(0) if m.any() else np.full(21, np.nan) for a, m in zip(sure, mask)])
    return {"view": view, "seen": mean.astype(np.float32), "sure": sure}


def near_stills(time: np.ndarray, half: int = 3) -> np.ndarray:
    """(rows, 4, columns): every measurement around the moment of each still, NaN where it was not seen."""
    out = np.full((len(time), len(STILLS), time.shape[2]), np.nan, np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for k, t in enumerate(STILLS):
            f = int(t * FPS)
            out[:, k] = np.nanmean(time[:, f - half:f + half + 1].astype(np.float32), 1)
    return out


def _asked(s: Side, many: list[dict], at: dict[str, int], work: Path) -> Asked:
    """The whole table of questions and answers. `s` holds the clips' own rows, in the order of `at`."""
    lines = {r["key"]: r["lines"] for r in files.read_jsonl(work / "lines3.jsonl")}
    many = [r for r in many if lines.get(r["asked"]) and vocab.body_group(r["body_part"]) and r["phase"] in run.PHASES
            and s.screen[at[r["key"]]] in folds.SINGLE]
    i, asks = np.array([at[r["key"]] for r in many], int), np.empty(len(many), object)
    asks[:] = [lines[r["asked"]] for r in many]
    say = np.array([[CLEAR.get(v, -1) for v in (r["say"] + [""] * 4)[:4]] for r in many], int).reshape(-1, 4)
    return Asked(near=s.near[i], clip=s.clip[i], say=say, view=s.view[i], sport=s.sport[i], family=s.family[i],
                 lines3=asks,
                 body=np.array([vocab.BODY_GROUPS.index(vocab.body_group(r["body_part"])) for r in many], int),
                 phase=np.array([run.PHASES.index(r["phase"]) for r in many], int), group=s.group[i],
                 own=np.array([r["own"] for r in many], bool))


def whole(say: list[str]) -> int:
    """One answer for the clip: 1 or 0 when the clear stills all agree, -1 when none is clear or the clip shows both."""
    got = {CLEAR[v] for v in say if v in CLEAR}
    return got.pop() if len(got) == 1 else -1


def _stills(r: dict) -> np.ndarray:
    out = np.full((4, 2), np.nan, np.float32)
    for i, (t, v) in enumerate(zip(r["t"][:4], r["say"])):
        out[i] = t, CLEAR.get(v, np.nan)
    return out


def _with_others(s: Side, other: list[dict], at: dict[str, int], lines2: dict[str, list],
                 lines3: dict[str, list]) -> Side:
    """Add one row for each clear answer to another coach's question. When the cue was said means nothing for them."""
    more = s.take(np.array([at[r["key"]] for r in other]))
    more.body = np.array([vocab.BODY_GROUPS.index(vocab.body_group(r["body_part"])) for r in other])
    more.phase = np.array([run.PHASES.index(r["phase"]) for r in other])
    more.said = np.full_like(more.said, np.nan)
    more.read[:, :, signals.READ.index("spoken")] = np.nan
    more.table[:, :, measures.STATS.index("spoken")] = np.nan
    more.lines, more.lines2, more.lines3 = (np.empty(len(other), object) for _ in range(3))
    more.lines[:], more.lines2[:] = [[] for _ in other], [lines2.get(r["asked"], []) for r in other]
    more.lines3[:], more.ask = [lines3.get(r["asked"], []) for r in other], np.array([r["asked"] for r in other])
    more.fault = np.array([whole(r["say"]) for r in other])
    more.clear, more.marked = more.fault.copy(), np.array([r["marked"] for r in other], bool)
    more.w = np.where(np.isin(more.screen, folds.SINGLE), 1.0, 0.5).astype(np.float32) * np.array(
        [folds.CONFIDENCE.get(r["sure"], 0.5) for r in other], np.float32)
    more.own, more.stills = np.zeros(len(other), bool), np.stack([_stills(r) for r in other])
    return Side(**{f.name: np.concatenate([getattr(s, f.name), getattr(more, f.name)])
                   for f in dataclasses.fields(Side)})


def usual_over_time(s: Side, least: int = 40) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """(middle, spread) of every measurement for each place, from every sixth frame of these clips."""
    out, t = {}, s.time[s.own][:, ::6].astype(np.float32)
    place, sport = s.place[s.own], s.sport[s.own]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for p in range(len(run.SPORTS) * len(run.FAMILIES)):
            use = place == p
            if use.sum() < least:
                use = sport == p // len(run.FAMILIES)
            if use.sum() < least:
                use = np.ones(len(place), bool)
            lo, mid, hi = np.nanpercentile(t[use].reshape(-1, t.shape[2]), (25, 50, 75), axis=0)
            out[p] = mid, np.maximum((hi - lo) / 1.35, 1e-3)
    return out


def told(s: Side, knows: tuple[str, ...], usual: dict | None = None) -> np.ndarray:
    """What is known without looking at the movement, as columns. `usual` is what is usual in the training clips."""
    cols = [simple.onehot(s.sport, len(run.SPORTS)), simple.onehot(s.family, len(run.FAMILIES))]
    if "part" in knows:
        cols += [simple.onehot(s.body, len(vocab.BODY_GROUPS)), simple.onehot(s.phase, len(run.PHASES))]
    if "lines" in knows:
        cols.append(measures.asked(list(s.lines)))
    if "lines2" in knows:
        cols.append(signals.asked(list(s.lines2)))
    if "lines3" in knows:
        cols.append(signals.asked3(list(s.lines3), [usual[p] for p in s.place]))
    return np.concatenate(cols, 1)


def fit_simple(kind: str, a: np.ndarray, y: np.ndarray, w: np.ndarray, group: np.ndarray, b: np.ndarray, n: int,
               seed: int = 0) -> np.ndarray:
    """Tune a linear model or trees on held-back channels of the training side, refit, answer b. For any method."""
    has = y >= 0
    a, y, w, group = a[has], y[has], w[has], group[has]
    val = folds.held_back(list(group), np.ones(len(y), bool), salt=str(seed))
    return simple.tuned(kind, a, y, w, ~val, val, n)[0].predict(b, n)


def no_movement(train: Side, test: Side, knows: tuple[str, ...], seed: int = 0,
                asked: tuple[str, ...] = tuple(ANSWERS)) -> dict[str, np.ndarray]:
    """The method every other one has to beat: told the same, never shown the movement."""
    out = {}
    if "fault" in asked:
        usual = usual_over_time(train) if "lines3" in knows else None
        out["fault"] = fit_simple("linear", told(train, knows, usual), train.fault, train.w, train.group,
                                  told(test, knows, usual), 2, seed)
    where, mine = tuple(k for k in knows if k == "place"), train.take(np.flatnonzero(train.own))
    for q in (q for q in ("body", "phase") if q in asked):
        out[q] = fit_simple("linear", told(mine, where), getattr(mine, q), mine.w, mine.group, told(test, where),
                            ANSWERS[q], seed)
    return out


def scored(s: Side, got: dict[str, np.ndarray], ref: dict[str, np.ndarray], fold: np.ndarray,
           times: int = 1000) -> dict:
    """The scores of a method and of the no-movement method on the same rows, with ranges over whole channels."""
    single, out = np.isin(s.screen, folds.SINGLE), {}
    one = single & s.own
    rows = [{"video": v, "group": g} for v, g in zip(s.video, s.group)]
    if "fault" in got:
        p = {"pick": got["fault"], "blind": ref["fault"]}
        named = np.array([any(map(bool, v)) for v in zip(s.lines, s.lines2, s.lines3)])
        out["fault_same_question"] = _same_question(p, s.clear, single & (s.clear >= 0), s.ask, times)
        # clear is the truth the bars are judged on; other is other coaches' questions, told beside it
        for name, y, of in (("clear", s.clear, one), ("shown", s.fault, one), ("other", s.clear, single & ~s.own)):
            has = of & (y >= 0)
            for part, use in (("all", has), ("named", has & named), ("unmarked", has & ~s.marked),
                              ("learners", has & (s.screen == "student"))):
                out[f"fault_{name}_{part}"] = _short(run._fault(p, y, use, s.group, times))
            pairs = run._same_video(p, y, has, rows, times)
            out[f"fault_{name}_same_video"] = {k: pairs[k] for k in ("videos", "pairs")} | (
                {} if pairs["models"] is None else {"right": pairs["models"]["pick"], "ref": pairs["models"]["blind"]})
    for q in ("body", "phase"):
        if q in got:
            m = run._multi({"pick": got[q], "blind": ref[q]}, getattr(s, q), one, s.group, "blind", times)
            out[q] = {k: m[k] for k in ("rows", "top1", "gain", "gain_range")}
    if "body" in got and "phase" in got:
        gain = [np.log(np.clip(got[q], 1e-6, 1)) - np.log(np.clip(ref[q], 1e-6, 1)) for q in ("body", "phase")]
        hit = np.full(len(s), np.nan)
        for k in np.unique(fold):
            i = np.flatnonzero((fold == k) & one)
            hit[i] = score.ten_cues((gain[0][i][:, :, None] + gain[1][i][:, None, :]).reshape(len(i), -1),
                                    (s.body * ANSWERS["phase"] + s.phase)[i], s.place[i], s.group[i])
        ok = np.isfinite(hit)
        if ok.sum() >= 30:
            out["ten_cues"] = {"rows": int(ok.sum()), "hit": round(float(hit[ok].mean()), 4), "range": score.Resample(
                s.group[ok], times).range(lambda i: hit[ok][i].mean())}
    return out


def _same_question(p: dict, y: np.ndarray, use: np.ndarray, ask: np.ndarray, times: int) -> dict:
    """The same question asked about two clips, one showing the fault and one the fix: how often is the clip with the
    fault higher? Knowing the question is worth nothing here. Each question counts by its smaller side, and the range
    is over whole questions."""
    lean = {k: v[:, 1] - v[:, 0] for k, v in p.items()}
    got, weight = {k: [] for k in p}, []
    for q in np.unique(ask[use]):
        i = np.flatnonzero(use & (ask == q))
        a, b = i[y[i] == 1], i[y[i] == 0]
        if len(a) and len(b):
            weight.append(min(len(a), len(b)))
            for k, v in lean.items():
                d = v[a][:, None] - v[b][None]
                got[k].append(float(((d > 0) + 0.5 * (d == 0)).mean()))
    w = np.array(weight, float)
    if len(w) < 10:
        return {"questions": len(w), "right": None}
    v = {k: np.array(x) for k, x in got.items()}
    draw = np.random.default_rng(0).integers(0, len(w), (times, len(w)))
    spread = (v["pick"][draw] * w[draw]).sum(1) / w[draw].sum(1)
    return {"questions": len(w), "clips": int(use.sum()), "right": round(float((v["pick"] * w).sum() / w.sum()), 4),
            "range": [round(float(x), 4) for x in np.percentile(spread, (2.5, 97.5))],
            "ref": round(float((v["blind"] * w).sum() / w.sum()), 4)}


def _short(f: dict) -> dict:
    if f["auc"] is None:
        return {k: f[k] for k in ("rows", "faults", "auc")}
    return {"rows": f["rows"], "faults": f["faults"], "auc": f["auc"], "range": f["auc_range"],
            "ref": f["models"]["blind"]["auc"], "gain": f["gain"], "gain_range": f["gain_range"],
            "surest_tenth_right": f["surest_tenth_right"], "log_loss": f["models"]["pick"]["log_loss"]}


def _write(work: Path, name: str, out: dict, p: dict, fold: np.ndarray) -> None:
    lab = work / "lab"
    lab.mkdir(parents=True, exist_ok=True)
    np.savez(lab / f"{name}.npz", fold=fold, **{q: v.astype(np.float32) for q, v in p.items()})
    (lab / f"{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    with (lab / "log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def _folds(s: Side, k: int) -> np.ndarray:
    """Folds by channel, balanced on the coaches' own rows, so that more questions do not move a channel."""
    home = dict(zip(s.group[s.own], folds.assign(list(s.group[s.own]), [bool(v) for v in s.fault[s.own] == 1], k)))
    return np.array([home[g] for g in s.group])


def attempt(root: Path, work: Path, name: str, seed: int = 0, k: int = 5, times: int = 1000, log=print,
            data: tuple | None = None) -> dict:
    """Try one method on the open channels: five folds, every row answered by a model that never saw its channel."""
    t0, (f, knows) = time.time(), METHODS[name]
    side, spare, shut = data or load(root, work)
    s, spare = side.take(np.flatnonzero(~shut)), spare.without(set(side.group[shut]))
    fold = _folds(s, k)
    got: dict[str, np.ndarray] = {}
    ref: dict[str, np.ndarray] = {}
    for i in range(k):
        a, b = np.flatnonzero(fold != i), np.flatnonzero(fold == i)
        train, test = s.take(a), s.take(b).unlabelled()
        mine = f(train, test, spare.without(set(test.group)), seed)
        for into, ans in ((got, mine), (ref, no_movement(train, test, knows, asked=tuple(mine)))):
            for q, p in ans.items():
                if p.shape != (len(b), ANSWERS[q]) or not np.isfinite(p).all():
                    raise ValueError(f"{name} gave a wrong answer sheet for {q}: {p.shape}")
                into.setdefault(q, np.zeros((len(s), ANSWERS[q])))[b] = p
        log(f"{name}: fold {i} done at {time.time() - t0:.0f} s")
    out = {"what": "a try on the open channels", "method": name, "seed": seed, **files.PROVENANCE, "report_only": True,
           "rows": len(s), "channels": len(set(s.group)), "locked_rows": int(shut.sum()),
           "scores": scored(s, got, ref, fold, times), "seconds": round(time.time() - t0)}
    _write(work, f"try_{name}_{seed}", out, got, fold)
    return out


def final(root: Path, work: Path, name: str, seed: int = 0, times: int = 1000, log=print) -> dict:
    """The one test on the locked channels."""
    done = work / "lab" / "final.json"
    if done.exists():
        raise ValueError("the locked channels were already used for this copy of the data; see lab/final.json")
    f, knows = METHODS[name]
    side, spare, shut = load(root, work)
    train, test = side.take(np.flatnonzero(~shut)), side.take(np.flatnonzero(shut))
    log(f"training on {len(train)} rows, answering {len(test)} locked ones")
    got = f(train, test.unlabelled(), spare.without(set(test.group)), seed)
    fold = np.zeros(len(test), int)
    out = {"what": "the final test on the locked channels", "method": name, "seed": seed, **files.PROVENANCE,
           "report_only": True, "rows": len(test), "channels": len(set(test.group)), "trained_on": len(train),
           "scores": scored(test, got, no_movement(train, test, knows, asked=tuple(got)), fold, times),
           "tries_before": len(files.read_jsonl(work / "lab" / "log.jsonl"))}
    _write(work, "final", out, got, fold)
    return out


def table(work: Path) -> str:
    """Every try so far, best first by the frozen rule: area under the curve on clear rows."""
    lines = []
    for r in files.read_jsonl(work / "lab" / "log.jsonl"):
        s = r["scores"]
        if "fault_same_question" not in s and "body" not in s:
            continue  # tried before this score was kept; still counted as a try
        v = [s.get(f"fault_{k}", {}) for k in ("clear_all", "clear_named", "other_all", "shown_all")]
        pairs, same = s.get("fault_shown_same_video", {}).get("right", {}), s.get("fault_same_question", {})
        lines.append((v[0].get("auc") or 0, f"{r['method'][:30]:30} {r['seed']:2} "
                      + " ".join(f"{q.get('auc') or 0:.3f} ({q.get('gain') or 0:+.3f})" for q in v)
                      + f"  {same.get('right') or 0:.3f}  {pairs.get('right', 0):.3f}"
                      + f"  {v[0].get('surest_tenth_right') or 0:.2f}"
                      + f"  {s.get('body', {}).get('gain', 0):+.3f}"
                      + f"  {s.get('ten_cues', {}).get('hit', 0):.3f}  {r['seconds']:5} s"))
    head = (f"{'method':30} sd clear          named          others' cues   all shown       same q pairs"
            "  top   body    ten")
    return "\n".join([head, *(t for _, t in sorted(lines, reverse=True))])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m coachyt.lab")
    ap.add_argument("cmd", choices=("try", "final", "table", "methods"))
    ap.add_argument("--data")
    ap.add_argument("--work")
    ap.add_argument("--method", action="append", default=[])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    load_methods()
    if a.cmd == "methods":
        print("\n".join(sorted(METHODS)))
        return 0
    work, say = Path(a.work).expanduser(), lambda *t: print(*t, file=sys.stderr, flush=True)
    if a.cmd == "table":
        print(table(work))
        return 0
    root = Path(a.data).expanduser()
    if a.cmd == "final":
        print(files.canonical(final(root, work, a.method[0], a.seed, log=say)))
        return 0
    data = load(root, work)
    for name in a.method:
        print(files.canonical(attempt(root, work, name, a.seed, log=say, data=data)))
    return 0


if __name__ == "__main__":
    from coachyt import lab  # the methods register with the package's copy of this file, not with __main__

    raise SystemExit(lab.main())
