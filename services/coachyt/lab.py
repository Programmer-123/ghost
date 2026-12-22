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
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from coachyt import features, files, folds, measures, run, score, simple, vocab

LOCK = 4  # one channel in this many
ANSWERS = {"fault": 2, "body": len(vocab.BODY_GROUPS), "phase": len(run.PHASES)}
METHODS: dict[str, tuple] = {}
BLIND = {"fault": 1, "fix": 0}


def locked(row: dict) -> bool:
    """Is this row's channel kept for the final test? Decided by the channel's code alone, so it never changes."""
    n = int(hashlib.sha256(f"coachyt locked {row['group']}".encode()).hexdigest()[:8], 16)
    return bool(row["fresh"]) or n % LOCK == 0


def method(name: str, knows: tuple[str, ...] = ("place", "part")):
    """Register a method. `knows` says what it is told besides the movement: place (sport and stroke), part (body part
    and phase), lines (which measurements the fault is about, and which way). The no-movement method it is compared
    with is told exactly the same."""
    def add(f):
        if name in METHODS:
            raise ValueError(f"two methods called {name}")
        METHODS[name] = (f, tuple(knows))
        return f
    return add


def load_methods() -> None:
    for p in sorted(Path(__file__).parent.glob("methods_*.py")):
        importlib.import_module(f"coachyt.{p.stem}")


@dataclasses.dataclass
class Side:
    """Some rows with everything a method may look at. `fault` is 1 fault, 0 fix, -1 neither; `w` is a weight."""
    x: np.ndarray  # (rows, 150, 21, 3) half floats, 15 frames a second, torso lengths, facing forward
    mask: np.ndarray
    feats: np.ndarray  # features.table
    table: np.ndarray  # measures.clip_table for every row: (rows, columns, moments)
    sport: np.ndarray
    family: np.ndarray
    body: np.ndarray
    phase: np.ndarray
    said: np.ndarray  # (rows, 2) seconds into the clip between which the coach says the cue
    lines: np.ndarray  # object array: [[column, moment, direction], ...] of the fault, from its text
    group: np.ndarray
    video: np.ndarray
    screen: np.ndarray  # coach_demo, student, pro_player or multiple
    fault: np.ndarray | None  # None on the rows to answer
    blind: np.ndarray | None  # the answer given from stills without the caption, 1, 0, -1 for can't tell or not asked
    w: np.ndarray

    def __len__(self) -> int:
        return len(self.x)

    def take(self, at: np.ndarray) -> "Side":
        return Side(**{f.name: None if (v := getattr(self, f.name)) is None else v[at]
                       for f in dataclasses.fields(self)})

    def unlabelled(self) -> "Side":
        return dataclasses.replace(self, fault=None, blind=None)

    @property
    def place(self) -> np.ndarray:
        return self.sport * len(run.FAMILIES) + self.family


@dataclasses.dataclass
class Spare:
    """Movement without labels: unlabelled clips and professional strokes, from channels the test does not hold."""
    x: np.ndarray
    mask: np.ndarray
    group: np.ndarray

    def without(self, groups: set[str]) -> "Spare":
        keep = ~np.isin(self.group, sorted(groups))
        return Spare(self.x[keep], self.mask[keep], self.group[keep])


def load(root: Path, work: Path) -> tuple[Side, Spare, np.ndarray]:
    """Every row, the spare movement, and which rows are locked. Measured once, then kept in lab/cache.npz."""
    rows, d, extra = run.prepare(root, work)
    lines = {r["key"]: r["measures"] for r in files.read_jsonl(work / "measured.jsonl")}
    said = np.array([r["advice_in_clip"][:2] for r in rows], np.float32)
    stamp = hashlib.sha256(d["x"].tobytes() + said.tobytes()).hexdigest()
    cache = work / "lab" / "cache.npz"
    feats = table = None
    if cache.exists():
        with np.load(cache) as z:
            if str(z["stamp"]) == stamp:
                feats, table = z["feats"], z["table"]
    if feats is None:
        feats = features.table(d["x"], d["mask"])
        table = np.stack([measures.clip_table(a, m, tuple(s)) for a, m, s in zip(d["x"], d["mask"], said)])
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, feats=feats, table=table, stamp=stamp)
    at = np.empty(len(rows), object)
    at[:] = [lines.get(r["key"], []) for r in rows]
    side = Side(d["x"], d["mask"], feats, table, d["sport"], d["family"], d["body"], d["phase"], said, at,
                np.array([r["group"] for r in rows]), d["video"], np.array([str(r["on_screen"]) for r in rows]),
                d["fault"], np.array([BLIND.get(r["blind"], -1) for r in rows]), d["w"])
    return side, Spare(extra["x"], extra["mask"], extra["group"]), np.array([locked(r) for r in rows])


def told(s: Side, knows: tuple[str, ...]) -> np.ndarray:
    """What is known without looking at the movement, as columns."""
    cols = [simple.onehot(s.sport, len(run.SPORTS)), simple.onehot(s.family, len(run.FAMILIES))]
    if "part" in knows:
        cols += [simple.onehot(s.body, len(vocab.BODY_GROUPS)), simple.onehot(s.phase, len(run.PHASES))]
    if "lines" in knows:
        cols.append(measures.asked(list(s.lines)))
    return np.concatenate(cols, 1)


def fit_simple(kind: str, a: np.ndarray, y: np.ndarray, w: np.ndarray, group: np.ndarray, b: np.ndarray, n: int,
               seed: int = 0) -> np.ndarray:
    """Tune a linear model or trees on held-back channels of the training side, refit, answer b. For any method."""
    has = y >= 0
    a, y, w, group = a[has], y[has], w[has], group[has]
    val = folds.held_back(list(group), np.ones(len(y), bool), salt=str(seed))
    return simple.tuned(kind, a, y, w, ~val, val, n)[0].predict(b, n)


def no_movement(train: Side, test: Side, knows: tuple[str, ...], seed: int = 0) -> dict[str, np.ndarray]:
    """The method every other one has to beat: told the same, never shown the movement."""
    out = {"fault": fit_simple("linear", told(train, knows), train.fault, train.w, train.group, told(test, knows), 2,
                               seed)}
    where = tuple(k for k in knows if k == "place")
    for q in ("body", "phase"):
        out[q] = fit_simple("linear", told(train, where), getattr(train, q), train.w, train.group, told(test, where),
                            ANSWERS[q], seed)
    return out


def scored(s: Side, got: dict[str, np.ndarray], ref: dict[str, np.ndarray], fold: np.ndarray,
           times: int = 1000) -> dict:
    """The scores of a method and of the no-movement method on the same rows, with ranges over whole channels."""
    one, out = np.isin(s.screen, folds.SINGLE), {}
    rows = [{"video": v, "group": g} for v, g in zip(s.video, s.group)]
    if "fault" in got:
        p = {"pick": got["fault"], "blind": ref["fault"]}
        named = np.array([bool(v) for v in s.lines])
        for name, y in (("caption", s.fault), ("blind", s.blind)):  # which answer counts as true
            has = one & (y >= 0)
            for part, use in (("all", has), ("named", has & named), ("learners", has & (s.screen == "student"))):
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


def attempt(root: Path, work: Path, name: str, seed: int = 0, k: int = 5, times: int = 1000, log=print,
            data: tuple | None = None) -> dict:
    """Try one method on the open channels: five folds, every row answered by a model that never saw its channel."""
    t0, (f, knows) = time.time(), METHODS[name]
    side, spare, shut = data or load(root, work)
    s, spare = side.take(np.flatnonzero(~shut)), spare.without(set(side.group[shut]))
    fold = folds.assign(list(s.group), [bool(v) for v in s.fault == 1], k)
    got: dict[str, np.ndarray] = {}
    ref: dict[str, np.ndarray] = {}
    for i in range(k):
        a, b = np.flatnonzero(fold != i), np.flatnonzero(fold == i)
        train, test = s.take(a), s.take(b).unlabelled()
        for into, ans in ((got, f(train, test, spare.without(set(test.group)), seed)),
                          (ref, no_movement(train, test, knows))):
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
           "scores": scored(test, got, no_movement(train, test, knows), fold, times),
           "tries_before": len(files.read_jsonl(work / "lab" / "log.jsonl"))}
    _write(work, "final", out, got, fold)
    return out


def table(work: Path) -> str:
    """Every try so far, best first by the caption label on rows whose fault can be measured."""
    lines = []
    for r in files.read_jsonl(work / "lab" / "log.jsonl"):
        s = r["scores"]
        v = [s.get(k, {}) for k in ("fault_caption_named", "fault_caption_all", "fault_blind_all")]
        pairs = s.get("fault_caption_same_video", {}).get("right", {})
        lines.append((v[0].get("auc") or 0, f"{r['method'][:34]:34} {r['seed']:2} "
                      + " ".join(f"{q.get('auc') or 0:.3f} ({q.get('gain') or 0:+.3f})" for q in v)
                      + f"  {pairs.get('right', 0):.3f}  {s.get('body', {}).get('gain', 0):+.3f}"
                      + f"  {s.get('ten_cues', {}).get('hit', 0):.3f}  {r['seconds']:5} s"))
    head = f"{'method':34} sd named          all            blind          pairs  body    ten"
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
