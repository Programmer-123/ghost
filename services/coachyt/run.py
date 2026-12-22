"""The whole test: unseen channels, simple methods, the network, scores and frozen bars. Report only.
Owner: aryan.

    python -m coachyt pack --data <youtube_poc folder> --work <own folder>     (once; reads skeletons, writes arrays)
    python -m coachyt test --data <youtube_poc folder> --work <own folder>     (results.json holds numbers only)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from coachyt import features, files, folds, measures, pack, score, simple, vocab

SPORTS = ("badminton", "baseball", "boxing", "cricket", "golf", "squash", "tennis", "other")
PHASES = ("stance", "preparation", "backswing", "forward_swing", "contact", "follow_through", "footwork", "recovery",
          "whole_stroke", "not_a_stroke")
FAMILIES = tuple(name for name, _ in vocab.STROKES) + ("other",)
SIZES = {"sport": len(SPORTS), "family": len(FAMILIES), "body": len(vocab.BODY_GROUPS), "phase": len(PHASES)}
PRO_WINDOWS = 9


def _code(value, options) -> int:
    return options.index(value) if value in options else -1


def sport_of(value: str | None) -> str:
    return "baseball" if value == "softball" else value if value in SPORTS else "other"


def pack_all(root: Path, work: Path, log=print) -> dict:
    """Every clip that has a label row (usable or not) and ten-second pieces of the professional clips."""
    t0 = time.time()
    rows = files.load_rows(root, usable_only=False)
    names = sorted({r["skeleton"] for r in rows})
    x, m = pack.pack(root / "pose", names)
    work.mkdir(parents=True, exist_ok=True)
    np.savez(work / "clips.npz", x=x, mask=m, names=np.array(names))
    log(f"{len(names)} clips packed, {int((m.sum(1) > 0).sum())} with enough movement, {time.time() - t0:.0f} s")
    labels = files.read_jsonl(root / "pro" / "labels.jsonl")
    cand = {str(c.get("id")): c for c in files.read_jsonl(root / "pro" / "candidates.jsonl")}
    px, pm, pg = [], [], []
    for name, vid in sorted({(r["skeleton"], str(r["video"])) for r in labels}):
        pose = files.load_pose(root / "pro" / "pose" / name)
        if pose is None:
            continue
        chan = files.norm(cand.get(vid, {}).get("channel"))
        for k in range(PRO_WINDOWS):
            a = pose["t"][0] + 10.0 * k
            keep = (pose["t"] >= a) & (pose["t"] < a + 10.0)
            if keep.sum() < pack.MIN_FRAMES:
                continue
            xx, mm = pack.pack_clip({"t": pose["t"][keep], "world": pose["world"][keep]})
            if mm.any():
                px.append(xx.astype(np.float16))
                pm.append(mm)
                pg.append(f"channel:{chan}" if chan else f"video:{vid}")
    np.savez(work / "pro.npz", x=np.array(px, np.float16).reshape(-1, pack.FRAMES, len(pack.JOINTS), 3),
             mask=np.array(pm, bool).reshape(-1, pack.FRAMES), group=np.array(pg, dtype=str))
    out = {"clips": len(names), "with_movement": int((m.sum(1) > 0).sum()), "pro_pieces": len(px),
           "seconds": round(time.time() - t0, 1)}
    log(f"{len(px)} professional pieces")
    return out


def prepare(root: Path, work: Path) -> tuple[list[dict], dict, dict]:
    """Rows with a body-part group, a phase and enough movement; their arrays; and unlabelled movement by channel."""
    with np.load(work / "clips.npz") as z:
        x, m, names = z["x"], z["mask"], {str(n): i for i, n in enumerate(z["names"])}
    every = files.load_rows(root, usable_only=False)
    rows, dropped = [], {"no_body_group": 0, "too_little_movement": 0}
    for r in every:
        if not r["usable"]:
            continue
        r["body_group"] = vocab.body_group(r["body_part"])
        if r["body_group"] is None or r["phase"] not in PHASES:
            dropped["no_body_group"] += 1
        elif r["skeleton"] not in names or not m[names[r["skeleton"]]].any():
            dropped["too_little_movement"] += 1
        else:
            rows.append(r)
    at = np.array([names[r["skeleton"]] for r in rows])
    d = {"x": x[at], "mask": m[at], "sport": np.array([_code(sport_of(r["sport"]), SPORTS) for r in rows]),
         "family": np.array([_code(vocab.stroke_family(r["stroke"]), FAMILIES) for r in rows]),
         "body": np.array([_code(r["body_group"], vocab.BODY_GROUPS) for r in rows]),
         "phase": np.array([_code(r["phase"], PHASES) for r in rows]),
         "fault": np.array([{"fault": 1, "fix": 0}.get(r["frames_show"], -1) for r in rows]),
         "video": np.unique([r["video"] for r in rows], return_inverse=True)[1],
         "w": folds.row_weights(rows)}
    seen, pool = set(), []
    for r in every:  # each clip once, labelled or not
        i = names.get(r["skeleton"])
        if i is not None and i not in seen and m[i].any():
            seen.add(i)
            pool.append((i, r["group"]))
    extra = {"x": x[[i for i, _ in pool]], "mask": m[[i for i, _ in pool]], "group": np.array([g for _, g in pool])}
    pro = work / "pro.npz"
    if pro.exists():
        with np.load(pro) as z:
            if len(z["x"]):
                extra = {k: np.concatenate([extra[k], z[k]]) for k in extra}
    return rows, d, extra | {"dropped": dropped}


def _place(d: dict) -> np.ndarray:
    return d["sport"] * len(FAMILIES) + d["family"]


def fold_answers(rows: list[dict], d: dict, extra: dict, f: np.ndarray, k: int, cfg, dev, feats: np.ndarray,
                 rounds: int, log, use_words: bool = True, named: np.ndarray | None = None,
                 said: tuple[np.ndarray, list] | None = None) -> dict:
    """Every model's answers for fold k, and which one the held-back channels pick for each task."""
    groups = [r["group"] for r in rows]
    test, train = f == k, f != k
    vals = [folds.held_back(groups, train, salt=str(s)) for s in range(max(1, cfg.copies if cfg else 1))]
    val = vals[0]
    fit = train & ~val
    place, w, ti, vi = _place(d), d["w"], np.flatnonzero(test), np.flatnonzero(val)
    texts = [str(r.get("cue") or "") if use_words else "" for r in rows]
    words = simple.Words([t for t, a in zip(texts, train) if a])(texts)
    keys = [d["sport"], place]
    pick_keys = lambda a: [q[a] for q in keys]  # noqa: E731
    out: dict = {"test": ti, "answers": {}, "held": {}, "picked": {}}
    where = np.c_[simple.onehot(d["sport"], SIZES["sport"]), simple.onehot(d["family"], SIZES["family"])]
    about = np.c_[where, simple.onehot(d["body"], SIZES["body"]), simple.onehot(d["phase"], SIZES["phase"]), words]
    toward = None
    if said is not None:  # how far each clip sits in its fault's direction, against training clips of the same stroke
        toward = measures.directed(measures.usual(said[0], [place, d["sport"]], train), said[1])
        about = np.c_[about, measures.asked(said[1])]
    for task in ("sport", "body", "phase", "fault"):
        t0, y, n = time.time(), d[task], 2 if task == "fault" else SIZES[task]
        has = y >= 0
        a, v = fit & has, val & has
        if task == "sport":
            kt = lambda s: [np.zeros(int(s.sum()), int)]  # noqa: E731
        elif task == "fault":
            fk = [d["body"], place]
            kt = lambda s: [q[s] for q in fk]  # noqa: E731
        else:
            kt = pick_keys
        res = {"shares": simple.shares(kt(train & has), y[train & has], w[train & has], kt(test), n)}
        held = {"shares": simple.shares(kt(a), y[a], w[a], kt(v), n)}
        if task != "sport":
            blind = where if task != "fault" else about
            model, held["words"] = simple.tuned("linear", blind, y, w, a, v, n)
            res["words"] = model.predict(blind[test], n)
        moving = feats if task == "sport" else np.c_[feats, where if task != "fault" else about]
        if task == "fault" and named is not None:
            moving = np.c_[moving, named]
        if task == "fault" and toward is not None:
            moving = np.c_[moving, toward]
        for kind in ("linear", "trees"):
            model, held[kind] = simple.tuned(kind, moving, y, w, a, v, n, rounds)
            res[kind] = model.predict(moving[test], n)
        if task == "fault" and toward is not None:  # no training at all: positive means towards the fault
            lean = np.tanh(np.nan_to_num(measures.average(toward)) / 2)
            res["measured"] = (np.c_[1 - lean, 1 + lean] / 2)[test]
        out["answers"][task], out["held"][task] = res, held
        log(f"  fold {k} {task}: simple models done in {time.time() - t0:.0f} s")
    if cfg is not None:
        from coachyt import net  # torch is only needed here

        away = {groups[i] for i in ti}
        side = ~np.isin(extra["group"], sorted(away))
        copies, turned, spare = [], features.busy_right(d["x"], d["mask"]), extra["turned"]
        for c, vc in enumerate(vals):
            t0 = time.time()
            hid = {g for g, u in zip(groups, vc) if u}  # held-back channels stay out of the practice as well
            ok = side & ~np.isin(extra["group"], sorted(hid))
            start = net.practice(spare[ok], extra["mask"][ok], cfg, dev, 100 * k + c, log)
            use, everyone = train & ~vc, np.ones(len(rows), bool)
            told = words if toward is None else np.c_[words, np.nan_to_num(toward) / 2]
            data = d | {"x": turned, "words": told} | {f"log_{t}": np.log(simple.shares(
                pick_keys(use), d[t][use], w[use], pick_keys(everyone), SIZES[t])) for t in ("body", "phase")}
            hv, tv, ep = net.train(data, np.flatnonzero(use), np.flatnonzero(vc), ti, SIZES, start, cfg, dev,
                                   100 * k + c, log)
            copies.append((hv, tv))
            log(f"  fold {k} copy {c}: {time.time() - t0:.0f} s, best epochs {ep}")
        for task in out["answers"]:
            out["answers"][task]["network"] = np.mean([tv[task] for _, tv in copies], 0)
            has = d[task][vi] >= 0
            out["held"][task]["network"] = copies[0][0][task][has]
    for task, res in out["answers"].items():
        moving = [m for m in ("linear", "trees", "network") if m in res]
        res["blend"] = np.mean([res[m] for m in moving], 0)
        out["held"][task]["blend"] = np.mean([out["held"][task][m] for m in moving], 0)
        v = val & (d[task] >= 0)
        loss = {m: float(np.average(simple.log_loss_rows(p, d[task][v]), weights=w[v]))
                for m, p in out["held"][task].items()}
        out["picked"][task] = {"moving": min([*moving, "blend"], key=loss.get),
                               "simple": min(("linear", "trees"), key=loss.get),
                               "blind": min([m for m in ("shares", "words") if m in res], key=loss.get)}
    del out["held"]
    return out


def gather(parts: list[dict], n_rows: int, log=print) -> tuple[dict, dict]:
    """Put the folds back together: every row scored once, by a model that never saw its channel."""
    p: dict = {}
    for task in parts[0]["answers"]:
        p[task] = {}
        for name in [*parts[0]["answers"][task], "pick", "simple", "blind"]:
            blank = None
            for part in parts:
                src = part["picked"][task][{"pick": "moving"}.get(name, name)] if name in ("pick", "simple", "blind") \
                    else name
                q = part["answers"][task][src]
                blank = np.full((n_rows, q.shape[1]), np.nan) if blank is None else blank
                blank[part["test"]] = q
            p[task][name] = blank
    return p, {t: [part["picked"][t] for part in parts] for t in parts[0]["answers"]}


def _multi(p: dict, y: np.ndarray, use: np.ndarray, groups: np.ndarray, ref: str, times: int) -> dict:
    boot = score.Resample(groups[use], times)
    right = {m: (q[use].argmax(1) == y[use]).astype(float) for m, q in p.items()}
    three = {m: (np.argsort(-q[use], 1)[:, :3] == y[use][:, None]).any(1).mean() for m, q in p.items()}
    out = {"rows": int(use.sum()), "channels": len(np.unique(groups[use])),
           "common": round(float(np.bincount(y[use]).max() / use.sum()), 4),
           "models": {m: {"top1": round(float(r.mean()), 4), "top3": round(float(three[m]), 4),
                          "log_loss": round(float(simple.log_loss_rows(p[m][use], y[use]).mean()), 4)}
                      for m, r in right.items()}}
    diff = right["pick"] - right[ref]
    return out | {"top1": out["models"]["pick"]["top1"], "gain": round(float(diff.mean()), 4),
                  "gain_range": boot.range(lambda i: diff[i].mean())}


def _fault(p: dict, y: np.ndarray, use: np.ndarray, groups: np.ndarray, times: int) -> dict:
    out = {"rows": int(use.sum()), "faults": int(y[use].sum()), "channels": len(np.unique(groups[use]))}
    if out["faults"] < 5 or out["rows"] - out["faults"] < 5:
        return out | {"auc": None}
    boot, t = score.Resample(groups[use], times), y[use]
    s = {m: q[use, 1] for m, q in p.items()}
    top, n = score.tenth_right(s["pick"], t)
    return out | {
        "models": {m: {"auc": round(score.auc(v, t), 4), "log_loss": round(float(
            simple.log_loss_rows(np.c_[1 - v, v], t).mean()), 4)} for m, v in s.items()},
        "auc": round(score.auc(s["pick"], t), 4), "auc_range": boot.range(lambda i: score.auc(s["pick"][i], t[i])),
        "gain": round(score.auc(s["pick"], t) - score.auc(s["blind"], t), 4),
        "gain_range": boot.range(lambda i: score.auc(s["pick"][i], t[i]) - score.auc(s["blind"][i], t[i])),
        "surest_tenth_right": round(top, 4), "surest_tenth_rows": n, "fault_share": round(float(t.mean()), 4)}


def _same_video(p: dict, y: np.ndarray, use: np.ndarray, rows: list[dict], times: int) -> dict:
    """One fault clip and one fix clip from the same video: how often does the fault clip score higher?

    Same coach, same camera, same day, so none of those can give the answer away. A coin flip is 0.5. Every video
    counts once, however many clips it has.
    """
    by: dict[str, tuple[list, list]] = {}
    for i in np.flatnonzero(use):
        by.setdefault(rows[i]["video"], ([], []))[y[i]].append(i)
    both = {v: (fix, fault) for v, (fix, fault) in by.items() if fix and fault}
    out: dict = {"videos": len(both), "pairs": sum(len(a) * len(b) for a, b in both.values())}
    if len(both) < 20:
        return out | {"models": None}
    boot = score.Resample(np.array([rows[a[0]]["group"] for a, _ in both.values()]), times)
    out["channels"], out["models"] = len(boot.members), {}
    for m, q in p.items():
        s = q[:, 1]
        won = np.array([np.mean([(s[j] > s[i]) + 0.5 * (s[j] == s[i]) for i in a for j in b])
                        for a, b in both.values()])
        out["models"][m] = {"right": round(float(won.mean()), 4), "range": boot.range(lambda i, w=won: w[i].mean())}
    return out


def scores(rows: list[dict], d: dict, p: dict, f: np.ndarray, times: int = 1000) -> dict:
    """Every score, for the pick and for each method. p[task][method] has one line per row, from its own fold."""
    groups = np.array([r["group"] for r in rows])
    one = np.array([r["on_screen"] in folds.SINGLE for r in rows])
    play = np.array([r["on_screen"] in folds.PLAYING for r in rows])
    learner = np.array([r["on_screen"] == "student" for r in rows])
    agreed = np.array([r.get("agreed") is True for r in rows])
    named, ff = d["sport"] != _code("other", SPORTS), one & (d["fault"] >= 0)
    out = {"sport": _multi(p["sport"], d["sport"], one & named, groups, "blind", times),
           "body": _multi(p["body"], d["body"], one, groups, "blind", times),
           "body_playing": _multi(p["body"], d["body"], play, groups, "blind", times),
           "phase": _multi(p["phase"], d["phase"], one, groups, "blind", times),
           "fault": _fault(p["fault"], d["fault"], ff, groups, times),
           "fault_learners": _fault(p["fault"], d["fault"], ff & learner, groups, times),
           "fault_playing": _fault(p["fault"], d["fault"], ff & play, groups, times),
           "fault_same_video": _same_video(p["fault"], d["fault"], ff, rows, times)}
    if "measured" in p["fault"]:  # only rows whose fault could be said in measurements; the rest sit at exactly 0.5
        said = ff & (np.abs(p["fault"]["measured"][:, 1] - 0.5) > 1e-6)
        out["fault_measured"] = _fault(p["fault"], d["fault"], said, groups, times)
        out["fault_measured_same_video"] = _same_video(p["fault"], d["fault"], said, rows, times)
    if agreed.sum() >= 100:
        out["body_agreed"] = _multi(p["body"], d["body"], one & agreed, groups, "blind", times)
        out["fault_agreed"] = _fault(p["fault"], d["fault"], ff & agreed, groups, times)
    out["by_sport"] = {s: {"body": _multi(p["body"], d["body"], u, groups, "blind", 200)["gain"],
                           "rows": int(u.sum()), "fault_auc": _fault(p["fault"], d["fault"], u & ff, groups, 50)["auc"]}
                       for i, s in enumerate(SPORTS) if (u := one & (d["sport"] == i)).sum() >= 100}
    # the right cue out of ten: how much more likely the movement makes each body part and phase
    kind = d["body"] * len(PHASES) + d["phase"]
    ten = {}
    for m in ("linear", "trees", "network", "blend", "pick"):
        if m not in p["body"]:
            continue
        a = np.log(np.clip(p["body"][m], 1e-6, 1)) - np.log(np.clip(p["body"]["shares"], 1e-6, 1))
        b = np.log(np.clip(p["phase"][m], 1e-6, 1)) - np.log(np.clip(p["phase"]["shares"], 1e-6, 1))
        hit = np.full(len(rows), np.nan)
        for k in np.unique(f):
            i = np.flatnonzero((f == k) & one)
            hit[i] = score.ten_cues((a[i][:, :, None] + b[i][:, None, :]).reshape(len(i), -1), kind[i], _place(d)[i],
                                    groups[i])
        ok = np.isfinite(hit)
        if ok.sum() < 30:
            ten[m] = {"hit": None, "rows": int(ok.sum()), "range": None}
            continue
        ten[m] = {"hit": round(float(hit[ok].mean()), 4), "rows": int(ok.sum()),
                  "range": score.Resample(groups[ok], times).range(lambda i, h=hit[ok]: h[i].mean())}
    out["ten_cues"] = ten["pick"] | {"models": ten}
    best = "network" if "network" in p["body"] else "blend"
    r = {m: (p["body"][m][one].argmax(1) == d["body"][one]).astype(float) for m in (best, "simple")}
    t, a, b = d["fault"][ff], p["fault"][best][ff, 1], p["fault"]["simple"][ff, 1]
    out["k1"] = {"body": {"gain": round(float((r[best] - r["simple"]).mean()), 4), "range": score.Resample(
        groups[one], times).range(lambda i: (r[best] - r["simple"])[i].mean())},
        "fault": {"gain": round(score.auc(a, t) - score.auc(b, t), 4), "range": score.Resample(
            groups[ff], times).range(lambda i: score.auc(a[i], t[i]) - score.auc(b[i], t[i]))}}
    return out


def test(root: Path, work: Path, cfg=None, device: str = "auto", k: int = 5, rounds: int = 200, shuffle: bool = False,
         times: int = 1000, log=print, use_words: bool = True, look_at_part: bool = False, tag: str = "",
         use_measures: bool = False) -> dict:
    """Run the frozen test. shuffle=True gives every clip someone else's movement: the gains must then vanish.

    use_words=False hides the cue sentence from every method. It was added after the first result, to see what the
    movement alone says about fault or fix, so its numbers are a lead to follow, never a passed bar.
    look_at_part=True gives the simple models the named part's own columns for the fault question.
    use_measures=True adds how far the clip sits in its fault's direction (see measures.py and ask.py).
    """
    t0 = time.time()
    rows, d, extra = prepare(root, work)
    if shuffle:
        perm = np.random.default_rng(3).permutation(len(rows))
        d["x"], d["mask"] = d["x"][perm], d["mask"][perm]
    feats = features.table(d["x"], d["mask"])
    named = np.stack([features.named_part(a, m, vocab.BODY_GROUPS[b]) for a, m, b in zip(d["x"], d["mask"], d["body"])]
                     ) if look_at_part else None
    said = None
    if use_measures:
        lines = {r["key"]: r["measures"] for r in files.read_jsonl(work / "measured.jsonl")}
        said = np.stack([measures.clip_table(a, m, r["advice_in_clip"]) for a, m, r in zip(d["x"], d["mask"], rows)]), [
            lines.get(r["key"], []) for r in rows]
        log(f"{sum(bool(v) for v in said[1])} rows whose fault can be said in measurements")
    f = folds.assign([r["group"] for r in rows], [bool(v) for v in d["fault"] == 1], k)
    dev = None
    if cfg is not None:
        from coachyt import net

        dev = net.device_of(device)
        extra["turned"] = features.busy_right(extra["x"], extra["mask"])
        log(f"network: {net.size_of(cfg, SIZES, 48)} weights on {dev}")
    log(f"{len(rows)} rows, {len(set(r['group'] for r in rows))} channels, fold sizes {np.bincount(f).tolist()}")
    parts = []
    for i in range(k):
        parts.append(fold_answers(rows, d, extra, f, i, cfg, dev, feats, rounds, log, use_words, named, said))
        log(f"fold {i} done at {time.time() - t0:.0f} s; picked {parts[-1]['picked']}")
    p, picked = gather(parts, len(rows))
    s = scores(rows, d, p, f, times)
    out = {"what": "coachyt first test on unseen channels", **files.PROVENANCE, "report_only": True,
           "shuffled_control": shuffle, "cue_words_used": use_words, "looked_at_part": look_at_part,
           "measures_used": use_measures, "rows": len(rows),
           "channels": len({r["group"] for r in rows}),
           "dropped": extra["dropped"], "unlabelled_pieces": len(extra["x"]), "scores": s, "picked": picked,
           "bars": score.BARS, "verdict": score.verdict(s), "seconds": round(time.time() - t0)}
    if cfg is not None:
        import dataclasses

        out["network"] = dataclasses.asdict(cfg) | {"device": str(dev)}
    name = ("shuffled" if shuffle else "results") + ("" if use_words else "_no_words") + (f"_{tag}" if tag else "")
    np.savez(work / f"{name}_answers.npz", fold=f, **{f"{t}_{m}": q.astype(np.float32) for t, v in p.items()
                                                       for m, q in v.items()})
    (work / f"{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def rescore(root: Path, work: Path, name: str = "results", times: int = 1000) -> dict:
    """Score saved answers again, for a question added later. Trains nothing."""
    rows, d, _ = prepare(root, work)
    with np.load(work / f"{name}_answers.npz") as z:
        f, p = z["fold"], {}
        for key in z.files:
            if key != "fold":
                task, model = key.split("_", 1)
                p.setdefault(task, {})[model] = z[key].astype(float)
    if len(f) != len(rows):
        raise ValueError("the labels changed since these answers were made; use the same fixed copy")
    return {"what": f"{name}, scored again", **files.PROVENANCE, "report_only": True,
            "scores": scores(rows, d, p, f, times)}
