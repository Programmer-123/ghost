"""Target practice: each block's own target, how many drives hit it, where the rest went, what differed. Owner: aryan.

Only when session.yaml has `targets:` (services/targetmode). For each block of the session:

1. shotq labels the block's drives against the block's target, in its own process (python -m shotq label
   --rule wall), on a copy of session.yaml whose `target:` is the block's and a hit table holding only that block
   (both in a temporary folder; shotq writes into <out>/shotq/blocks/). shotq is never imported here.
2. targetmode.zone reads those labels: in the zone (height and aim pass), a miss (either fails, and which way),
   too close to call (unsure, never counted in), or no front-wall point. A box of another size than shotq's is
   judged by shotq's own arithmetic from its margins and uncertainties (targetmode/zone.py).
3. targetmode.stats compares the in-zone drives with the misses on body measures with shotq contrast's
   statistics (copied, with the reason, in targetmode/stats.py). Below its minimum, the page says "not enough
   drives to tell" and gives the minimum; page 2 shows the largest untested gaps, said to be untested.

Every number goes into the ledger (tp.*) with its label: the target's numbers are ASSUMED (set by the player,
not measured), the counts are COUNTs with the label of what they count, the body numbers MEASURED (or MOCK).
The sentences that read the numbers for the player are Ghost's coaching text, tagged so on the page.

With shot types (a targets: entry naming a shot, a front-wall box and/or a floor landing zone), run_blocks runs
shotq the same way, with bounces.json for a block that has a floor zone, and report/shotpractice.py judges and
says the blocks instead (add, page1, page2 and css below hand over to it). A session with no shot entries goes
through this module exactly as before.
"""

from __future__ import annotations

import html
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from targetmode import stats, zone
from targetmode.targets import (FROM_SESSION, OUT_LINE_M, SERVICE_LINE_M, TIN_M, WALL_WIDTH_M, BlockTarget, Plan,
                                ShotTarget)

from report.ledger import Ledger, finite
from report.outcome import worst

SERVICES = Path(__file__).resolve().parents[1]
SHOTQ_TIMEOUT_S = 600
BEST_MIN = 5  # drives with a front-wall point before a block can be named the most reliable
COACH_TAG = "Ghost's coaching text"
YOU, GHOST = "#FF8A3D", "#5BE7F0"
e = html.escape


@dataclass
class BlockRun:
    """What shotq gave for one block: its labels.json, or why there are none."""
    block: str
    target: BlockTarget | None
    labels: dict[str, Any] | None = None
    why: str = ""
    hit_ids: list[str] = field(default_factory=list)  # this player's drives in the block, in hit order
    shot: ShotTarget | None = None  # with shot types: the block's shot and target parts
    shots: bool = False  # the session's targets: has shot entries (report/shotpractice.py says the blocks)
    floor_why: str = ""  # why the block's floor zone could not be scored (bounces.json unusable for it)


def is_shots(runs: list[BlockRun] | None) -> bool:
    """True when the session's targets: has shot entries."""
    return bool(runs) and any(r.shots for r in runs or [])


def blocks_in(rows: list[dict[str, Any]]) -> list[str]:
    """The player's drive blocks in the order they were played."""
    return list(dict.fromkeys(str(r.get("block")) for r in rows if (r.get("event") or "drive") == "drive"))


def shown_name(block: str) -> str:
    """A block's name as the page shows it: a name with no letter would read as a number, so it gets a prefix."""
    return block if any(c.isalpha() for c in block) else f"block-{block}"


def _safe(block: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in block) or "block"


def _shotq(argv: list[str]) -> tuple[int, str]:
    try:
        done = subprocess.run([sys.executable, "-m", "shotq", *argv], cwd=SERVICES, capture_output=True, text=True,
                              timeout=SHOTQ_TIMEOUT_S, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 2, f"could not run shotq ({exc})"
    last = [ln for ln in (done.stdout + "\n" + done.stderr).splitlines() if ln.strip()]
    return done.returncode, (last[-1].strip() if last else "")


def _read(path: Path) -> dict[str, Any] | None:
    import json

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def run_blocks(raw: Path, hits: Path, out: Path, plan: Plan, rows: list[dict[str, Any]], session_raw: dict[str, Any],
               wall_hand_clicked: bool = False, bounces: Path | None = None) -> list[BlockRun]:
    """shotq label for each block against its own target, into out/<n>-<block>/ (module doc, step 1). With shot
    types, a block with a floor zone also gets --bounces (when bounces.json was found), and a block with no
    front-wall box is labelled against the session's target or shotq's default (its wall part is not judged)."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import yaml

    runs: list[BlockRun] = []
    table = pq.read_table(hits)
    for k, b in enumerate(blocks_in(rows), start=1):
        ids = [str(r["hit_id"]) for r in rows if str(r.get("block")) == b and (r.get("event") or "drive") == "drive"]
        t = plan.for_block(b)
        st = plan.shot_for(b) if plan.has_shots else None
        run = BlockRun(b, t, hit_ids=ids, shot=st, shots=plan.has_shots)
        runs.append(run)
        if t is None and st is None:
            run.why = "it has no targets: entry and session.yaml has no target:, so there is nothing to judge it by"
            continue
        use_bounces = bounces if st is not None and st.floor is not None else None
        dest = out / f"{k:02d}-{_safe(b)}"
        old = _read(dest / "labels.json") if (dest / "labels.json").is_file() else None
        if (old is not None and (dest / "labels.json").stat().st_mtime >= hits.stat().st_mtime
                and (t is None or _same_target(old, t)) and _same_bounces(old, use_bounces)):
            run.labels = old
            continue
        if dest.exists():
            shutil.rmtree(dest)  # our own earlier run, for an older table or another target
        with tempfile.TemporaryDirectory(prefix="ghost-target-") as tmp:
            sess_dir, hits_dir = Path(tmp) / "session", Path(tmp) / "hits"
            sess_dir.mkdir()
            hits_dir.mkdir()
            info = {k2: v for k2, v in session_raw.items() if k2 != "targets"}
            if t is not None:
                info["target"] = {"from_forehand_wall_m": t.x_m, "height_m": t.y_m}
            (sess_dir / "session.yaml").write_text(yaml.safe_dump(info, sort_keys=False), encoding="utf-8")
            if (raw / "pilot_eye.yaml").is_file():
                shutil.copy2(raw / "pilot_eye.yaml", sess_dir / "pilot_eye.yaml")
            pq.write_table(table.filter(pc.equal(table["block"], b)), hits_dir / "hits.parquet")
            if (hits.parent / "summary.json").is_file():
                shutil.copy2(hits.parent / "summary.json", hits_dir / "summary.json")
            argv = ["label", "--session", str(sess_dir), "--hits", str(hits_dir / "hits.parquet"), "--out", str(dest),
                    "--rule", "wall"] + (["--wall-hand-clicked"] if wall_hand_clicked else [])
            code, last = _shotq(argv + (["--bounces", str(use_bounces)] if use_bounces is not None else []))
            if use_bounces is not None and not (dest / "labels.json").is_file():
                run.floor_why = (f"shotq could not use bounces.json for this block "
                                 f"({last.removeprefix('shotq: ') or 'no message'})")
                code, last = _shotq(argv)  # the front-wall box can still be judged
        run.labels = _read(dest / "labels.json")
        if run.labels is None:
            run.why = f"shotq stopped (exit {code}): {last.removeprefix('shotq: ') or 'no message'}"
    return runs


def _same_bounces(labels: dict[str, Any], bounces: Path | None) -> bool:
    used = (labels.get("inputs") or {}).get("bounces")
    return (used or None) == (None if bounces is None else str(bounces))


def _same_target(labels: dict[str, Any], t: BlockTarget) -> bool:
    try:
        zone.check_target(labels, t)
    except zone.ZoneError:
        return False
    return True


# ---- the numbers --------------------------------------------------------------------------------------------

def _body(rows: list[dict[str, Any]], hit_id: str) -> dict[str, float | None]:
    r = next((x for x in rows if str(x.get("hit_id")) == hit_id), {})
    return {m: finite(r.get(m)) for m in stats.MEASURES if m in r}


def merged_labels(runs: list[BlockRun], judged: dict[str, list[zone.Judged]]) -> dict[str, Any] | None:
    """One labels.json-shaped record for the whole session, each drive judged against its own block's box, so the
    page's session-wide zone count and best/worst drives agree with the blocks. Components are targetmode.zone's."""
    have = [r for r in runs if r.labels is not None and r.target is not None]
    if not have:
        return None
    first = have[0].labels or {}
    shots, counts = [], {"good": 0, "bad": 0, "uncertain": 0, "unlabelled": 0}
    word = {zone.IN: "good", zone.MISS: "bad", zone.UNSURE: "uncertain", zone.NO_WALL: "unlabelled"}
    for r in have:
        by_id = {j.hit_id: j for j in judged[r.block]}
        rule = (r.labels or {}).get("rule") or {}
        for s in (r.labels or {}).get("shots") or []:
            j = by_id.get(str(s.get("hit_id")))
            if j is None:
                continue
            comps = zone.components(s, r.target, rule) if r.target else {}
            cs = [dict(v, name=k) for k, v in comps.items()]
            score = (min(float(comps["height"]["margin_m"]) / r.target.half_height_m,
                         float(comps["aim"]["margin_m"]) / r.target.half_width_m) if comps else None)
            shots.append(dict(s, components=cs, label=word[j.zone], score=score))
            counts[word[j.zone]] += 1
    rule = dict(first.get("rule") or {})
    rule["rule_id"] = f"{rule.get('rule_id')}+targets-per-block"
    return {"session": first.get("session"), "mock": first.get("mock"), "label": first.get("label"), "rule": rule,
            "target": None, "labels_how": first.get("labels_how"), "counts": counts, "shots": shots,
            "merged_from_blocks": [r.block for r in have]}


def add(L: Ledger, runs: list[BlockRun], rows: list[dict[str, Any]], mock: bool, seed: int = 0,
        coverage: Any = None, bounces_given: bool = False) -> dict[str, Any]:
    """Every block's numbers into the ledger (tp.*) and what the page needs to say them. With shot types,
    report/shotpractice.py does it (coverage: targetmode.coverage's Coverage for the session's camera spot)."""
    if is_shots(runs):
        from report import shotpractice

        return shotpractice.add(L, runs, rows, mock, coverage, bounces_given, seed=seed)
    tl = "ASSUMED (MOCK)" if mock else "ASSUMED"
    dl = L.data_label()
    blocks: list[dict[str, Any]] = []
    judged_all: dict[str, list[zone.Judged]] = {}
    L.count("tp.min", stats.MIN_PER_GROUP, "drives in the zone and misses each, with the measure, before the test "
            "runs (shotq contrast's MIN_PER_GROUP, copied in targetmode.stats)", unit="n")
    for k, run in enumerate(runs, start=1):
        p = f"tp.{k}"
        b: dict[str, Any] = {"key": p, "block": run.block, "name": shown_name(run.block), "drives": len(run.hit_ids)}
        blocks.append(b)
        L.count(f"{p}.drives", len(run.hit_ids), f"drives in block {run.block}", unit="n")
        t = run.target
        if t is not None:
            src = (f"session.yaml targets: {run.block}" if t.source != FROM_SESSION else "session.yaml target "
                   "(the block has no targets: entry)")
            L.add(f"{p}.x", t.x_m, "m", tl, src + ": from_forehand_wall_m")
            L.add(f"{p}.y", t.y_m, "m", tl, src + ": height_m")
            L.add(f"{p}.hw", t.half_width_m, "m", tl, src + ": half_width_m (default: shotq's aim tolerance)")
            L.add(f"{p}.hh", t.half_height_m, "m", tl, src + ": half_height_m (default: shotq's height tolerance)")
            b.update(target=t, from_session=t.source == FROM_SESSION, standard=t.standard_box)
        if t is None or run.labels is None:
            b["why"] = run.why
            judged_all[run.block] = []
            continue
        js = zone.judge_block(run.labels, t, run.hit_ids)
        judged_all[run.block] = js
        n = zone.tally(js)
        lab = "MOCK" if mock else worst(j.wall_label for j in js if j.zone != zone.NO_WALL)
        how = f"shotq labels (rule {(run.labels.get('rule') or {}).get('rule_id')}) judged by targetmode.zone"
        for key, v, what in (("in", n["in"], "in the zone"), ("of", n["with_wall"], "with a front-wall point"),
                             ("unsure", n["unsure"], "too close to call"), ("miss", n["miss"], "misses"),
                             ("no_wall", n["no_wall"], "with no front-wall point")):
            L.add(f"{p}.{key}", v, "n", "COUNT", f"block {run.block} drives {what} ({how})", of_label=lab)
        for way, v in n["ways"].items():
            L.add(f"{p}.way.{way}", v, "n", "COUNT", f"block {run.block} misses {zone.DIRECTION_WORDS[way]}",
                  of_label=lab)
        b.update(ok=n["with_wall"] > 0, tally=n, label=lab,
                 points=[(j.wall_x_m, j.wall_y_m, j.zone) for j in js if j.zone != zone.NO_WALL])
        if not n["with_wall"]:
            whys = [j.why for j in js if j.why]
            b["why"] = "no drive in this block has a front-wall point" + (f" ({whys[0]})" if whys else "")
            continue
        drv = [stats.Drive(j.hit_id, j.zone == zone.IN, _body(rows, j.hit_id)) for j in js
               if j.zone in (zone.IN, zone.MISS)]
        res = stats.contrast(drv, seed=seed)
        b["test"] = res
        L.add(f"{p}.test_in", res["n_in"], "n", "COUNT", f"block {run.block}: in-zone drives in the test")
        L.add(f"{p}.test_miss", res["n_miss"], "n", "COUNT", f"block {run.block}: missed drives in the test")
        L.add(f"{p}.tested", res["measures_tested"], "n", "COUNT", f"block {run.block}: body measures tested")
        b["separates"] = [_add_measure(L, f"{p}.sep", r, dl, run.block, "mean", "tested: separates")
                          for r in stats.separating(res)[:2]]
        b["leads"] = [_add_measure(L, f"{p}.lead", r, dl, run.block, "median", "untested gap")
                      for r in stats.leads(res, k=1)]
    out = {"blocks": blocks, "best": _best(L, blocks), "judged": judged_all}
    out["labels"] = merged_labels(runs, judged_all)
    return out


def _add_measure(L: Ledger, p: str, r: dict[str, Any], dl: str, block: str, kind: str, what: str) -> dict[str, Any]:
    m = r["measure"]
    words, unit, factor = stats.WORDS.get(m, (m.replace("_", " "), "", 1.0))
    a, b = (r["mean_in"], r["mean_miss"]) if kind == "mean" else (r["median_in"], r["median_miss"])
    L.add(f"{p}.{m}.in", a * factor, unit or "n", dl, f"block {block}: {kind} of {m} over in-zone drives ({what})")
    L.add(f"{p}.{m}.miss", b * factor, unit or "n", dl, f"block {block}: {kind} of {m} over misses ({what})")
    L.add(f"{p}.{m}.n_in", r["n_in"], "n", "COUNT", f"block {block}: in-zone drives with {m}")
    L.add(f"{p}.{m}.n_miss", r["n_miss"], "n", "COUNT", f"block {block}: misses with {m}")
    return {"measure": m, "words": words, "key": f"{p}.{m}", "higher": a > b}


def _best(L: Ledger, blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """Which target they hit most reliably: the highest share in the zone among blocks with BEST_MIN drives with a
    front-wall point; and whether the gap to the next is bigger than chance (Fisher's exact test, two-sided)."""
    ok = [b for b in blocks if b.get("ok") and b["tally"]["with_wall"] >= BEST_MIN]
    if len(blocks) < 2:
        return {"why": "one block"}
    if len(ok) < 2:
        L.count("tp.best_min", BEST_MIN, "drives with a front-wall point a block needs to be compared", unit="n")
        return {"why": "fewer than two blocks have enough drives with a front-wall point to compare"}
    rate = lambda b: b["tally"]["in"] / b["tally"]["with_wall"]  # noqa: E731
    order = sorted(ok, key=lambda b: (-rate(b), b["block"]))
    top, nxt = order[0], order[1]
    if rate(top) == rate(nxt):
        return {"tie": [top["key"], nxt["key"]], "names": [top["name"], nxt["name"]]}
    from scipy.stats import fisher_exact

    t, s = top["tally"], nxt["tally"]
    p = float(fisher_exact([[t["in"], t["with_wall"] - t["in"]], [s["in"], s["with_wall"] - s["in"]]])[1])
    boxes_differ = top["target"].as_yaml()["half_width_m"] * top["target"].as_yaml()["half_height_m"] != \
        nxt["target"].as_yaml()["half_width_m"] * nxt["target"].as_yaml()["half_height_m"]
    return {"top": top["key"], "next": nxt["key"], "top_name": top["name"], "next_name": nxt["name"],
            "beats_chance": p < stats.ALPHA, "boxes_differ": boxes_differ, "p_fisher": p}


# ---- the page -----------------------------------------------------------------------------------------------

def _num(N: dict[str, dict[str, Any]], key: str) -> str:
    return f'<span class="num">{e(N[key]["shown"])}</span>' if key in N else '<span class="soft">not measured</span>'


def _tag(label: str) -> str:
    cls = "t-" + label.replace(" (", "-").replace(")", "")
    return f'<span class="tag {cls}">[ {e(label)} ]</span>'


def _ways(b: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    parts = [f"{_num(N, b['key'] + '.way.' + w)} {e(zone.DIRECTION_WORDS[w])}" for w in b["tally"]["ways"]]
    if not parts:
        return ""
    return "Misses went " + (", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]) + "."


def wall_svg(b: dict[str, Any], hand: str = "right") -> str:
    """A small front wall: the target box in cyan, a dot per drive at its wall point (orange; hollow when too close
    to call). Seen as the player faces the front wall; only the forehand half unless a drive went past it."""
    t: BlockTarget = b["target"]
    pts = b.get("points") or []
    xs = [x for x, _, _ in pts if x is not None]
    span = min(WALL_WIDTH_M, max([WALL_WIDTH_M / 2] + [x + 0.3 for x in xs]))
    s = 22.0  # px per metre
    W, H = span * s, OUT_LINE_M * s
    right = hand != "left"
    X = (lambda x: W - x * s) if right else (lambda x: x * s)
    Y = lambda y: H - y * s  # noqa: E731
    left_edge = min(X(t.x_m - t.half_width_m), X(t.x_m + t.half_width_m))
    box_w = 2 * t.half_width_m * s
    out = [f'<svg class="tpwall" viewBox="-1 -1 {W + 2:.1f} {H + 2:.1f}" role="img" aria-label="Front wall: the '
           'target box and where each drive hit it">',
           f'<rect x="0" y="0" width="{W:.1f}" height="{H:.1f}" fill="none" stroke="#3a3a3a" stroke-width="0.8"/>',
           f'<rect x="0" y="{Y(TIN_M):.1f}" width="{W:.1f}" height="{TIN_M * s:.1f}" fill="#1c1c1c"/>',
           f'<line x1="0" x2="{W:.1f}" y1="{Y(SERVICE_LINE_M):.1f}" y2="{Y(SERVICE_LINE_M):.1f}" stroke="#555" '
           'stroke-width="0.6"/>',
           f'<rect x="{max(left_edge, 0):.1f}" y="{Y(t.top_m):.1f}" width="{box_w:.1f}" '
           f'height="{(t.top_m - t.bottom_m) * s:.1f}" fill="{GHOST}" fill-opacity="0.12" stroke="{GHOST}" '
           'stroke-width="1"/>',
           f'<g stroke="#fff" stroke-width="0.6"><line x1="{X(t.x_m) - 3:.1f}" x2="{X(t.x_m) + 3:.1f}" '
           f'y1="{Y(t.y_m):.1f}" y2="{Y(t.y_m):.1f}"/><line x1="{X(t.x_m):.1f}" x2="{X(t.x_m):.1f}" '
           f'y1="{Y(t.y_m) - 3:.1f}" y2="{Y(t.y_m) + 3:.1f}"/></g>']
    for x, y, z in pts:
        if x is None or y is None:
            continue
        fill = "none" if z == zone.UNSURE else YOU
        out.append(f'<circle cx="{X(min(x, span)):.1f}" cy="{Y(min(y, OUT_LINE_M)):.1f}" r="2.1" fill="{fill}" '
                   f'stroke="{YOU}" stroke-width="0.8"/>')
    out.append("</svg>")
    return "".join(out)


def _target_words(b: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    p = b["key"]
    own = "the session&rsquo;s target, " if b.get("from_session") else ""
    return (f"{own}{_num(N, p + '.x')} from the side wall, {_num(N, p + '.y')} high {_tag(N[p + '.x']['label'])}")


def insight(b: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    """One sentence on what the in-zone drives did differently (Ghost's coaching text, from the numbers)."""
    p = b["key"]
    res = b.get("test") or {}
    if b.get("separates"):
        s = b["separates"][0]
        more = "more" if s["higher"] else "less"
        return (f"Your in-zone drives had {more} {e(s['words'])}: {_num(N, s['key'] + '.in')} against "
                f"{_num(N, s['key'] + '.miss')} on your misses {_tag(N[s['key'] + '.in']['label'])}. The test says "
                "this is more than chance in this block: a lead to try, not a proven cause.")
    if res.get("status") == "ok":
        return (f"No body measure clearly separates your in-zone drives from your misses here "
                f"({_num(N, p + '.tested')} tested on {_num(N, p + '.test_in')} and {_num(N, p + '.test_miss')}): "
                "the difference is small, or in something Ghost doesn&rsquo;t measure yet.")
    return (f"Not enough drives to tell what your in-zone drives did differently: the test needs at least "
            f"{_num(N, 'tp.min')} in the zone and {_num(N, 'tp.min')} misses; this block had "
            f"{_num(N, p + '.test_in')} and {_num(N, p + '.test_miss')}.")


def page1(rep: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    tp = rep["practice"]
    if tp.get("shots"):
        from report import shotpractice

        return shotpractice.page1(rep, N)
    hand = rep.get("hand") or "right"
    out = ['<section class="tp"><h2>Target practice <span class="tpkey"><span class="k-zone">cyan box: your target '
           'zone</span> <span class="k-dot">dot: a drive</span> <span class="k-hollow">hollow: too close to call'
           '</span></span></h2>']
    for b in tp["blocks"]:
        p = b["key"]
        out.append('<div class="tpb">')
        if b.get("ok"):
            out.append(f"<figure>{wall_svg(b, hand)}</figure>")
        tw = f' <span class="soft">&middot; target {_target_words(b, N)}</span>' if "target" in b else ""
        out.append(f'<div><h3>Block {e(b["name"])}{tw}</h3>')
        if not b.get("ok"):
            out.append(f"<p>Not judged: {e(b.get('why', ''))}.</p></div></div>")
            continue
        out.append(f'<p class="tpbig"><span class="num">{N[p + ".in"]["shown"]}</span> of {_num(N, p + ".of")} in '
                   f'the zone {_tag(b["label"])}</p>')
        extra = []
        if b["tally"]["unsure"]:
            extra.append(f"{_num(N, p + '.unsure')} too close to call.")
        if b["tally"]["no_wall"]:
            extra.append(f"{_num(N, p + '.no_wall')} with no front-wall point.")
        out.append(f"<p>{_ways(b, N)} {' '.join(extra)}</p>")
        out.append(f'<p class="tpins">{insight(b, N)} <span class="tag">[ {e(COACH_TAG)} ]</span></p>')
        out.append("</div></div>")
    best = tp.get("best") or {}
    if best.get("top"):
        t, n = best["top"], best["next"]
        chance = ("bigger than chance would usually make" if best["beats_chance"] else
                  "small enough to be chance with this many drives")
        boxes = " The boxes differ in size, so this compares the targets as much as you." if best["boxes_differ"] \
            else ""
        out.append(f'<p class="tpbest"><strong>Most reliable: {e(best["top_name"])}</strong>, '
                   f'{_num(N, t + ".in")} of {_num(N, t + ".of")}, against {_num(N, n + ".in")} of '
                   f'{_num(N, n + ".of")} for {e(best["next_name"])}. The gap is {chance}.{boxes} '
                   f'<span class="tag">[ {e(COACH_TAG)} ]</span></p>')
    elif best.get("tie"):
        out.append(f'<p class="tpbest">You hit {e(best["names"][0])} and {e(best["names"][1])} equally often.</p>')
    elif best.get("why") and best["why"] != "one block":
        out.append(f'<p class="tpbest soft">No most reliable target yet: {e(best["why"])} (at least '
                   f'{_num(N, "tp.best_min")} each).</p>')
    out.append("</section>")
    return "\n".join(out)


def page2(rep: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    tp = rep["practice"]
    if tp.get("shots"):
        from report import shotpractice

        return shotpractice.page2(rep, N)
    out = ['<section class="tp2"><h2>Target practice: the detail</h2><ul class="rows">']
    for b in tp["blocks"]:
        p = b["key"]
        head = f"<strong>{e(b['name'])}</strong> ({_num(N, p + '.drives')} drives)"
        if "target" not in b:
            out.append(f"<li>{head}: {e(b.get('why', ''))}.</li>")
            continue
        box = (f"zone {_num(N, p + '.hw')} either side, {_num(N, p + '.hh')} above and below"
               + (" (shotq&rsquo;s standard box; shotq&rsquo;s verdicts as they are)" if b.get("standard") else
                  " (a box of its own: shotq&rsquo;s margins and uncertainties, judged again for this box)"))
        if not b.get("ok"):
            out.append(f"<li>{head}: target {_target_words(b, N)}, {box}. Not judged: {e(b.get('why', ''))}.</li>")
            continue
        line = (f"<li>{head}: {box}. In the test: {_num(N, p + '.test_in')} in the "
                f"zone against {_num(N, p + '.test_miss')} misses, {_num(N, p + '.tested')} measures tested.")
        for ld in b.get("leads") or []:
            k = ld["key"]
            line += (f" Untested gap: {e(ld['words'])} {_num(N, k + '.in')} in the zone "
                     f"<span class=\"n\">({_num(N, k + '.n_in')})</span> against {_num(N, k + '.miss')} on misses "
                     f"<span class=\"n\">({_num(N, k + '.n_miss')})</span>, medians; could be chance.")
        out.append(line + "</li>")
    out.append('</ul><p class="soft">In the zone: shotq&rsquo;s height and aim on the front wall both pass. Too close '
               "to call (could flip within its own uncertainty) is never counted in. The test is shotq "
               "contrast&rsquo;s, on each block&rsquo;s in-zone drives against its misses.</p></section>")
    return "\n".join(out)


CSS = """
.tp .tpb{display:grid;grid-template-columns:19mm 1fr;gap:4mm;align-items:start;border-top:1px solid #1f1f1f;
  padding:1.6mm 0}
.tp .tpb > div{min-width:0}.tp .tpb:only-child,.tp .tpb > div:only-child{grid-column:1 / -1}
.tp h3{font-weight:300;font-size:10.5pt;margin:0;color:#fff}.tp h3 .soft{font-size:8.4pt}.tp p{margin:.4mm 0}
.tp figure{margin:0}.tp .tpwall{width:19mm;height:auto;background:#000}
.tpbig{font-weight:200;font-size:12pt}.tpbig .num{color:#FF8A3D;font-size:15pt}
.tpins{font-size:8.6pt}.tpbest{border-top:1px solid #1f1f1f;padding-top:1.4mm}
.tpkey{font-family:'Sora',system-ui,sans-serif;text-transform:none;letter-spacing:0;font-size:7pt;
  margin-left:4mm}.tpkey span{margin-right:3mm}.k-zone{color:#5BE7F0}.k-dot,.k-hollow{color:#FF8A3D}
"""


def css(tp: dict[str, Any]) -> str:
    """The page's Target practice styles: CSS, and the shot types' own when the session has them."""
    if tp.get("shots"):
        from report import shotpractice

        return CSS + shotpractice.CSS
    return CSS


__all__ = ["BlockRun", "CSS", "add", "blocks_in", "css", "is_shots", "merged_labels", "page1", "page2", "run_blocks",
           "wall_svg"]
