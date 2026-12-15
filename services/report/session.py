"""One command from a measured session folder to the report: python -m report session. Owner: aryan.

    python -m report session <processed session folder> --player P07 [--consent <record.json>] [--out <dir>]
        [--raw <raw session folder>] [--bounces <bounces.json>] [--wall-hand-clicked] [--owner P00,...]
        [--player-id player1] [--fix-on worst|all|block:<name>] [--coach-run <run.json>] [--no-skeleton] [--no-shotq]
        [--previous <last report's report.json> --cue-from <hit_id> [--usual-from <hit_id>]] [--video <clip>]

What it does, in order, and nothing else:
1. Consent: a report about anyone but the owner (P00, or the codes in --owner) needs --consent, a small JSON
   record (consent.py, docs/frontier/REPORT.md). Refused without one.
2. Checks the folder: hits.parquet (measure.build), enough clean drives for the fix finder, and skeletons in
   swings/ (measure.build with pose). A missing one stops it with one sentence saying what to do next.
3. Runs shotq label and contrast (python -m shotq, in its own process) when their files are missing and the
   raw session folder with session.yaml is there. shotq writes into <out>/shotq/, never into the session folder.
4. Builds the report as `python -m report build` does and prints a checklist: what ran, what was skipped and why,
   and where report.html is.
5. With --previous: adds "Last time's fix, tested" (report/retest.py): last report's PREDICTED gain against the
   change measured between the drives as usual and the drives from --cue-from on, judged by the coach's retest
   rule. It refuses a previous report for another player code, or MOCK against real. When the gain was measured,
   it writes one teach-episode-v1 record (retest_episode.jsonl) into --out, but only for an owner code or a
   consent record with the research tier.

It never runs measure.build, the pipeline, bounce or mapclick, and writes nothing into the session folder or the
raw folder: everything goes under --out (default data/processed/reports/<session>-<player>).
"""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from datetime import datetime, timezone

from coach.hit_table import LEFT_OUT
from report import consent as cs
from report import inputs, outcome, page, practice
from report import retest as rt
from report.ledger import Ledger
from report.build import FIX_MIN_HITS, BuildError, build, drives
from targetmode import coverage as tm_coverage
from targetmode.targets import PART_WORDS, Plan, TargetError
from targetmode.targets import plan as tm_plan

SERVICES = Path(__file__).resolve().parents[1]
REPO = SERVICES.parent
SHOTQ_TIMEOUT_S = 600
REPORTS = REPO / "data" / "processed" / "reports"
BOUNCE_OUT = REPO / "data" / "processed" / "frontier" / "bounce"
CODE = re.compile(r"^P\d{2,3}$")


class Stop(ValueError):
    """A needed input is missing: one sentence saying what to do next. Exit code 2."""


@dataclass
class Checklist:
    lines: list[tuple[str, str, str]] = field(default_factory=list)  # (status, step, detail)

    def add(self, status: str, step: str, detail: str) -> None:
        self.lines.append((status, step, detail))

    def text(self) -> str:
        w = max((len(s) for s, _, _ in self.lines), default=0)
        return "\n".join(f"  [{s}]{' ' * (w - len(s))} {step}: {detail}" for s, step, detail in self.lines)


def _inside(p: Path, folder: Path) -> bool:
    a, b = p.expanduser().resolve(), folder.expanduser().resolve()
    return a == b or b in a.parents


def _swing_files(folder: Path) -> set[str]:
    d = folder / "swings"
    return {p.stem for p in d.glob("*.json")} if d.is_dir() else set()


def _shotq(argv: list[str]) -> tuple[int, str]:
    """Run python -m shotq argv in its own process (shotq is never imported outside its package): (exit code, its
    last line of output)."""
    try:
        done = subprocess.run([sys.executable, "-m", "shotq", *argv], cwd=SERVICES, capture_output=True, text=True,
                              timeout=SHOTQ_TIMEOUT_S, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 2, f"could not run shotq ({exc})"
    last = [ln for ln in (done.stdout + "\n" + done.stderr).splitlines() if ln.strip()]
    return done.returncode, (last[-1].strip() if last else "")


def run_shotq(raw: Path, hits: Path, out: Path, bounces: Path | None, wall_hand_clicked: bool,
              have: set[str], ck: Checklist) -> None:
    """shotq label and contrast into out (each only when no file newer than the hit table is there), by shotq's
    command line. A file older than hits.parquet was made before a rebuild, so shotq runs again over it."""
    for command, name in (("label", "labels.json"), ("contrast", "contrast.json")):
        if command in have:
            ck.add("found", f"shotq {command}", "already in the session folder, not run again")
            continue
        if (out / name).is_file() and (out / name).stat().st_mtime >= hits.stat().st_mtime:
            ck.add("found", f"shotq {command}", f"{out / name} from an earlier run, not run again")
            continue
        argv = [command, "--session", str(raw), "--hits", str(hits), "--out", str(out)]
        if bounces is not None:
            argv += ["--bounces", str(bounces)]
        if wall_hand_clicked:
            argv.append("--wall-hand-clicked")
        code, last = _shotq(argv)
        last = last.removeprefix(f"shotq {command}: ").removeprefix("shotq: ")
        if code == 0:
            ck.add("ran", f"shotq {command}", str(out / name))
        elif code == 3 and (out / name).is_file():
            ck.add("ran", f"shotq {command}", last or f"not enough data, written to {out / name}")
        else:
            ck.add("skipped", f"shotq {command}", f"shotq stopped (exit {code}): {last or 'no message'}")


def _find_bounces(folder: Path, session: str, given: str | None) -> Path | None:
    if given:
        p = Path(given).expanduser()
        if not p.is_file():
            raise Stop(f"{p} is not a file: give the bounces.json that python -m bounce wrote, or leave out --bounces.")
        return p
    for p in (folder / "bounces.json", folder / "bounce" / "bounces.json", BOUNCE_OUT / session / "bounces.json"):
        if p.is_file():
            return p
    return None


def check_folder(folder: Path, sess: inputs.Session, no_skeleton: bool) -> tuple[int, int, int]:
    """(drives, clean drives, clean drives with a skeleton file), or Stop with what to do next."""
    t = sess.table
    all_drives = drives(t)
    clean = [r for r in all_drives if r.get("clean")]
    if len(clean) < FIX_MIN_HITS:
        from collections import Counter

        because = (sess.summary or {}).get("not_clean_because") if isinstance(sess.summary, dict) else None
        if isinstance(because, list) and because and isinstance(because[0], (list, tuple)) and because[0]:
            top = [(str(because[0][0]), 0)]  # measure.build's clean rule: what actually stops a hit being clean
        else:  # older summary.json: the flags of the drives that are not clean only
            top = Counter(f.strip() for r in all_drives if not r.get("clean")
                          for f in str(r.get("flags") or "").split(";")
                          if f.strip() and f.strip() != "MOCK" and f.strip() not in LEFT_OUT.values()).most_common(1)
        why = f' The most common reason a drive is not clean: "{top[0][0]}".' if top else ""
        raise Stop(f"Only {len(clean)} of {len(all_drives)} drives for {t.player} are clean and the report needs at "
                   f"least {FIX_MIN_HITS}: fix the reason below (often the front-wall corners or the watch) and "
                   f"rebuild with python -m measure.build, or film another session.{why}")
    files = _swing_files(folder)
    with_sk = sum(str(r["hit_id"]) in files for r in clean)
    if with_sk == 0 and not no_skeleton:
        raise Stop(f"No skeleton file for any clean drive in {folder / 'swings'}: rebuild with python -m measure.build "
                   "<raw session folder> without --no-pose so pose runs, or add --no-skeleton to make the report "
                   "without the swing figure.")
    return len(all_drives), len(clean), with_sk


def run(a: Any) -> tuple[int, str]:
    """(exit code, what to print). a: the parsed `session` arguments."""
    from report.__main__ import _json_ready, write

    ck = Checklist()
    folder = Path(a.folder).expanduser()
    owners = {c.strip() for c in (a.owner or cs.DEFAULT_OWNER).split(",") if c.strip()}
    if not CODE.match(a.player):
        raise Stop(f"{a.player!r} is not a player code: use P followed by two or three digits (P07), never a name.")
    rec = cs.check_for(a.player, owners, a.consent)
    ck.add("ok", "consent", f"{a.player} is an owner code, no record needed" if rec is None else
           f"record {a.consent}: {rec['player']}, {rec['date']}, tiers {', '.join(rec['tiers'])}, "
           f"taken by {rec['taken_by']}")

    if not folder.is_dir():
        raise Stop(f"{folder} is not a folder: give the processed session folder that python -m measure.build wrote "
                   "(data/processed/sessions/<session>).")
    if not (folder / "hits.parquet").is_file():
        raise Stop(f"No hits.parquet in {folder}: run python -m measure.build ../data/raw/sessions/{folder.name} "
                   "first, then run this again.")
    session = folder.name
    raw = Path(a.raw).expanduser() if a.raw else REPO / "data" / "raw" / "sessions" / session
    out = Path(a.out).expanduser() if a.out else REPORTS / f"{session}-{a.player}"
    for f, what in ((folder, "the session folder"), (raw, "the raw session folder")):
        if f.is_dir() and _inside(out, f):
            raise Stop(f"--out {out} is inside {what}: the report never writes there, give another --out.")

    if a.cue_from and not a.previous:
        raise Stop("--cue-from goes with --previous: give last time's report.json to test its fix.")
    if a.usual_from and not a.cue_from:
        raise Stop("--usual-from goes with --cue-from: say which drive was the first with the cue.")
    if a.previous and not a.cue_from:
        raise Stop("With --previous, say which drive was the first played with the cue: --cue-from <hit_id> (the "
                   "hit table names no cue block, so the code does not guess). Every drive before it counts as "
                   "played as usual.")
    sess = inputs.load(str(folder), a.player_id, raw if a.raw else None)
    prev = rt.load_previous(a.previous, a.player, sess.table) if a.previous else None
    if prev is not None:
        ck.add("ok", "previous report", f"{prev['path']}: {a.player}, session {prev['data'].get('session')}, fix "
               f"{prev['fix'].get('fix')}, " + ("seal intact" if prev["sealed"] else "written before reports "
                                                 "were sealed, taken as written"))
    n_all, n_clean, n_sk = check_folder(folder, sess, a.no_skeleton)
    ck.add("found", "hit table", f"{folder / 'hits.parquet'}: {n_all} drives, {n_clean} clean "
           f"({sess.table.data_label}; court facts {sess.table.geometry_label})")
    ck.add("found" if n_sk else "skipped", "skeletons",
           f"{n_sk} of the clean drives have swings/<hit>.json" if n_sk else
           "none: --no-skeleton given, the page says why the figure is missing")

    bounces = _find_bounces(folder, session, a.bounces)
    ck.add("found" if bounces else "skipped", "bounce",
           str(bounces) if bounces else "no bounces.json (python -m bounce writes one); the page says so")

    have = {k for k, v in (("label", sess.shotq_labels), ("contrast", sess.shotq_contrast)) if v is not None}
    shotq_out = out / "shotq"
    session_raw, tplan = _targets(raw)
    runs, cov = None, None
    if tplan is not None:
        runs = _practice(a, raw, folder, shotq_out, tplan, session_raw, sess, ck, bounces)
        cov = _coverage(tplan, session_raw, runs, ck) if tplan.has_shots else None
    elif a.no_shotq:
        ck.add("skipped", "shotq", "--no-shotq given")
    elif have == {"label", "contrast"}:
        ck.add("found", "shotq", "labels and contrast already in the session folder, not run again")
    elif not (raw / "session.yaml").is_file():
        ck.add("skipped", "shotq", f"no session.yaml in {raw} (shotq reads the raw session folder; give --raw)")
    else:
        run_shotq(raw, folder / "hits.parquet", shotq_out, bounces, a.wall_hand_clicked, have, ck)
    inputs.attach_shotq(sess, shotq_out, (folder / "hits.parquet").stat().st_mtime)
    if bounces is not None and sess.bounces is None:
        sess.bounces = inputs._json(bounces)
    for note in sess.notes:
        ck.add("note", "inputs", note)

    rep = build(sess, a.player, fix_on=a.fix_on, coach_run_path=a.coach_run, video=a.video, practice_runs=runs,
                hand=str(session_raw.get("hand") or "right"), coverage=cov)
    now = datetime.now(timezone.utc)
    if prev is not None:
        rep["retest"], rep["numbers"] = rt.retest(prev, sess.table, a.cue_from, a.usual_from, rep["numbers"])
        L = Ledger(sess.table.mock)
        L.items = dict(rep["numbers"])
        rep["followup"] = outcome.add_followup(L, prev["numbers"], sess.shotq_labels, rep["retest"], sess.table.mock)
        rep["numbers"] = L.as_json()
    data = _json_ready(rep)
    data["written_at"] = now.isoformat()
    if rec is not None:
        data["consent"] = cs.summary(rec, a.consent)
    write(out, page.render(rep), data, "report")
    if prev is not None:
        ck.add("ran", "last time's fix, tested", _verdict_line(rep["retest"]))
        _episode(rep, prev, rec, a.player, sess.table, out, now, ck)
    fx = rep["fix"].get("title") or "no fix backed"
    ck.add("ran", "report", f"{rep['data_label']}, fix: {fx}; {len(rep['not_measured'])} items under "
           "\"could not measure\"")
    ck.add("done", "report.html", str(out / "report.html"))
    head = f"Ghost session report: {session} for {a.player}"
    tail = "Open report.html, read it through, and check the \"could not measure\" list against the session."
    return 0, f"{head}\n{ck.text()}\n{tail}"


def _targets(raw: Path) -> tuple[dict[str, Any], Plan | None]:
    """(session.yaml, its per-block targets) when session.yaml has targets:, else (session.yaml or {}, None)."""
    p = raw / "session.yaml"
    if not p.is_file():
        return {}, None
    import yaml

    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}, None
    data = data if isinstance(data, dict) else {}
    if "targets" not in data:
        return data, None
    try:
        return data, tm_plan(data)
    except TargetError as exc:
        raise Stop(f"{p}: {exc}. Fix it (python -m targetmode check {raw} says what each block's target is), then "
                   "run this again.") from exc


def _practice(a: Any, raw: Path, folder: Path, shotq_out: Path, tplan: Plan, session_raw: dict[str, Any],
              sess: inputs.Session, ck: Checklist, bounces: Path | None = None) -> list[practice.BlockRun]:
    """shotq label per block against each block's own target (report/practice.py), with the checklist lines."""
    rows = [r for r in sess.table.rows if (r.get("event") or "drive") == "drive"]
    named = list(tplan.shot_targets) if tplan.has_shots else list(tplan.targets)
    ck.add("found", "targets", f"session.yaml has targets: for {', '.join(named)}; each block is judged "
           "against its own (the whole-session shotq run is not needed)"
           + ("; with shot types, a floor zone is judged from bounces.json" if tplan.has_shots else ""))
    for b in tplan.unknown:
        ck.add("note", "targets", f"{b} under targets: is not a block in session.yaml's blocks:, so it is not used")
    if a.no_shotq:
        ck.add("skipped", "shotq per block", "--no-shotq given")
        return [practice.BlockRun(b, tplan.for_block(b), why="shotq was not run (--no-shotq given)",
                                  hit_ids=[str(r["hit_id"]) for r in rows if str(r.get("block")) == b],
                                  shot=tplan.shot_for(b) if tplan.has_shots else None, shots=tplan.has_shots)
                for b in practice.blocks_in(rows)]
    runs = practice.run_blocks(raw, folder / "hits.parquet", shotq_out / "blocks", tplan, rows, session_raw,
                               a.wall_hand_clicked, bounces=bounces if tplan.has_shots else None)
    for r in runs:
        if r.shots and r.labels is not None and r.shot is not None:
            ck.add("ran", f"shotq label, block {r.block}", f"{r.shot.shot_words}: "
                   + " and ".join(PART_WORDS[p] for p in r.shot.parts)
                   + (f"; {r.floor_why}" if r.floor_why else ""))
            continue
        ck.add("ran" if r.labels is not None else "skipped", f"shotq label, block {r.block}",
               "against its own target" if r.labels is not None and r.target and r.target.source != "session"
               else "against the session's target" if r.labels is not None else r.why)
    return runs


def _coverage(tplan: Plan, session_raw: dict[str, Any], runs: list[practice.BlockRun], ck: Checklist) -> Any:
    """Which target parts the session's camera spot sees (targetmode.coverage, placement run as a command)."""
    hand = str(session_raw.get("hand") or "right")
    try:
        spot = tm_coverage.parse_spot(session_raw.get("camera_spot"))
    except TargetError as exc:
        raise Stop(f"{exc}. Fix it (python -m targetmode check says what it reads), then run this again.") from exc
    if spot is None:
        ck.add("skipped", "camera coverage", "session.yaml has no camera_spot:, so every target part is scored and "
               "the page says it was not checked")
        return tm_coverage.Coverage(None, hand, why="session.yaml has no camera_spot:, so every part is scored")
    targets = {r.block: r.shot for r in runs if r.shot is not None}
    cov = (tm_coverage.check(targets, [spot], hand) or [tm_coverage.Coverage(spot, hand, why="nothing to check")])[0]
    if not cov.checked:
        ck.add("skipped", "camera coverage", f"{spot.words}: {cov.why}; every part is scored and the page says so")
        return cov
    hidden = [f"block {b} {part}" for (b, part), pc in cov.parts.items() if not pc.scored]
    ck.add("ran", "camera coverage", f"{spot.words} (PREDICTED, placement's model): "
           + (f"not scored: {', '.join(hidden)}" if hidden else "every target part in view"))
    return cov


def _verdict_line(sec: dict[str, Any]) -> str:
    words = {"worked": "worked", "did_not_work": "did not work", "cant_tell": "can't tell yet"}[sec["verdict"]]
    return (f"{words} ({len(sec['usual_ids'])} drives as usual, {len(sec['cue_ids'])} with the cue"
            + (f", {len(sec['skipped_no_wall_point'])} skipped with no wall point" if sec["skipped_no_wall_point"]
               else "") + ")")


def _episode(rep: dict[str, Any], prev: dict[str, Any], rec: dict[str, Any] | None, player: str, table: Any,
             out: Path, now: datetime, ck: Checklist) -> None:
    """The retest's teach-episode-v1 record into out, when the gain was measured, the forecast was sealed before
    this session, and the player is an owner code or ticked the research tier."""
    step = "episode record"
    if rec is not None and "research" not in rec["tiers"]:
        ck.add("skipped", step, "the consent record has no research tier, so this retest is not kept as research "
                                "data")
        return
    if "retest.gain" not in rep["numbers"]:
        ck.add("skipped", step, "no gain was measured (no drives with a wall point on one side)")
        return
    day = rt._day(table.session)
    if prev["sealed_at"] >= now or (day is not None and prev["sealed_at"].date() > day):
        ck.add("skipped", step, f"last time's report was written ({prev['sealed_at'].isoformat()}) after this "
                                "session was played, so its forecast was not sealed before the attempt")
        return
    lines = rt.episode_lines(rep["retest"], rep["numbers"], player, table.session, table.mock,
                             str(out / "report.json"), now)
    path, last = rt.write_episode(out, lines)
    if path is None:
        ck.add("skipped", step, f"teachloop's checker refused it, nothing kept: {last}")
    else:
        ck.add("ran", step, f"{path} ({last})")


def add_parser(sub: Any) -> None:
    s = sub.add_parser("session", help="one command from a measured session folder to report.html")
    s.add_argument("folder", help="the processed session folder (data/processed/sessions/<session>)")
    s.add_argument("--player", required=True, help="the code printed on the report, e.g. P07 (never a name)")
    s.add_argument("--consent", default=None, help="the consent record (JSON) for a player who is not the owner")
    s.add_argument("--owner", default=None, help=f"owner codes that need no record, comma-separated "
                                                 f"(default {cs.DEFAULT_OWNER})")
    s.add_argument("--out", default=None, help="where to write (default data/processed/reports/<session>-<player>)")
    s.add_argument("--raw", default=None, help="the raw session folder with session.yaml (default "
                                               "data/raw/sessions/<session>)")
    s.add_argument("--bounces", default=None, help="bounces.json from python -m bounce (default: looked for in the "
                                                   "session folder and data/processed/frontier/bounce/<session>)")
    s.add_argument("--wall-hand-clicked", action="store_true",
                   help="passed to shotq: you state a person clicked this session's pilot_eye.yaml wall_px "
                        "(python -m mapclick ... --apply)")
    s.add_argument("--player-id", default=None, help="whose rows to read (default: the session's player)")
    s.add_argument("--fix-on", default="worst", help="worst (default), all, or block:<name>")
    s.add_argument("--coach-run", default=None, help="a saved coach turn, public/agent-runs/<run>.json")
    s.add_argument("--video", default=None, help="the player's clip: the typical and best drives' contact frames "
                                                 "go on page 1 (optional)")
    s.add_argument("--no-skeleton", action="store_true", help="make the report even with no skeleton files")
    s.add_argument("--no-shotq", action="store_true", help="do not run shotq")
    s.add_argument("--previous", default=None, help="last time's report.json: adds \"Last time's fix, tested\"")
    s.add_argument("--cue-from", default=None, help="with --previous: hit_id of the first drive played with the cue "
                                                    "(drives before it count as played as usual)")
    s.add_argument("--usual-from", default=None, help="with --cue-from: hit_id of the first drive played as usual "
                                                      "(default: the session's first drive)")


__all__ = ["BuildError", "Checklist", "Stop", "add_parser", "run"]
