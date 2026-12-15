"""Last time's fix, tested: the follow-up report's retest, and its teach-episode-v1 record. Owner: aryan.

    python -m report session <new session> --player P07 --previous <last report's report.json> --cue-from <hit_id>
        [--usual-from <hit_id>]

Every report gives one fix, a PREDICTED gain with a range, and a plan for the next session: drives as usual, then
drives with the cue. This module reads that last report, finds the two groups of drives in the new session and
measures the change in distance from target between them.

Which drives are which. The hit table contract (docs/showcase/SHOWCASE.md) has a `block` column but names no
"as usual" or "with the cue" block, so the code does not guess from block names. `--cue-from <hit_id>` names the
first drive played with the cue: every drive from it on, in the table's hit order, is "with the cue", and every
drive before it is "as usual" (from `--usual-from <hit_id>` on, when given, to leave out warm-up drives). As in
the coach's own retest (coach.tools.CoachTools.compare_retest), only drives with a measured front-wall point
count, and a drive whose wall point is missing is listed as skipped.

The retest rule is the coach's, not a new one. The measured gain is the mean distance from target as usual less
the mean with the cue (positive: closer), and its standard error comes from the two groups' own spreads, both
exactly as compare_retest computes them. The coach backs a fix only when its gain beats DETECT_SE standard
errors (coach.baseline.DETECT_SE, "what a five-ball retest can tell from chance"), so the same bar decides here:

- worked: the gain is bigger than DETECT_SE standard errors (bigger than chance);
- did not work: the gain falls short of the prediction's low end by more than DETECT_SE standard errors (the
  ball did not get as much closer as predicted, beyond what chance explains; getting worse is included);
- can't tell yet: neither, or fewer than NEED_USUAL drives as usual or RETEST_BALLS with the cue. It says how
  many more drives would settle it: for too few, the shortfall; otherwise the drives needed, in the plan's split,
  for the band to shrink below the margin, if the new drives spread like these (the standard error shrinks with
  the square root of the number of drives).

The teach-episode-v1 record (TEACHLOOP.md section 3) is written by code copied from services/teachloop/episode.py
(canonical, entry_hash, chain and the two line shapes), because nothing outside teachloop may use it directly
(teachloop/tests/test_power_and_cli.py). The record is checked with teachloop's own checker, run as
`python -m teachloop check` in its own process, before it is kept.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from coach.baseline import DETECT_SE, Z80
from coach.hits import HitTable
from coach.trial_design import RETEST_BALLS

from report.ledger import Ledger, finite

SERVICES = Path(__file__).resolve().parents[1]
REPORT_SCHEMA = "ghost-report-v1"
NEED_USUAL = 5  # drives as usual a retest needs at least (the plan's first five)
MAX_MORE = 300  # past this many more drives, say the change is too close to chance to settle
EPISODE_FILE = "retest_episode.jsonl"
TASK = "squash_forehand_straight_drive"
GAIN_UNIT = "cm_closer_to_target"
TEACHLOOP_TIMEOUT_S = 120


class RetestError(ValueError):
    """The previous report can't be tested on this session: one sentence saying why and what to do. Exit 2."""


# ---- the prediction's seal ------------------------------------------------------------------------------------

def prediction_seal(data: dict[str, Any]) -> str:
    """SHA-256 of what a report predicted: player, session, MOCK or not, the fix and its fix.* numbers, and when
    it was written (when known). report.json carries it, so an edited prediction is caught at the retest."""
    nums = data.get("numbers") or {}
    fix = data.get("fix") or {}
    body = {"schema": data.get("schema"), "player": data.get("player"), "session": data.get("session"),
            "mock": data.get("mock"), "written_at": data.get("written_at"),
            "fix": {k: fix.get(k) for k in ("fix", "cue", "column", "finder")},
            "numbers": {k: nums[k] for k in sorted(nums) if k.startswith("fix.")}}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def seal_record(data: dict[str, Any]) -> dict[str, Any]:
    return {"sha256": prediction_seal(data),
            "of": "player, session, mock, written_at, the fix and every fix.* number (report/retest.py)"}


# ---- the previous report --------------------------------------------------------------------------------------

def _day(session: str) -> date | None:
    m = re.match(r"^(?:mock-)?(?:synthetic-)?(\d{4})-(\d{2})-(\d{2})", session)
    if not m:
        return None
    try:
        return date(int(m[1]), int(m[2]), int(m[3]))
    except ValueError:
        return None


def _time(text: Any) -> datetime | None:
    if not isinstance(text, str):
        return None
    try:
        t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo is not None else None


def load_previous(path: str | Path, player: str, table: HitTable) -> dict[str, Any]:
    """The previous report, checked against this session: same player code, MOCK on MOCK and real on real, an
    earlier session, a fix to test, and its seal intact. RetestError says why not."""
    p = Path(path).expanduser()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RetestError(f"{p}: cannot read the previous report ({exc.strerror or exc}); give the report.json "
                          "that last time's report wrote.") from exc
    except json.JSONDecodeError as exc:
        raise RetestError(f"{p}: the previous report is not valid JSON ({exc.msg}, line {exc.lineno}).") from exc
    if not isinstance(data, dict) or data.get("schema") != REPORT_SCHEMA:
        raise RetestError(f"{p} is not a Ghost session report ({REPORT_SCHEMA}): give last time's report.json, "
                          "not its report.html or another file.")
    if data.get("player") != player:
        raise RetestError(f"{p} is a report for {data.get('player')!r}, not {player!r}: a fix is tested only on "
                          "the player it was made for. Give that player's last report.")
    prev_mock, new_mock = bool(data.get("mock")), bool(table.mock)
    if prev_mock != new_mock:
        what = ("the previous report is MOCK (made-up data) and this session is real" if prev_mock else
                "the previous report is from real data and this session is MOCK")
        raise RetestError(f"{p}: {what}, so the retest would mix made-up and measured numbers. Test a real fix "
                          "on a real session, and a MOCK one on MOCK data.")
    if data.get("session") == table.session:
        raise RetestError(f"{p} is the report of this same session ({table.session}): a fix is tested on the next "
                          "session, played after the report.")
    d_prev, d_new = _day(str(data.get("session"))), _day(table.session)
    if d_prev is not None and d_new is not None and d_prev > d_new:
        raise RetestError(f"{p} is for session {data.get('session')}, played after this one ({table.session}): "
                          "give the report from before this session.")
    seal = data.get("prediction_seal")
    if isinstance(seal, dict) and seal.get("sha256") != prediction_seal(data):
        raise RetestError(f"{p}: the prediction was changed after the report was written (its seal does not "
                          "match), so it can't be tested. Use the report.json exactly as it was written.")
    fix = data.get("fix") or {}
    nums = data.get("numbers") or {}
    need = ("fix.gain_middle", "fix.gain_low", "fix.gain_high")
    if not fix.get("fix") or any(finite((nums.get(k) or {}).get("value")) is None for k in need):
        raise RetestError(f"{p}: last time's report backed no fix (\"No fix this time\"), so there is no "
                          "prediction to test. Make this session's report without --previous.")
    written = _time(data.get("written_at"))
    if written is not None:
        sealed_at, sealed_from = written, "written_at in the previous report.json"
    else:
        sealed_at = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc)
        sealed_from = "the file time of the previous report.json (it carries no written_at)"
    return {"path": str(p), "data": data, "fix": fix, "numbers": nums, "sealed": isinstance(seal, dict),
            "seal": prediction_seal(data), "sealed_at": sealed_at, "sealed_from": sealed_from}


# ---- the two groups of drives -------------------------------------------------------------------------------

def pick(table: HitTable, cue_from: str, usual_from: str | None = None) -> dict[str, Any]:
    """The drives as usual and with the cue (see the module docstring), each with a measured wall point."""
    rows = [r for r in table.rows if (r.get("event") or "drive") == "drive"]
    ids = [str(r["hit_id"]) for r in rows]
    if cue_from not in ids:
        span = f"{ids[0]} to {ids[-1]}" if ids else "none"
        raise RetestError(f"--cue-from {cue_from}: no drive with that hit_id in {table.session} for "
                          f"{table.player} (its drives run {span}). Give the hit_id of the first drive played "
                          "with the cue.")
    k = ids.index(cue_from)
    start = 0
    if usual_from is not None:
        if usual_from not in ids[:k]:
            raise RetestError(f"--usual-from {usual_from}: not a drive before {cue_from} in {table.session}. "
                              "Give the hit_id of the first drive played as usual, or leave it out.")
        start = ids.index(usual_from)
    out: dict[str, Any] = {"usual": [], "cue": [], "skipped": []}
    for i in range(start, len(rows)):
        r = rows[i]
        if finite(r.get("miss_m")) is None:
            out["skipped"].append(ids[i])
            continue
        out["usual" if i < k else "cue"].append(r)
    return out


# ---- the coach's retest rule ----------------------------------------------------------------------------------

def judge(usual: list[float], cue: list[float], pred_low_cm: float) -> dict[str, Any]:
    """The verdict on misses in metres (see the module docstring for the rule)."""
    nb, na = len(usual), len(cue)
    out: dict[str, Any] = {"n_usual": nb, "n_cue": na}
    if nb and na:
        gain = 100 * (statistics.mean(usual) - statistics.mean(cue))
        se = 100 * math.sqrt((statistics.variance(usual) / nb if nb > 1 else 0.0)
                             + (statistics.variance(cue) / na if na > 1 else 0.0))
        out.update(gain_cm=gain, se_cm=se, band_cm=DETECT_SE * se, range80=(gain - Z80 * se, gain + Z80 * se),
                   miss_usual_m=statistics.mean(usual), miss_cue_m=statistics.mean(cue))
    if nb < NEED_USUAL or na < RETEST_BALLS:
        out.update(verdict="cant_tell", why="too_few", more_usual=max(0, NEED_USUAL - nb),
                   more_cue=max(0, RETEST_BALLS - na))
        return out
    gain, band = out["gain_cm"], out["band_cm"]
    out["beats_chance"] = gain > band
    if gain > band:
        out["verdict"] = "worked"
    elif gain + band < pred_low_cm:
        out["verdict"] = "did_not_work"
    else:
        margin = max(gain, pred_low_cm - gain)
        n = nb + na
        if margin <= 0 or band <= 0:
            more = MAX_MORE + 1
        else:
            more = max(1, math.ceil(n * ((band / margin) ** 2 - 1)))
        more_usual = math.ceil(more / 3)
        out.update(verdict="cant_tell", why="close_to_chance", more_total=more,
                   more_usual=more_usual, more_cue=max(0, more - more_usual), too_many=more > MAX_MORE)
    return out


def retest(prev: dict[str, Any], table: HitTable, cue_from: str, usual_from: str | None,
           numbers: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """(the report's retest section, the numbers with the retest's entries added through the ledger)."""
    L = Ledger(table.mock)
    L.items = dict(numbers)
    dl, pl = L.data_label(), L.pred_label()
    groups = pick(table, cue_from, usual_from)
    pn = prev["numbers"]
    pred = {k: float(pn[f"fix.gain_{k}"]["value"]) for k in ("middle", "low", "high")}
    res = judge([float(r["miss_m"]) for r in groups["usual"]], [float(r["miss_m"]) for r in groups["cue"]],
                pred["low"])
    if res["verdict"] == "worked":
        g = res["gain_cm"]
        res["against_prediction"] = "below" if g < pred["low"] else "inside" if g <= pred["high"] else "above"
    src_prev = f"the previous report {prev['path']} (session {prev['data'].get('session')})"
    for k in ("middle", "low", "high"):
        ent = pn[f"fix.gain_{k}"]
        L.add(f"retest.pred_{k}", ent["value"], "cm", pl,
              f"{src_prev}: {ent.get('source', 'the fix finder')}", direction="closer")
    src = f"hit table of session {table.session}" if not table.mock else f"hit table {table.source}"
    L.count("retest.usual_n", res["n_usual"], f"drives as usual with a measured wall point, before {cue_from}",
            unit="drives")
    L.count("retest.cue_n", res["n_cue"], f"drives with the cue with a measured wall point, from {cue_from} on",
            unit="drives")
    if groups["skipped"]:
        L.count("retest.skipped_n", len(groups["skipped"]), "drives left out: no measured wall point",
                unit="drives")
    if "gain_cm" in res:
        L.add("retest.miss_usual", res["miss_usual_m"] * 100, "cm", dl,
              f"mean miss_m of the drives as usual, {src}")
        L.add("retest.miss_cue", res["miss_cue_m"] * 100, "cm", dl, f"mean miss_m of the drives with the cue, {src}")
        g = res["gain_cm"]
        L.add("retest.gain", abs(g), "cm", dl, "mean distance from target as usual less with the cue "
              "(coach.tools.CoachTools.compare_retest's measured gain)", direction="closer" if g >= 0 else "further",
              signed_cm=round(g, 1))
        L.add("retest.band", res["band_cm"], "cm", dl,
              "the change chance alone could make: DETECT_SE standard errors of the difference of the two means, "
              "from the two groups' own spreads (coach.baseline)")
        L.add("retest.rule_se", DETECT_SE, "sd", "ASSUMED", "coach.baseline.DETECT_SE: a change must beat this "
              "many standard errors (the coach's rule for what a retest can tell from chance)")
    if res["verdict"] == "cant_tell":
        L.count("retest.more_usual", res["more_usual"], "more drives as usual needed" +
                ("" if res["why"] == "too_few" else ", if they spread like these"), unit="drives")
        L.count("retest.more_cue", res["more_cue"], "more drives with the cue needed" +
                ("" if res["why"] == "too_few" else ", if they spread like these"), unit="drives")
        if res["why"] == "too_few":
            L.count("retest.need_usual", NEED_USUAL, "drives as usual a retest needs, at least", unit="drives")
            L.count("retest.need_cue", RETEST_BALLS, "drives with the cue a retest needs, at least (RETEST_BALLS)",
                    unit="drives")
        else:
            L.count("retest.more_total", min(res["more_total"], MAX_MORE), "more drives needed in all, if they "
                    "spread like these" + (" (at least; capped)" if res["too_many"] else ""), unit="drives")
    fix = prev["fix"]
    section = {
        "previous_report": prev["path"], "previous_session": prev["data"].get("session"),
        "previous_date": prev["data"].get("date"), "fix": fix.get("fix"), "title": fix.get("title"),
        "cue": fix.get("cue"), "cue_from": cue_from, "usual_from": usual_from,
        "usual_ids": [str(r["hit_id"]) for r in groups["usual"]], "cue_ids": [str(r["hit_id"]) for r in groups["cue"]],
        "skipped_no_wall_point": groups["skipped"], "verdict": res["verdict"], "why": res.get("why"),
        "beats_chance": res.get("beats_chance"), "against_prediction": res.get("against_prediction"),
        "too_many": res.get("too_many", False), "sealed": prev["sealed"], "seal_sha256": prev["seal"],
        "sealed_at": prev["sealed_at"].isoformat(), "sealed_at_from": prev["sealed_from"],
        "rule": "coach's retest rule: worked when the gain beats DETECT_SE standard errors; did not work when it "
                "falls short of the prediction's low end by more than that; otherwise can't tell yet "
                "(report/retest.py)",
        "se_cm": None if "se_cm" not in res else round(res["se_cm"], 2),
    }
    return section, L.as_json()


# ---- the teach-episode-v1 record (copied from services/teachloop/episode.py, teach-episode-v1) ------------------

EPISODE_SCHEMA = "teach-episode-v1"
GENESIS = "0" * 64
EPISODE_LABELS = ("MEASURED", "PREDICTED", "MOCK", "ASSUMED")


def _canonical(entry: dict[str, Any]) -> str:
    """Copied from teachloop/episode.py canonical()."""
    return json.dumps({k: v for k, v in entry.items() if k != "hash"}, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _entry_hash(entry: dict[str, Any]) -> str:
    """Copied from teachloop/episode.py entry_hash()."""
    return hashlib.sha256(_canonical(entry).encode("utf-8")).hexdigest()


def _chain(entry: dict[str, Any], prev_hash: str) -> dict[str, Any]:
    """Copied from teachloop/episode.py chain(): the entry with prev_hash and its own hash filled in."""
    out = {k: v for k, v in entry.items() if k not in ("hash", "prev_hash")}
    out["prev_hash"] = prev_hash
    out["hash"] = _entry_hash(out)
    return out


def episode_lines(section: dict[str, Any], numbers: dict[str, dict[str, Any]], player: str, session: str,
                  mock: bool, report_json: str, measured_at: datetime) -> list[dict[str, Any]]:
    """The seal line (last report's forecast, sealed when that report was written) and the result line (this
    session's measured gain), chained as teachloop chains them. Only when the gain was measured."""
    label_f = "MOCK" if mock else "PREDICTED"
    label_m = "MOCK" if mock else "MEASURED"
    eid = f"{player}-{session}-retest"
    sealed_at = section["sealed_at"]
    seal = {"schema_version": EPISODE_SCHEMA, "kind": "seal", "episode_id": eid, "who": player, "task": TASK,
            "attempt": 1, "instruction": {"id": section["fix"], "text": section["cue"] or ""},
            "forecast": {"value": float(numbers["retest.pred_middle"]["value"]), "unit": GAIN_UNIT,
                         "interval": [float(numbers["retest.pred_low"]["value"]),
                                      float(numbers["retest.pred_high"]["value"])],
                         "label": label_f, "sealed_at": sealed_at},
            "sealed_at": sealed_at}
    s = _chain(seal, GENESIS)
    g = numbers["retest.gain"]
    measured = {"value": float(g["signed_cm"]), "unit": GAIN_UNIT, "label": label_m,
                "measured_at": measured_at.isoformat(), "chance_band": float(numbers["retest.band"]["value"]),
                "shots_usual": int(numbers["retest.usual_n"]["value"]),
                "shots_cue": int(numbers["retest.cue_n"]["value"]), "verdict": section["verdict"]}
    result = {"schema_version": EPISODE_SCHEMA, "kind": "result", "episode_id": eid, "seal_hash": s["hash"],
              "measured": measured,
              "links": {"previous_report": section["previous_report"], "report": report_json,
                        "prediction_seal": section["seal_sha256"], "sealed_at_from": section["sealed_at_from"]}}
    return [s, _chain(result, s["hash"])]


def teachloop_check(path: Path) -> tuple[bool, str]:
    """teachloop's own checker on the file, in its own process: (valid, its last line)."""
    try:
        done = subprocess.run([sys.executable, "-m", "teachloop", "check", str(path)], cwd=SERVICES,
                              capture_output=True, text=True, timeout=TEACHLOOP_TIMEOUT_S, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"could not run teachloop check ({exc})"
    last = [ln for ln in (done.stdout + "\n" + done.stderr).splitlines() if ln.strip()]
    return done.returncode == 0, (last[-1].strip() if last else "")


def write_episode(out: Path, lines: list[dict[str, Any]]) -> tuple[Path | None, str]:
    """Write the record to out/retest_episode.jsonl, keep it only when teachloop's checker passes it."""
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / (EPISODE_FILE + ".tmp")
    tmp.write_text("".join(json.dumps(e, sort_keys=True, ensure_ascii=False) + "\n" for e in lines),
                   encoding="utf-8")
    ok, last = teachloop_check(tmp)
    if not ok:
        tmp.unlink()
        return None, last or "teachloop check refused it"
    final = out / EPISODE_FILE
    tmp.replace(final)
    return final, last


__all__ = ["EPISODE_FILE", "RetestError", "episode_lines", "judge", "load_previous", "pick", "prediction_seal",
           "retest", "seal_record", "write_episode"]
