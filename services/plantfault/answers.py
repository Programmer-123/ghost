"""The coach answer format, its validator, and a static HTML answer sheet. Owner: aryan.

An answer file is JSON (or CSV with the same columns):

    {"coach": "club-1", "run": "1", "deck_id": "<from the deck>", "label": "PREDICTED",
     "answers": [{"trial_id": "T001", "fault": "late_hip", "fix": "fix_late_hip",
                  "predicted_gain": 2.5, "unit": "pts", "confidence": 0.7}, ...]}

fault is one of the deck's faults or "none"; fix is one of its fixes or "no_change"; predicted_gain is the coach's
prediction of what the chosen fix gains (in pts, which may be negative); confidence is how sure the coach is that the
named fault is right, from 0 to 1. Every trial must be answered exactly once. A coach's predicted gains are
PREDICTED numbers; the swings they are about are MOCK.
"""

from __future__ import annotations

import html
import json
import math
from dataclasses import asdict, dataclass
from typing import Any

from plantfault import faults
from plantfault import params as P
from plantfault.io import from_csv

FIELDS = ("trial_id", "fault", "fix", "predicted_gain", "unit", "confidence")


@dataclass(frozen=True)
class Answer:
    trial_id: str
    fault: str
    fix: str
    predicted_gain: float
    unit: str
    confidence: float


@dataclass(frozen=True)
class Sheet:
    """One run of one coach over one deck."""

    coach: str
    run: str
    deck_id: str
    answers: tuple[Answer, ...]

    def to_json(self) -> dict[str, Any]:
        return {"coach": self.coach, "run": self.run, "deck_id": self.deck_id, "label": P.PREDICTED,
                "report_only": True, "answers": [asdict(a) for a in self.answers]}


class AnswerError(P.PlantError):
    """An answer file that can't be scored. The message lists every problem found."""


def _number(value: Any) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def problems(raw: dict[str, Any], coach_deck: dict[str, Any]) -> list[str]:
    """Every problem with an answer file, in plain words; an empty list means it can be scored."""
    out: list[str] = []
    if not isinstance(raw, dict):
        return ["the answer file must be a JSON object with coach, run, deck_id and answers"]
    for k in ("coach", "run", "deck_id"):
        if not str(raw.get(k, "")).strip():
            out.append(f"the file has no {k}")
    if raw.get("deck_id") and raw.get("deck_id") != coach_deck["deck_id"]:
        out.append(f"the answers are for deck {raw.get('deck_id')}, but this deck is {coach_deck['deck_id']}")
    rows = raw.get("answers")
    if not isinstance(rows, list):
        return out + ["answers must be a list with one entry per trial"]
    wanted = [t["trial_id"] for t in coach_deck["trials"]]
    seen: dict[str, int] = {}
    for n, a in enumerate(rows, start=1):
        if not isinstance(a, dict):
            out.append(f"answer {n} is not an object")
            continue
        tid = str(a.get("trial_id", ""))
        where = f"answer {n} ({tid or 'no trial_id'})"
        seen[tid] = seen.get(tid, 0) + 1
        if tid not in wanted:
            out.append(f"{where}: no such trial in this deck")
        if a.get("fault") not in faults.NAMES:
            out.append(f"{where}: fault {a.get('fault')!r} is not one of {', '.join(faults.NAMES)}")
        if a.get("fix") not in P.FIXES:
            out.append(f"{where}: fix {a.get('fix')!r} is not one of {', '.join(P.FIXES)}")
        if _number(a.get("predicted_gain")) is None:
            out.append(f"{where}: predicted_gain must be a number (pts)")
        if a.get("unit") != P.SCORE_UNIT:
            out.append(f"{where}: unit must be {P.SCORE_UNIT!r}, got {a.get('unit')!r}")
        c = _number(a.get("confidence"))
        if c is None or not 0.0 <= c <= 1.0:
            out.append(f"{where}: confidence must be a number from 0 to 1")
    out += [f"trial {t} is answered {k} times; answer it once" for t, k in seen.items() if k > 1 and t in wanted]
    missing = [t for t in wanted if t not in seen]
    if missing:
        out.append(f"{len(missing)} trials have no answer (first: {', '.join(missing[:5])}); answer every trial")
    return out


def parse(raw: dict[str, Any], coach_deck: dict[str, Any]) -> Sheet:
    """A checked Sheet, or AnswerError listing every problem."""
    found = problems(raw, coach_deck)
    if found:
        raise AnswerError("the answer file can't be scored:\n  " + "\n  ".join(found))
    return Sheet(coach=str(raw["coach"]), run=str(raw["run"]), deck_id=str(raw["deck_id"]),
                 answers=tuple(Answer(str(a["trial_id"]), a["fault"], a["fix"], float(a["predicted_gain"]),
                                      a["unit"], float(a["confidence"])) for a in raw["answers"]))


def from_csv_text(text: str, coach: str, run: str, deck_id: str) -> dict[str, Any]:
    """A CSV answer file (columns FIELDS) as the JSON form, for parse()."""
    return {"coach": coach, "run": run, "deck_id": deck_id, "answers": from_csv(text)}


def sheet_html(coach_deck: dict[str, Any]) -> str:
    """A static, self-contained HTML answer sheet: no server, no outside script. Its button builds the answer JSON
    in a text box, to copy into a file."""
    esc = html.escape
    feats = list(coach_deck["features"])
    fault_opts = "".join(f'<option value="{esc(f)}">{esc(f)}</option>' for f in faults.NAMES)
    fix_opts = "".join(f'<option value="{esc(f)}">{esc(f)}</option>' for f in P.FIXES)
    nr = coach_deck["normal_ranges"]
    head = "".join(f"<th title=\"{esc(coach_deck['features'][f])}\">{esc(f)}<br><small>normal {nr[f]['p5']} to "
                   f"{nr[f]['p95']}</small></th>" for f in feats)
    rows = []
    for t in coach_deck["trials"]:
        tid = esc(t["trial_id"])
        cells = "".join(f"<td>{t['features'][f]}</td>" for f in feats)
        rows.append(f'<tr data-id="{tid}"><th>{tid}</th>{cells}<td><select name="fault">{fault_opts}</select></td>'
                    f'<td><select name="fix">{fix_opts}</select></td><td><input name="gain" type="number" '
                    f'step="0.1" aria-label="predicted gain {tid}"></td><td><input name="conf" type="number" min="0" '
                    f'max="1" step="0.05" aria-label="confidence {tid}"></td></tr>')
    deck_id = json.dumps(coach_deck["deck_id"])
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Planted-fault answer sheet (MOCK swings)</title>
<style>body{{font:14px system-ui,sans-serif;margin:1rem}}table{{border-collapse:collapse}}td,th{{border:1px solid
#ccc;padding:2px 4px;text-align:right}}thead th{{position:sticky;top:0;background:#fff}}textarea{{width:100%;
height:8rem}}</style></head><body>
<h1>Planted-fault test: answer sheet</h1>
<p>Deck {esc(coach_deck['deck_id'])}, {coach_deck['n_trials']} trials. All swings are simulated (MOCK). Gains in
pts: {esc(coach_deck['score_rule'])}.</p>
<p><label>Your name or code <input id="coach"></label> <label>Run <input id="run" value="1" size="3"></label></p>
<table><thead><tr><th>trial</th>{head}<th>fault</th><th>fix</th><th>gain (pts)</th><th>confidence</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<p><button id="make" type="button">Make answer JSON</button></p>
<textarea id="out" aria-label="answer JSON" readonly></textarea>
<script>
document.getElementById("make").addEventListener("click", function () {{
  var answers = [];
  document.querySelectorAll("tbody tr").forEach(function (tr) {{
    answers.push({{trial_id: tr.dataset.id, fault: tr.querySelector("[name=fault]").value,
      fix: tr.querySelector("[name=fix]").value, predicted_gain: parseFloat(tr.querySelector("[name=gain]").value),
      unit: "pts", confidence: parseFloat(tr.querySelector("[name=conf]").value)}});
  }});
  document.getElementById("out").value = JSON.stringify({{coach: document.getElementById("coach").value,
    run: document.getElementById("run").value, deck_id: {deck_id}, label: "PREDICTED", answers: answers}});
}});
</script></body></html>
"""


__all__ = ["Answer", "AnswerError", "FIELDS", "Sheet", "from_csv_text", "parse", "problems", "sheet_html"]
