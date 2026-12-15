"""The coach's one page across pupils: each pupil's outcome, its change since last time, then the fix. Owner: aryan.

Each session folder is read and built exactly as a player's report is (report.build), so the numbers are the
same ones the pupil's own report shows. Each row leads with the outcome: how many drives hit the target zone
(report/outcome.py, shotq's labels), this session and the previous one. Then the fix, and the change in the
median distance from target over the clean drives, this session against the pupil's previous one in the list
(sessions sort by their dated names). With one session there is nothing to compare, and the page says so.
"""

from __future__ import annotations

import html
from typing import Any

from report import inputs
from report.build import build, session_date
from report.ledger import Ledger
from report.page import CSS, _font_face, count, count_tag, num, tag

e = html.escape


def summarise(sources: list[str], players: list[str] | None = None) -> dict[str, Any]:
    pupils: dict[str, list[dict[str, Any]]] = {}
    for i, src in enumerate(sources):
        sess = inputs.load(src)
        code = players[i] if players and i < len(players) else sess.table.player
        rep = build(sess, code)
        pupils.setdefault(code, []).append(rep)
    mock = any(r["mock"] for reps in pupils.values() for r in reps)
    L = Ledger(mock)
    rows = []
    for code in sorted(pupils):
        reps = sorted(pupils[code], key=lambda r: r["session"])
        now = reps[-1]
        n = now["numbers"]
        k = f"{code}."
        row: dict[str, Any] = {"player": code, "session": now["session"], "date": now["date"],
                               "mock": now["mock"], "fix": now["fix"].get("title"), "fix_id": now["fix"].get("fix"),
                               "none_why": now["fix"].get("none_why"), "sessions": len(reps)}
        L.count(k + "shots", n["shots_clean"]["value"], f"clean drives in {now['session']}")
        for name in ("outcome.zone_n", "outcome.zone_of"):
            if name in n:
                ent = n[name]
                L.add(k + name, ent["value"], "n", "COUNT", f"{now['session']} report: {ent['source']}",
                      of_label=ent.get("of_label"))
        if "outcome.zone_n" not in n:
            row["zone_why"] = ((now.get("outcome") or {}).get("zone") or {}).get("why") or "not counted"
        for name in ("fix.size", "fix.gain_middle"):
            if name in n:
                ent = n[name]
                L.add(k + name, ent["value"], ent["unit"], ent["label"], f"{now['session']} report: {ent['source']}")
        miss = n.get("miss_m.all")
        if miss:
            L.add(k + "miss_now", miss["value"], "cm", miss["label"], f"{now['session']} report: {miss['source']}")
        if len(reps) > 1:
            prev = reps[-2]
            pm = prev["numbers"].get("miss_m.all")
            row["prev_session"] = prev["session"]
            pz, po = prev["numbers"].get("outcome.zone_n"), prev["numbers"].get("outcome.zone_of")
            if pz and po:
                for name, ent in (("zone_prev_n", pz), ("zone_prev_of", po)):
                    L.add(k + name, ent["value"], "n", "COUNT", f"{prev['session']} report: {ent['source']}",
                          of_label=ent.get("of_label"))
            if pm and miss:
                lab = "MOCK" if (prev["mock"] or now["mock"]) else "MEASURED"
                L.add(k + "miss_prev", pm["value"], "cm", lab, f"{prev['session']} report: {pm['source']}")
                L.add(k + "miss_change", pm["value"] - miss["value"], "cm", lab,
                      f"median distance from target, {prev['session']} minus {now['session']} (+ = closer now)")
            else:
                row["change_why"] = "the distance from target was not measured in both sessions"
        else:
            row["change_why"] = "first session: nothing to compare yet"
        rows.append(row)
    return {"schema": "ghost-coach-summary-v1", "title": "Ghost coach summary", "mock": mock, "pupils": rows,
            "numbers": L.as_json()}


def render(summ: dict[str, Any]) -> str:
    N = summ["numbers"]
    out = ["<!DOCTYPE html>", '<html lang="en-GB"><head><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width, initial-scale=1">',
           "<title>Ghost coach summary</title>", f"<style>{_font_face()}\n{CSS}</style></head><body><main>",
           '<header><div class="lab">Ghost &middot; coach summary</div><h1>Your pupils</h1></header>']
    if summ["mock"]:
        out.append('<div class="mock" role="note"><strong>[ MOCK ]</strong> Made-up demo data: none of these '
                   "numbers are measurements of a real player.</div>")
    out.append('<section><table><thead><tr><th class="lab">Pupil</th><th class="lab">In the target zone</th>'
               '<th class="lab">Since last time</th><th class="lab">Last session</th>'
               '<th class="lab">One fix</th><th class="lab r">Predicted gain</th>'
               '<th class="lab r">Distance from target, since last time</th></tr></thead><tbody>')
    for r in summ["pupils"]:
        k = r["player"] + "."
        if k + "outcome.zone_n" in N:
            zone = (f'<span class="num">{count(N, k + "outcome.zone_n")}</span> of {count(N, k + "outcome.zone_of")}'
                    f" {count_tag(N, k + 'outcome.zone_n')}")
        else:
            zone = f'<span class="soft">{e(r.get("zone_why", ""))}</span>'
        if k + "zone_prev_n" in N and k + "outcome.zone_n" in N:
            zch = f"from {count(N, k + 'zone_prev_n')} of {count(N, k + 'zone_prev_of')}"
        else:
            zch = f'<span class="soft">{e(r.get("change_why") or "not counted last time")}</span>'
        zone_cells = f"<td>{zone}</td><td>{zch}</td>"
        fix = (f"{e(r['fix'])} {num(N, k + 'fix.size', False)}" if r.get("fix")
               else f'<span class="soft">none backed</span>')
        gain = num(N, k + "fix.gain_middle") if r.get("fix") else '<span class="soft">none</span>'
        if k + "miss_change" in N:
            ch = (f"{num(N, k + 'miss_change')} <span class=\"soft\">closer (from {num(N, k + 'miss_prev', False)}"
                  f" to {num(N, k + 'miss_now', False)} from target)</span>")
        else:
            ch = f'<span class="soft">{e(r.get("change_why", ""))}</span>'
        out.append(f"<tr><td>{e(r['player'])}</td>{zone_cells}<td>{e(r['date'] or r['session'])} "
                   f"<span class=\"soft\">{num(N, k + 'shots', False)}</span></td><td>{fix}</td>"
                   f"<td class=\"r\">{gain}</td><td class=\"r\">{ch}</td></tr>")
    out.append("</tbody></table></section>")
    out.append("<footer><p>Each row is built exactly as that pupil's own report. In the target zone: drives whose "
               "height and aim on the front wall both pass shotq's rule, of the drives shotq labelled with a "
               "front-wall point, this session and the previous one. Distance from target since last time is the "
               "median over clean drives, the previous session minus this one; a negative value means further from "
               "target now.</p>"
               f"<p>{tag('MEASURED')} measured by code. {tag('PREDICTED')} simulated by the fix finder. "
               f"{tag('MOCK')} made-up demo data.</p></footer>")
    out.append("</main></body></html>")
    return "\n".join(out) + "\n"


__all__ = ["render", "session_date", "summarise"]
