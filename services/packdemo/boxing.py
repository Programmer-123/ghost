"""The boxing report's own parts: one own-best table per punch, the defence summary, the session-mode gate and the
safety notes. Owner: aryan.

Per punch. The jab and the cross are read apart: each has its own outcome (the peak fist speed from the watch on the
punching wrist, higher is better), its own good half (analysis.GOOD_SHARE, ASSUMED) and its own shot gate. A measure
a punch never carries (the rear hand on a cross, the lead hand on a jab) is left out of that punch's table.

Defence. The guard and the return on every punch (research/boxing.md section 1): the rear hand on the jab, the lead
hand on the cross (a style input picks that rule: a Philly shell guards with the lead shoulder) and the time back to
guard. The summary shows the same ledger numbers as the tables.

Gates. Shadow and bag work only: session.py refuses any other mode, and any strike that names a head as its target,
before anything is read. boxing.md gives no rounds limit and no head-contact limit; Ghost never tracks head contact,
so the ledger only counts. In bag work the watch is out of the kit (never under a wrap or glove), so fist speed and
return time are NOT MEASURED. Force comes only from a bag or glove sensor and carries that tier. No flight: boxing has
no ball. Ghost never judges a boxer's safety and gives no medical advice. Report only.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from strike.kernel.pack_v2 import PackV2

from packdemo import analysis, packs, page
from packdemo.numbers import Ledger
from packdemo.page import e, n, own_best_section, tag, tier_tag, words

DEFENCE_RULES = ("guard_up", "guard_up_cross", "snap_back")


def analyse(s: dict[str, Any], p: PackV2, rep: dict[str, Any], rules: tuple[Any, ...]) -> None:
    """Adds the boxing parts to the report (analysis.analyse calls this)."""
    out = []
    for sk in p.skills:
        strikes = [st for st in s["strikes"] if analysis.skill_of(st, p) == sk.id]
        if not strikes:
            continue
        rows, _ = analysis.own_best(s, p, rules, strikes, drop_empty=True)
        speed, why = analysis._values(s, p, "fist_peak_speed", strikes)
        out.append({"id": sk.id, "name": sk.name, "n": len(strikes), "own_best": rows,
                    "outcome": analysis.outcomes(s, p, strikes), "speed_why": why,
                    "defence": [r["id"] for r in rows if set(r["rules"]) & set(DEFENCE_RULES)]})
    rep["skills"] = out
    rep["mode"] = s.get("mode")
    rep["rounds"] = len(rep["blocks"])
    rep["safety"] = list(p.guards.safety)
    force, _ = analysis._values(s, p, "force")
    got = [v for v in force if v is not None]
    rep["force"] = {"median": float(np.median(got)) if got else None, "n": len(got)}
    rep["ref"] = {"elite": p.coefficient("jab_speed_elite").pick(), "junior": p.coefficient("jab_speed_junior").pick()}


def ledger(L: Ledger, rep: dict[str, Any], p: PackV2) -> None:
    L.set("good.share", analysis.GOOD_SHARE[packs.BOXING] * 100, "%", "a good rep is in the faster share of that punch")
    L.count("n.rounds", rep["rounds"], "rounds in the session", unit="rounds")
    for sk in rep["skills"]:
        pre = f"{sk['id']}."
        L.count(f"{pre}n", sk["n"], f"{sk['id']} reps", unit=packs.SKILL_COUNT.get(sk["id"], "strikes"))
        page.outcome_ledger(L, sk["outcome"], "m/s", pre)
        page.rows_ledger(L, sk["own_best"], pre)
    if rep["force"]["median"] is not None:
        L.add("force.median", rep["force"]["median"], "N", L.data_label(), "median force from the bag sensor",
              tier="bag_sensor")
        L.count("force.n", rep["force"]["n"], "reps with a bag-sensor force", unit="n")
    L.set("ref.elite", rep["ref"]["elite"], "m/s", "elite jab peak speed (Liu et al. 2022): reference only")
    L.set("ref.junior", rep["ref"]["junior"], "m/s", "junior jab peak speed (Liu et al. 2022): reference only")


def _intro(sk: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    pre = sk["id"] + "."
    if f"{pre}o.median" not in N:
        return (f'<p class="soft">Outcome: your peak fist speed, which needs the watch: NOT MEASURED here '
                f"({e(sk['speed_why'] or 'no value')}). With no outcome there is no own best and no gap.</p>")
    return (f'<p class="soft">Outcome: your peak fist speed from the watch ({n(N, pre + "o.landed")} of '
            f'{n(N, pre + "n")} had one, median {n(N, pre + "o.median")}). A good rep is in your faster '
            f'{n(N, "good.share")} {tag("ASSUMED")} of this punch. Your own-best target is the median over your best '
            f'{n(N, "best.share")} by speed. The published {n(N, "ref.elite")} and {n(N, "ref.junior")} '
            "are reference only, never a target.</p>")


def _defence_section(rep: dict[str, Any], N: dict[str, dict[str, Any]], say_: Any) -> str:
    rows = []
    for sk in rep["skills"]:
        for mid in sk["defence"]:
            k = f"{sk['id']}.ob.{mid}"
            if f"{k}.median" not in N:
                continue
            tgt = n(N, f"{k}.target") if f"{k}.target" in N else '<span class="soft">too few</span>'
            rows.append(f"<tr><td>{e(words(sk['id']))}</td><td>{e(words(mid))}</td>"
                        f'<td class="r you">{n(N, k + ".median")}</td><td class="r tgt">{tgt}</td></tr>')
    lead = say_("Defence is the guard and the return: the free hand stays up by your cheek, and the other comes "
                "straight back to guard.")
    body = ("".join(rows) or '<tr><td colspan="4" class="soft">No guard or return measure this session.</td></tr>')
    return (f'<section><h2>Defence: guard and return {tag(rep["label"])}</h2><p>{lead}</p><div class="wrap">'
            '<table class="st"><thead><tr><th class="lab">Punch</th><th class="lab">Measure</th>'
            '<th class="lab r">Your median</th><th class="lab r">Own best</th></tr></thead><tbody>' + body
            + "</tbody></table></div></section>")


def _safety_section(rep: dict[str, Any], N: dict[str, dict[str, Any]]) -> str:
    notes = "".join(f"<li>{e(x)}</li>" for x in rep["safety"])
    force = (f"<p>Bag sensor: median force {n(N, 'force.median', True)}{tier_tag('bag_sensor')} over "
             f"{n(N, 'force.n')} reps, comparable only on the same bag and gloves.</p>" if "force.median" in N else
             "")
    return (f'<section class="safety"><h2>Mode, safety and no flight</h2><p>This session is {e(str(rep["mode"]))} '
            f"work, {n(N, 'n.rounds')}. Only shadow and bag work are read: any other session is refused before "
            "anything in it is read, and no rep may name a head as its target.</p>"
            f'<ul class="rows">{notes}</ul>{force}'
            '<p class="soft">No flight: boxing has no ball, so the strike solver is not used and no path is drawn. '
            "Force is never estimated from video.</p></section>")


def sections(rep: dict[str, Any], N: dict[str, dict[str, Any]], say_: Any, p: PackV2) -> list[str]:
    """The boxing page's middle: one own-best table per punch, defence, then mode and safety."""
    out = [own_best_section(rep, N, say_, rows=sk["own_best"], prefix=sk["id"] + ".",
                            title=f"Your own best: {sk['name']}", intro=_intro(sk, N)) for sk in rep["skills"]]
    return out + [_defence_section(rep, N, say_), _safety_section(rep, N)]


__all__ = ["DEFENCE_RULES", "analyse", "ledger", "sections"]
