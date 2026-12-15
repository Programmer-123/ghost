"""The ball's outcome in a player's words: how many drives hit the target zone, and where the misses went. Owner: aryan.

Nothing here measures or labels a shot. The zone is shotq's (docs/frontier/SHOTQ.md, rule shotq-straight-drive-v1):
a drive hit the target zone on the front wall when both of shotq's front-wall components, height and aim, pass
for it. That is shotq's good label under its wall rule, and the front-wall half of good under its full rule. A
drive with a component shotq calls unsure is "too close to call", never counted in the zone. shotq is never
imported (its isolation test forbids it): this module reads its labels.json, as written.

Length comes from shotq's own length component when shotq ran with bounces.json (its full rule). When bounces.json
is there but shotq did not score length, each found bounce is judged with the same margins, which shotq writes into
labels.json's `rule` (short_line_m, length_margin_m, court_length_m), against bounce's own stated uncertainty, as
shotq does (pass when margin >= unc, fail when margin <= -unc). With no bounces.json, length is not measured and the
page says so.

Every count goes through the ledger as a COUNT, with `of_label` beside it: the worst label of the outcomes it
counts (MOCK, then PREDICTED, then MEASURED). shotq labels a front-wall point PREDICTED unless a person is known to
have clicked the wall map, so on a real session today the zone count usually carries PREDICTED.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

from report.ledger import Ledger, finite

ORDER = ("MOCK", "PREDICTED", "MEASURED")
ZONE_PARTS = ("height", "aim")
# shotq's fault words (shotq/rule.py FAULT_WORDS) in a player's words. x is measured from the forehand side wall.
FAULT_PLAIN = {
    ("aim", "out from the target"): "wide of your target, out towards the middle of the court",
    ("aim", "in from the target"): "too close to the side wall",
    ("height", "low"): "too low on the front wall",
    ("height", "high"): "too high on the front wall",
}


def worst(labels: Iterable[Any]) -> str:
    seen = {str(x).upper() for x in labels if x}
    for lab in ORDER:
        if lab in seen:
            return lab
    return "PREDICTED"


def _shots(labels: dict[str, Any] | None, ids: Iterable[str] | None = None) -> list[dict[str, Any]]:
    if not labels or not isinstance(labels.get("shots"), list):
        return []
    keep = None if ids is None else {str(i) for i in ids}
    return [s for s in labels["shots"] if isinstance(s, dict) and (keep is None or str(s.get("hit_id")) in keep)]


def _parts(shot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(c.get("name")): c for c in shot.get("components") or [] if isinstance(c, dict)}


def zone(labels: dict[str, Any] | None, ids: Iterable[str] | None = None, mock: bool = False) -> dict[str, Any]:
    """The zone count over shotq's shots (those in ids, when given) that have a front-wall point."""
    shots = _shots(labels, ids)
    if not labels:
        return {"ok": False, "why": "shotq's labels were not made for this session"}
    counted, inside, unsure, misses, lab = 0, [], 0, 0, []
    faults: Counter[tuple[str, str]] = Counter()
    for s in shots:
        p = _parts(s)
        if not all(k in p for k in ZONE_PARTS):
            continue
        counted += 1
        lab.append((s.get("outcome") or {}).get("wall_label") or s.get("data_label"))
        verdicts = [p[k].get("verdict") for k in ZONE_PARTS]
        if all(v == "pass" for v in verdicts):
            inside.append(str(s.get("hit_id")))
        elif "fail" in verdicts:
            misses += 1
            for k in ZONE_PARTS:
                if p[k].get("verdict") == "fail" and p[k].get("fault"):
                    faults[(k, str(p[k]["fault"]))] += 1
        else:
            unsure += 1
    if not counted:
        return {"ok": False, "why": "no drive shotq labelled has a front-wall point"}
    return {"ok": True, "n": counted, "in_zone": len(inside), "in_zone_ids": inside, "unsure": unsure,
            "misses": misses, "faults": faults.most_common(), "label": "MOCK" if mock else worst(lab),
            "rule_id": (labels.get("rule") or {}).get("rule_id")}


def _verdict(m: float, u: float) -> str:
    return "pass" if m >= u else "fail" if m <= -u else "unsure"


def length(labels: dict[str, Any] | None, bounces: dict[str, Any] | None, mock: bool = False) -> dict[str, Any]:
    """Where the first bounce landed: shotq's length component, else bounces.json judged with shotq's margins."""
    shots = [s for s in _shots(labels) if "length" in _parts(s)]
    tally: Counter[str] = Counter()
    lab: list[Any] = []
    if shots:
        for s in shots:
            c = _parts(s)["length"]
            tally[c.get("fault") or "short" if c.get("verdict") == "fail" else str(c.get("verdict"))] += 1
            lab.append((s.get("outcome") or {}).get("bounce_label") or s.get("data_label"))
        basis = "shotq"
    elif bounces is not None and isinstance(bounces.get("bounces"), list):
        rule = (labels or {}).get("rule") or {}
        short, margin, court = (finite(rule.get(k)) for k in ("short_line_m", "length_margin_m", "court_length_m"))
        if short is None or margin is None or court is None:
            return {"ok": False, "why": "bounces.json is here, but shotq's labels (which hold its length margins) "
                                        "are not, so length isn't judged yet"}
        fm = bounces.get("floor_map") or {}
        clicked = fm.get("source") == "clicks" and fm.get("label") == "clicked floor map"
        fm_label = "MEASURED" if clicked else "PREDICTED"
        for b in bounces["bounces"]:
            if not isinstance(b, dict) or not b.get("found"):
                continue
            y, u = finite(b.get("bounce_y_m")), finite(b.get("unc_y_m"))
            if y is None or u is None or u <= 0:
                continue
            front, back = y - (short + margin), court - y
            v = _verdict(min(front, back), u)
            tally[("short" if front < back else "long") if v == "fail" else v] += 1
            lab.append(worst([b.get("label") or "PREDICTED", bounces.get("label"), fm_label]))
        basis = "bounces"
    elif bounces is None:
        return {"ok": False, "why": "no bounce tracking was run for this session"}
    else:
        return {"ok": False, "why": "bounces.json holds no bounce list"}
    n = sum(tally.values())
    if not n:
        return {"ok": False, "why": "bounce tracking found no first bounce it could place"}
    return {"ok": True, "basis": basis, "n": n, "good": tally["pass"], "short": tally["short"], "long": tally["long"],
            "unsure": tally["unsure"], "label": "MOCK" if mock else worst(lab)}


def add_session(L: Ledger, labels: dict[str, Any] | None, bounces: dict[str, Any] | None,
                mock: bool) -> dict[str, Any]:
    """The session's outcome into the ledger (outcome.*); what the page needs to say it."""
    z = zone(labels, mock=mock)
    out: dict[str, Any] = {"zone": {k: v for k, v in z.items() if k != "in_zone_ids"}}
    if z["ok"]:
        lab = z["label"]
        src = f"shotq labels.json (rule {z['rule_id']}): drives whose height and aim both pass"
        L.add("outcome.zone_n", z["in_zone"], "n", "COUNT", src, of_label=lab)
        L.add("outcome.zone_of", z["n"], "n", "COUNT", "drives shotq labelled with a front-wall point",
              of_label=lab)
        L.add("outcome.unsure_n", z["unsure"], "n", "COUNT", "drives too close to call (a component unsure)",
              of_label=lab)
        L.add("outcome.miss_n", z["misses"], "n", "COUNT", "drives with height or aim failing", of_label=lab)
        if z["faults"]:
            (part, fault), n = z["faults"][0]
            out["zone"]["top_fault"] = FAULT_PLAIN.get((part, fault), f"{part}: {fault}")
            L.add("outcome.top_fault_n", n, "n", "COUNT", f"misses whose {part} failed {fault!r} (shotq)",
                  of_label=lab)
    ln = length(labels, bounces, mock=mock)
    out["length"] = ln
    if ln["ok"]:
        src = ("shotq's length component" if ln["basis"] == "shotq" else
               "bounces.json, judged with shotq's length margins from labels.json")
        for k in ("n", "good", "short", "long"):
            L.add(f"outcome.length_{k}", ln[k], "n", "COUNT", f"first bounces: {k} ({src})", of_label=ln["label"])
    return out


def add_followup(L: Ledger, prev_numbers: dict[str, dict[str, Any]], labels: dict[str, Any] | None,
                 section: dict[str, Any], mock: bool) -> dict[str, Any]:
    """Last time's zone count beside today's, as usual and with the cue (retest.zone_*). The drive groups are the
    retest's own (report/retest.py pick), so the zone counts and the verdict rest on the same drives."""
    out: dict[str, Any] = {}
    pz, po = prev_numbers.get("outcome.zone_n"), prev_numbers.get("outcome.zone_of")
    if pz and po:
        lab = pz.get("of_label") or ("MOCK" if mock else "PREDICTED")
        L.add("retest.zone_prev_n", pz["value"], "n", "COUNT", "last report's outcome.zone_n", of_label=lab)
        L.add("retest.zone_prev_of", po["value"], "n", "COUNT", "last report's outcome.zone_of", of_label=lab)
        out["prev"] = True
    else:
        out["prev_why"] = "last time's report did not count drives in the zone"
    for group in ("usual", "cue"):
        z = zone(labels, section.get(f"{group}_ids") or [], mock=mock)
        if z["ok"]:
            L.add(f"retest.zone_{group}_n", z["in_zone"], "n", "COUNT", f"drives {group} in the zone (shotq)",
                  of_label=z["label"])
            L.add(f"retest.zone_{group}_of", z["n"], "n", "COUNT", f"drives {group} with a front-wall point (shotq)",
                  of_label=z["label"])
            out[group] = True
        else:
            out[f"{group}_why"] = z["why"]
    return out


__all__ = ["FAULT_PLAIN", "add_followup", "add_session", "length", "worst", "zone"]
