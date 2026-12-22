"""Research findings -> coaching hypotheses, never advice. Owner: aryan.

    python -m strokebank.hypotheses            # writes docs/strokebank/HYPOTHESES.md and hypotheses.json

How the open data is used for coaching, ethically (aryan, 15 Dec 2026: "Use all of that data
for coaching ethically"):

1. The data never ships. Every source downloaded so far is research use only, so no row, no
   skeleton, no model or threshold fitted to it goes into anything Ghost sells. Nothing outside
   this package imports it (tests/test_strokebank.py checks).
2. What carries over is a question, not a number. A clear group difference becomes a
   hypothesis: "for recreational players, a bigger hip turn on the backhand may help". It is
   written in plain words with its source cited, and carries no threshold from the data.
3. It becomes advice only on Ghost's own evidence. A hypothesis is tested on consented players
   in cued blocks (fixpolicy experiment mode: player's own baseline, cue block, measured ball
   result, confirmed by a later session). Only a hypothesis that passes there may become a
   candidate in the fix logic, and then on the strength of Ghost's own data, with the paper
   cited as where the idea came from.
4. Style stays style. fixpolicy treats shoulder turn, arm shape and swing speed as style that
   is never prescribed toward a population norm. A hypothesis does not overrule that: it only
   proposes a cued test for recreational players, and the player's own best shots still decide.

Status values: "untested" (all of them today), then "testing", "supported on court",
"not supported". Only scripts change a status, from cued-block results.
"""

from __future__ import annotations

import json
from pathlib import Path

from strokebank.analysis import DOCS
from strokebank.sources import source_info

STATUS = "untested"
LABEL = "FROM RESEARCH, TO BE TESTED ON COURT"

# feature -> (plain words for the change, fixpolicy measure it maps to, fixpolicy's class today)
# The words are Claude-written coaching text, not a coach's; they name a direction, never a target value.
WORDS = {
    "hip_turn_range": ("turn your hips more through the stroke", "no column yet (hip turn)", "not in the table"),
    "shoulder_turn_range": ("turn your shoulders further", "shoulder_turn", "style"),
    "elbow_angle_at_peak": ("keep a little more bend in the hitting elbow through the fastest part", "arm_shape", "style"),
    "arm_reach_at_peak": ("keep the racket hand closer to the body through the fastest part", "arm_shape", "style"),
    "wrist_height_at_peak": ("let the hand travel higher through the fastest part", "no column yet", "not in the table"),
    "wrist_speed_peak": ("swing the hand faster", "swing_speed", "style"),
    "trunk_lean_at_peak": ("lean the trunk more into the shot", "no column yet", "not in the table"),
    "knee_flex_range": ("bend and drive up with the legs more", "no column yet (leg drive)", "not in the table"),
    "sequence_in_order": ("start the turn with the hips, then the shoulders, then the arm",
                          "kinetic chain order (fixpolicy NO_COLUMN, a shared rule)", "shared rule, no column yet"),
    "stance_width_at_peak": ("change the stance width", "stance_angle (nearest)", "style"),
    "knee_flex_at_peak": ("change the knee bend at the fastest part", "no column yet", "not in the table"),
}
WORDS_FOR_LOWER = {"elbow_angle_at_peak", "arm_reach_at_peak"}  # their words describe a lower value


def from_skill_compare(res: dict) -> list[dict]:
    out = []
    for c in res.get("candidates", []):
        words, measure, cls = WORDS.get(c["feature"], (c["feature"], "no column yet", "not in the table"))
        expert_more = c["direction"].endswith("higher")
        # The change proposed to the less skilled group is toward the skilled group's side. WORDS are written
        # for that side: "more" features where experts are higher, and the two in WORDS_FOR_LOWER where lower.
        toward = (not expert_more) if c["feature"] in WORDS_FOR_LOWER else expert_more
        change = words if toward else f"the opposite of: {words}"
        out.append({
            "id": f"H-{c['sport']}-{c['family']}-{c['feature']}",
            "label": LABEL, "status": STATUS,
            "sport": c["sport"], "family": c["family"], "for": res["low"],
            "change": change, "feature": c["feature"],
            "evidence": {"source": "thetis", "kind": f"{res['high']} vs {res['low']} difference, one mean per person",
                         "median_g": round(c["median_g"], 2), "strokes_clear": c["strokes_clear"],
                         "licence": source_info("thetis")["licence"], "commercial_ok": False},
            "fixpolicy": {"measure": measure, "class_today": cls},
            "test": cued_test(c["sport"], c["family"], change),
        })
    return out


def from_obp(res: dict, top: int = 3, rho_bar: float = 0.4) -> list[dict]:
    """Across-athlete links with the outcome, strong enough to be worth a question."""
    out = []
    src = f"obp_{res.get('discipline', 'hitting')}"
    for t in [t for t in res.get("across", []) if abs(t["rho"]) >= rho_bar and t["q"] < 0.05][:top]:
        out.append({
            "id": f"H-baseball-{res.get('discipline')}-{t['feature']}",
            "label": LABEL, "status": STATUS, "sport": "baseball", "family": res.get("discipline"),
            "for": "any level", "feature": t["feature"],
            "change": f"a question for the serve and smash, the closest Ghost strokes to a pitch: does more "
                      f"`{t['feature']}` go with a faster {res['outcome']}?",
            "evidence": {"source": src, "kind": "across-athlete Spearman with the outcome (lab motion capture)",
                         "rho": round(t["rho"], 2), "q": round(t["q"], 3),
                         "licence": source_info(src)["licence"], "commercial_ok": False},
            "fixpolicy": {"measure": "none (lab mocap, no phone measure yet)", "class_today": "not in the table"},
            "test": "needs a phone measure of this first; until then a reading list item, not a test",
        })
    return out


def cued_test(sport: str, family: str, change: str) -> str:
    return (f"{sport} {family}: consented recreational players, 2 sessions. Block A: 15 strokes as normal. "
            f"Block B: 15 strokes with the cue '{change}'. Order randomised by code. Measured ball result per "
            f"stroke (Ghost's own measure). Supported only if the cued block's result is better than the "
            f"player's own baseline in fixpolicy experiment mode AND a later session confirms it.")


def build(docs: Path = DOCS) -> list[dict]:
    hyps: list[dict] = []
    sc = docs / "skill_compare.json"
    if sc.exists():
        hyps += from_skill_compare(json.loads(sc.read_text()))
    # Pitching only: hitting's strongest links are hand speeds, which sit next to bat speed in the chain.
    for disc in ("pitching",):
        p = docs / f"obp_{disc}.json"
        if p.exists():
            hyps += from_obp(json.loads(p.read_text()))
    return hyps


def write(hyps: list[dict], docs: Path = DOCS) -> Path:
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "hypotheses.json").write_text(json.dumps({"label": LABEL, "hypotheses": hyps}, indent=1) + "\n")
    L = ["# Coaching hypotheses from open research data", "",
         "Written by `python -m strokebank.hypotheses`. Do not edit by hand.", "",
         f"**{LABEL}.** None of these is advice. Each one is a question for a cued test on Ghost's own "
         "consented players. The research data behind them is research use only and never ships; a hypothesis "
         "carries words and a direction, never a number fitted to that data. Coaching text is Claude-written.", "",
         "| Id | For | Change to test | Evidence | fixpolicy today | Status |", "|---|---|---|---|---|---|"]
    for h in hyps:
        e = h["evidence"]
        ev = (f"g {e['median_g']:+.2f}, {len(e['strokes_clear'])} strokes" if "median_g" in e
              else f"rho {e['rho']:+.2f}")
        L.append(f"| {h['id']} | {h['for']} | {h['change']} | {e['source']}: {ev} | "
                 f"{h['fixpolicy']['measure']} ({h['fixpolicy']['class_today']}) | {h['status']} |")
    L += ["", "## How a hypothesis becomes advice", "",
          "1. Ghost measures the feature on the phone for that sport (a hit-table column exists).",
          "2. Cued A/B blocks on consented players, order randomised by code, measured ball result.",
          "3. fixpolicy experiment mode scores it against the player's own baseline; a later session confirms.",
          "4. Only then may it enter the fix logic, justified by Ghost's own data, citing the paper as the idea's source.",
          "", "Style measures stay style: a supported hypothesis adds a cued option for recreational players, "
          "it never prescribes toward a population norm.", ""]
    p = docs / "HYPOTHESES.md"
    p.write_text("\n".join(L))
    return p


def main(argv: list[str] | None = None) -> int:
    hyps = build()
    p = write(hyps)
    print(f"{len(hyps)} hypotheses, all {STATUS} -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
