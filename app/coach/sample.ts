// Made-up players, so a coach can see the page working before they have used it. Every screen they appear on says so
// (Plan.sample). The four show the four things the page is for: a re-test to book, a player who has gone quiet, a
// number that moved, and one that didn't, across three sports. No React, so plan.test.ts can run it.

import { fixOf, type FixId } from "./fixes";
import { DAY_MS, START_GAP, stamp, type Count, type Kind, type Plan } from "./plan";

type Row = { id: string; player: string; aim: Plan["aim"]; fix?: FixId; cue?: string; drill?: string; counts: [daysAgo: number, kind: Kind, hit: number, of: number][] };

const ROWS: Row[] = [
  { id: "sample01", player: "Tom", aim: { on: "words", shot: "7-iron", target: "Within 10 yards of the flag" }, cue: "Finish with your weight on your front foot.", drill: "Hold the finish until the ball lands, every ball.",
    counts: [[14, "first", 9, 40], [11, "practice", 5, 20], [7, "practice", 7, 20], [3, "practice", 8, 20]] },
  { id: "sample02", player: "Priya", aim: { on: "court", stroke: "backhand", shot: "drop", size: "standard" }, fix: "firm_wrist", counts: [[12, "first", 11, 40], [10, "practice", 6, 20]] },
  { id: "sample03", player: "Maya", aim: { on: "court", stroke: "backhand", shot: "straight-drive", size: "standard" }, fix: "turn_shoulders_more",
    counts: [[15, "first", 14, 40], [12, "practice", 8, 20], [8, "practice", 9, 20], [5, "practice", 12, 20], [1, "retest", 25, 40]] },
  { id: "sample04", player: "Josh", aim: { on: "words", shot: "first serve", target: "In the service box, wide half" }, cue: "Toss it further in front.", drill: "Toss and catch ten times before each set of ten serves.",
    counts: [[16, "first", 18, 40], [13, "practice", 9, 20], [6, "practice", 9, 20], [2, "retest", 20, 40]] },
];

export function samplePlans(now: number, coach = ""): Plan[] {
  return ROWS.map((r) => {
    const at = (daysAgo: number, i: number) => stamp(now - daysAgo * DAY_MS - i * 60_000);
    const fix = fixOf(r.fix);
    return {
      id: r.id, made: at(r.counts[0][0], 9), coach: coach || "Sam", player: r.player, hand: "right", aim: r.aim,
      fix: r.fix ?? null, cue: r.cue ?? fix?.cue ?? "", drill: r.drill ?? fix?.drill ?? "", gap: START_GAP, other: "",
      counts: r.counts.map(([d, kind, hit, of], i): Count => ({ at: at(d, i), kind, hit, of })),
      sample: true,
    };
  });
}
/** The made-up player whose number moved: the page's opening picture. */
export const SAMPLE_RESULT = "sample03";
