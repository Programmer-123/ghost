// Made-up players, so a coach can see the page working before they have used it. Every screen they appear on says so
// (Plan.sample). The first is the tennis player whose matches are in ../game/sample.ts. The other five show what the page
// is for: a video to answer, a re-test to book, a player who has gone quiet, a number that moved, and one that didn't. No React, so plan.test.ts can run it.

import { samplePlan } from "../game/sample";
import { fixOf, type FixId } from "./fixes";
import { DAY_MS, START_GAP, stamp, type Count, type Kind, type Plan } from "./plan";
import type { Step } from "./practice";

type Row = { id: string; player: string; aim: Plan["aim"]; fix?: FixId; cue?: string; drill?: string; remote?: true; counts: [daysAgo: number, kind: Kind, hit: number, of: number, step?: Step][]; /** Their practice changes with their counts. */ practice?: true };

const ROWS: Row[] = [
  { id: "sample05", player: "Alex", aim: { on: "court", stroke: "forehand", shot: "straight-drive", size: "standard" }, remote: true, counts: [[1, "first", 13, 40]] },
  { id: "sample01", player: "Tom", aim: { on: "words", shot: "7-iron", target: "Finishes on the green" }, cue: "Finish with your weight on your front foot.", drill: "Hold the finish until the ball lands, every ball.",
    counts: [[14, "first", 9, 40], [11, "practice", 14, 20, 0], [7, "practice", 15, 20, 0], [3, "practice", 8, 20, 1]], practice: true },
  { id: "sample02", player: "Priya", aim: { on: "court", stroke: "backhand", shot: "drop", size: "standard" }, fix: "firm_wrist", counts: [[12, "first", 11, 40], [10, "practice", 6, 20]] },
  { id: "sample03", player: "Maya", aim: { on: "court", stroke: "forehand", shot: "straight-drive", size: "standard" }, cue: "Bend your front knee. Get down to it.", drill: "Drop-feed. Front knee bent before you swing, every ball.",
    counts: [[15, "first", 14, 40], [12, "practice", 8, 20], [8, "practice", 9, 20], [5, "practice", 12, 20], [1, "retest", 25, 40]] },
  { id: "sample04", player: "Josh", aim: { on: "words", shot: "first serve", target: "In the outer half of the service box" }, cue: "Toss it further in front.", drill: "Toss and catch ten times before each set of ten serves.",
    counts: [[16, "first", 18, 40], [13, "practice", 9, 20], [6, "practice", 9, 20], [2, "retest", 20, 40]] },
];

export function samplePlans(now: number, coach = ""): Plan[] {
  return [samplePlan(now, coach), ...ROWS.map((r): Plan => {
    const at = (daysAgo: number, i: number) => stamp(now - daysAgo * DAY_MS - i * 60_000);
    const fix = fixOf(r.fix);
    return {
      id: r.id, made: at(r.counts[0][0], 9), coach: coach || "Sam", player: r.player, hand: "right", aim: r.aim,
      fix: r.fix ?? null, cue: r.cue ?? fix?.cue ?? "", drill: r.drill ?? fix?.drill ?? "", gap: START_GAP, other: "",
      counts: r.counts.map(([d, kind, hit, of, step], i): Count => ({ at: at(d, i), kind, hit, of, ...(step === undefined ? {} : { step }) })),
      ...(r.practice ? { practice: { at: at(r.counts[0][0], 9), step: null } } : {}),
      ...(r.remote ? { remote: true } : {}),
      sample: true,
    };
  })];
}
/** Made-up results for the page that adds them all up: more fall short here than a coach would like, as they do. */
const PAIRS: [player: string, shot: string, first: number, again: number][] = [
  ["Maya", "forehand straight drive", 14, 25], ["Josh", "first serve", 18, 20], ["Ben", "backhand", 11, 21], ["Lena", "7-iron", 9, 13], ["Omar", "forehand drop", 16, 14],
  ["Ruth", "second serve", 21, 30], ["Kit", "backhand", 12, 17], ["Ana", "lob", 8, 19], ["Will", "forehand", 23, 22],
];
export const SAMPLE_RECORD: Plan[] = PAIRS.map(([player, shot, first, again], i) => {
  const at = Date.UTC(2026, 10, 2 + 3 * i, 10);
  return {
    id: `sampler${i}`, made: at, coach: "Sam", player, hand: "right", aim: { on: "words", shot, target: "The coach's box" }, fix: null, cue: "Made up.", drill: "", gap: START_GAP, other: "",
    counts: [{ at, kind: "first", hit: first, of: 40 }, { at: at + 14 * DAY_MS, kind: "retest", hit: again, of: 40 }],
    sample: true,
  };
});
/** The made-up player whose number moved: the page's opening picture. */
export const SAMPLE_RESULT = "sample03";
/** A real frame for a coach to draw on when they look round, as a path from the page, which is found at /coach and on
 *  the static site alike. It is aryan, 11 December 2026, shown with their OK, and it is the player's shot in sample05. */
export const EXAMPLE_SWING = "coach/example-swing.jpg";
/** The page's own reply on that frame. */
export const EXAMPLE_REPLY = "coach/reply-example.jpg";
/** The made-up player's lesson report, as the page writes it (scripts/report-example.mjs): two of its pages, and all of it. */
export const EXAMPLE_REPORT = { pages: ["coach/example-report-1.jpg", "coach/example-report-2.jpg"], pdf: "coach/example-report.pdf" } as const;
