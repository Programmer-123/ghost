// Made-up matches for one made-up tennis player, so a coach can see where the page goes before anybody has tapped a match
// in. Every match says so (Match.sample) and every screen it appears on shows MOCK. The points come out of a fixed run of
// numbers, so they're the same every time. No React, so sample.test.ts can run it.

import { DAY_MS, START_GAP, stamp, type Plan } from "../coach/plan";
import { addPoint, newMatch, scoreOf, type Match, type Point, type Stroke, type Where, type Why } from "./match";

export const SAMPLE_NAME = "Ella";
/** Days ago the fix was set: three matches before it, two since. */
const FIXED = 18;
type Row = { id: string; daysAgo: number; against: string; seed: number; /** The share of the backhands she used to miss that now go in, and the point is played on. */ mended?: number };
const ROWS: readonly Row[] = [
  { id: "samplem1", daysAgo: 40, against: "Nina", seed: 43 },
  { id: "samplem2", daysAgo: 33, against: "Zoe", seed: 49 },
  { id: "samplem3", daysAgo: 21, against: "Hana", seed: 91 },
  { id: "samplem4", daysAgo: 9, against: "Nina", seed: 52, mended: 0.65 },
  { id: "samplem5", daysAgo: 3, against: "Ruth", seed: 53, mended: 0.65 },
];

/** The same run of numbers between 0 and 1 for the same seed (mulberry32). */
function run(seed: number) {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  };
}

function played({ id, daysAgo, against, seed, mended = 0 }: Row, now: number, coach: string): Match {
  const next = run(seed), chance = (p: number) => next() < p;
  const from = <T,>(list: readonly [T, number][]): T => {
    let left = next() * list.reduce((n, [, w]) => n + w, 0);
    return (list.find(([, w]) => (left -= w) < 0) ?? list[list.length - 1])[0];
  };
  const stroke = () => from<Stroke>([["backhand", 0.5], ["forehand", 0.28], ["net", 0.1]]);
  const where = (s: Stroke) => from<Where>(s === "backhand" ? [["long", 0.6], ["net", 0.28], ["wide", 0.12]] : [["net", 0.4], ["long", 0.35], ["wide", 0.25]]);
  const point = (serving: boolean): Omit<Point, "by"> => {
    const second = chance(0.4) ? (true as const) : undefined;
    if (second && chance(serving ? 0.2 : 0.12)) return { won: !serving, end: "double" };
    if (chance(second ? 0.08 : 0.22)) return serving ? { won: true, second, end: "serve", secs: 2 } : { won: false, second, end: "serve", stroke: from<Stroke | undefined>([["backhand", 0.45], ["forehand", 0.35], [undefined, 0.2]]), secs: 2 };
    const won = chance((serving ? 0.53 : 0.47) - (second && serving ? 0.06 : 0)), secs = Math.round(3 + next() * next() * 26);
    if (chance(0.7)) {
      const s = stroke();
      if (!won && s === "backhand" && chance(mended)) return point(serving);
      return won ? { won, second, end: "miss", secs } : { won, second, end: "miss", stroke: s, where: where(s), secs };
    }
    return won ? { won, second, end: "winner", stroke: from<Stroke>([["forehand", 0.6], ["backhand", 0.15], ["net", 0.25]]), secs } : { won, second, end: "winner", why: from<Why>([["position", 0.45], ["short", 0.3], ["good", 0.25]]), secs };
  };
  let m = newMatch({ id, player: SAMPLE_NAME, against, first: chance(0.5) ? "us" : "them", format: { games: 6 }, coach }, now - daysAgo * DAY_MS);
  for (let s = scoreOf(m); !s.over; s = scoreOf(m)) m = addPoint(m, point(s.server === "us"));
  return { ...m, done: true, sample: true };
}
export const sampleMatches = (now: number, coach = ""): Match[] => ROWS.map((r) => played(r, now, coach || "Sam")).reverse();

/** What her coach set, between the third match and the fourth. */
export function samplePlan(now: number, coach = ""): Plan {
  const at = (daysAgo: number) => stamp(now - daysAgo * DAY_MS);
  return {
    id: "sample06", made: at(FIXED), coach: coach || "Sam", player: SAMPLE_NAME, hand: "right", aim: { on: "words", shot: "backhand", target: "Over the net, past the service line" },
    fix: null, cue: "Get your racket back before the ball bounces.", drill: "Have 20 easy balls fed to your backhand. Say \u201cback\u201d out loud when your racket is there.", gap: START_GAP, other: "",
    counts: [{ at: at(FIXED), kind: "first", hit: 15, of: 40 }, { at: at(13), kind: "practice", hit: 9, of: 20 }, { at: at(8), kind: "practice", hit: 12, of: 20 }, { at: at(4), kind: "retest", hit: 26, of: 40 }],
    sample: true,
  };
}
