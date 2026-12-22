// Too close to call: what would settle it? A re-test is 40 balls against the first count, and a real gain often hides in
// that much luck. Up to two more sets of 40, on other days, can be added to the re-test and the whole of it judged again.
//
// Looking again gives luck another go at making a gap, so the sets after the first are judged more strictly. The levels
// below keep the chance of any wrong call, up or down at any of the three looks, under 5 in 100 for a player who hasn't
// changed, whatever their true rate. settle.test.ts adds up every way the balls can fall to check it, and
// scripts/settle-table.mts prints the tables in README.md. No React, and nothing here knows what a plan is.

import { fisher } from "../ghost/target/tally";

export type Sum = { hit: number; of: number };
/** Balls in a set. The levels are worked out for full sets, so only a full one can be added or added to. */
export const SET = 40;
/** Most sets added to one re-test. */
export const EXTRAS = 2;

/** How rarely luck alone may give a gap before it is called: the re-test by itself, with one set added, and with two. By
 *  how many balls the first count had. The first of each is the test a re-test has always had. */
const LOOKS: Record<number, readonly number[]> = { 40: [0.05, 0.03, 0.03], 80: [0.05, 0.015, 0.015], 120: [0.05, 0.008, 0.008] };
/** Can sets be added to a re-test after a first count this size? */
export const canAdd = (before: Sum) => before.of in LOOKS;

/** Did the rate move by more than luck usually gives? Fisher's exact test, two-sided. */
export function call(before: Sum, after: Sum): "up" | "down" | "level" {
  const rare = after.of <= SET ? 0.05 : (LOOKS[before.of]?.[after.of / SET - 1] ?? 0);
  if (fisher(after.hit, after.of, before.hit, before.of) >= rare) return "level";
  return after.hit / after.of > before.hit / before.of ? "up" : "down";
}

/** The chance of 0, 1, 2 and so on up to `n` in, for a player who gets this share in. */
export function spread(n: number, share: number): number[] {
  if (share <= 0 || share >= 1) return Array.from({ length: n + 1 }, (_, k) => (k === (share <= 0 ? 0 : n) ? 1 : 0));
  const out = [(1 - share) ** n];
  for (let k = 1; k <= n; k++) out.push((out[k - 1] * (n - k + 1) * share) / (k * (1 - share)));
  return out;
}

/** The chance that one more set settles it, and that two do, for a player who keeps hitting at the rate of this re-test. */
export function chances(before: Sum, after: Sum): number[] {
  const set = spread(SET, after.hit / after.of);
  const out: number[] = [];
  let open = new Map([[after.hit, 1]]);
  let settled = 0;
  for (let of = after.of + SET; of <= SET * (1 + EXTRAS); of += SET) {
    const next = new Map<number, number>();
    for (const [hit, chance] of open) set.forEach((c, more) => next.set(hit + more, (next.get(hit + more) ?? 0) + chance * c));
    for (const [hit, chance] of next) {
      if (chance < 1e-6 || call(before, { hit, of }) === "level") continue; // a phone has better things to do
      settled += chance;
      next.delete(hit);
    }
    open = next;
    out.push(settled);
  }
  return out;
}

const known = new Map<string, 0 | 1 | 2>();
/** How many more sets would probably settle a re-test that's too close to call, if they keep hitting like this: more
 *  likely than not. 0 when two more probably wouldn't, or when there are none left to add. */
export function moreSets(before: Sum, after: Sum): 0 | 1 | 2 {
  if (!canAdd(before) || after.of < SET || after.of % SET || call(before, after) !== "level") return 0;
  const key = [before.hit, before.of, after.hit, after.of].join();
  let n = known.get(key);
  if (n === undefined) known.set(key, (n = (chances(before, after).findIndex((c) => c >= 0.5) + 1) as 0 | 1 | 2));
  return n;
}

/** Would a gap like this one be called if both ends had been counted three times over? Then it's the size of the counts
 *  that hides it. If not, the two are simply too alike. */
export function wouldShow(before: Sum, after: Sum): boolean {
  const n = SET * 3;
  const at = (s: Sum) => Math.round((n * s.hit) / s.of);
  return fisher(at(after), n, at(before), n) < 0.05;
}

/** The jump that is called 8 times in 10 by a re-test of one set, in balls out of 40, after a first count of one set and
 *  of two: the most it takes for a player who starts anywhere from 20% to 60% (settle.test.ts works it out). */
export const SPOTS = { one: 13, two: 11 } as const;
