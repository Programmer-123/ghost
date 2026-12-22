// The sums behind settle.ts: how often a count is called, added up over every way the balls can fall, with no guessing.
// Only settle.test.ts and scripts/settle-table.mts use it, so none of it is on the page.

import { fisher } from "../ghost/target/tally";
import { SET, call, spread } from "./settle";

/** How the first count and the re-test are made, in sets of 40, and what a player's days are like. */
export type Design = {
  /** Sets in the first count, and the most in the re-test, which is judged after each one until it is settled. */
  first: number; again: number;
  /** How far a player's share moves from one day to the next, as a standard deviation (0.06 is 6 points). */
  days?: number;
  /** All the sets of each end on one day, and not each on a day of its own. */
  sameDay?: boolean;
  /** Count every set first and judge the lot once, at 5%. Nothing on the page does this: it is here to compare with. */
  once?: boolean;
};
export type Odds = { up: number; down: number };

type Day = { share: number; weight: number };
const SLICES = Array.from({ length: 33 }, (_, i) => (i - 16) / 4);
const ALL = SLICES.reduce((sum, z) => sum + Math.exp((-z * z) / 2), 0);
/** The days a player could have, from bad to good, and how likely each is: a normal shift, cut into slices. */
const daysOf = (share: number, sd: number): Day[] =>
  sd ? SLICES.map((z) => ({ share: Math.min(0.99, Math.max(0.01, share + z * sd)), weight: Math.exp((-z * z) / 2) / ALL })) : [{ share, weight: 1 }];

/** The chance of each number in, over sets whose days are all their own, or all one. */
function setsOf(days: Day[], sets: number, sameDay: boolean): number[] {
  const over = (of: number) => {
    const out = Array<number>(of + 1).fill(0);
    for (const d of days) spread(of, d.share).forEach((c, k) => (out[k] += d.weight * c));
    return out;
  };
  return sameDay ? over(sets * SET) : Array.from({ length: sets - 1 }).reduce<number[]>((sum) => add(sum, over(SET)), over(SET));
}
function add(a: number[], b: number[]): number[] {
  const out = Array<number>(a.length + b.length - 1).fill(0);
  a.forEach((x, i) => b.forEach((y, j) => (out[i + j] += x * y)));
  return out;
}

const tables = new Map<string, ReturnType<typeof call>[][]>();
/** What every pair of counts of these sizes is called. */
function callsFor(first: number, again: number, once = false) {
  const key = `${first} ${again} ${once}`;
  const said = (a: number, b: number) => (once ? (fisher(b, again, a, first) >= 0.05 ? "level" : b / again > a / first ? "up" : "down") : call({ hit: a, of: first }, { hit: b, of: again }));
  const t = tables.get(key) ?? Array.from({ length: first + 1 }, (_, a) => Array.from({ length: again + 1 }, (_, b) => said(a, b)));
  tables.set(key, t);
  return t;
}

/** How often this ends up called up, and down, for a player whose true share is `from` at the first count and `to` at
 *  the re-test. With the two the same, every call is a wrong one. */
export function oddsOf({ first, again, days = 0, sameDay = false, once = false }: Design, from: number, to: number): Odds {
  const before = setsOf(daysOf(from, days), first, sameDay);
  const odds = { up: 0, down: 0 };
  // On one day, every set of the re-test shares that day's shift, so each day is followed through on its own.
  const runs = sameDay ? daysOf(to, days).map((d) => ({ weight: d.weight, set: spread(SET, d.share) })) : [{ weight: 1, set: setsOf(daysOf(to, days), 1, false) }];
  for (const { weight, set } of runs) {
    before.forEach((chance, hit) => {
      let open = [weight * chance];
      for (let n = 1; n <= again; n++) {
        const calls = once && n < again ? null : callsFor(first * SET, n * SET, once)[hit];
        open = add(open, set).map((c, h) => {
          const said = calls?.[h] ?? "level";
          if (said === "level") return c;
          odds[said] += c;
          return 0;
        });
      }
    });
  }
  return odds;
}

/** The most often anybody who hasn't changed is called up or down, over every true share, and the share it is worst at.
 *  It looks from 0 to 50%: 70% in is 30% out, and the sums are the same. */
export function worst(design: Design, steps = 100): { odds: number; at: number } {
  let most = { odds: 0, at: 0 };
  for (let i = 0; i <= steps; i++) {
    const share = i / steps / 2;
    const { up, down } = oddsOf(design, share, share);
    if (up + down > most.odds) most = { odds: up + down, at: share };
  }
  return most;
}

/** The chance that a re-test which is level at `hit` of 40 is called within `n` more sets, for a player with this share. */
export function settledIn(first: number, before: number, hit: number, n: number, share: number): number {
  const set = spread(SET, share);
  let settled = 0;
  let open: number[] = Array.from({ length: SET + 1 }, (_, h) => (h === hit ? 1 : 0));
  for (let k = 2; k <= 1 + n; k++) {
    const calls = callsFor(first * SET, k * SET)[before];
    open = add(open, set).map((c, h) => {
      if (calls[h] === "level") return c;
      settled += c;
      return 0;
    });
  }
  return settled;
}

/** The jump, in points, that is called 8 times in 10 for a player who starts at this share. */
export function spots(design: Design, from: number): number {
  let [low, high] = [0, 100 * (1 - from)];
  while (high - low > 0.05) {
    const middle = (low + high) / 2;
    if (oddsOf(design, from, from + middle / 100).up < 0.8) low = middle;
    else high = middle;
  }
  return high;
}
