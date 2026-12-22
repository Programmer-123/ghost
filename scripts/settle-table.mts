// The sums behind "say how many more balls would settle it" (app/coach/settle.ts), printed as the tables in
// app/coach/README.md. Every figure is added up over every way the balls can fall. Nothing is simulated. From the root:
//
//   node --import jiti/register scripts/settle-table.mts

import { fisher } from "../app/ghost/target/tally";
import { SET, call, moreSets, spread } from "../app/coach/settle";
import { oddsOf, settledIn, spots, worst, type Design } from "../app/coach/settle-odds";

const pct = (x: number) => `${(100 * x).toFixed(1)}%`;
const name = ({ first, again, once }: Design) => `${first * SET} first, ${once ? `all ${again * SET} after, judged once` : again === 1 ? "re-test of 40" : `up to ${again * SET} after`}`;
const DESIGNS: Design[] = [1, 2, 3].flatMap((first) => [1, 2, 3].map((again) => ({ first, again })));

console.log("Wrong calls, up or down, for a player who hasn't changed: the most at any true share");
for (const d of DESIGNS) {
  const { odds, at } = worst(d, 500);
  console.log(`  ${name(d).padEnd(30)} ${pct(odds)} at ${pct(at)}`);
}

console.log("\nHow often a gain is called up, from 50%: +10, +15, +20, +25 points. The jump caught 8 times in 10, from 20, 30, 40, 50 and 60%");
for (const d of [...DESIGNS, { first: 2, again: 2, once: true }, { first: 3, again: 3, once: true }]) {
  console.log(`  ${name(d).padEnd(34)} ${[10, 15, 20, 25].map((g) => pct(oddsOf(d, 0.5, 0.5 + g / 100).up).padStart(6)).join(" ")}   ${[0.2, 0.3, 0.4, 0.5, 0.6].map((p) => spots(d, p).toFixed(1)).join(" ")}`);
}

// However many balls follow it, a first count still has its own luck in it. Here the re-test is the player's true share.
const endless = (first: number, from: number) => {
  for (let to = from; to <= 1; to += 0.001) {
    const at = spread(first, to);
    const up = spread(first, from).reduce((sum, chance, hit) => sum + (hit / first < to && at.reduce((p, q) => (q <= at[hit] * (1 + 1e-9) ? p + q : p), 0) < 0.05 ? chance : 0), 0);
    if (up >= 0.8) return (100 * (to - from)).toFixed(1);
  }
  return "never";
};
for (const first of [40, 80]) console.log(`  ${`${first} first, no end of balls after`.padEnd(63)} ${[0.2, 0.3, 0.4, 0.5, 0.6].map((p) => endless(first, p)).join(" ")}`);

console.log("\nWrong calls, at a true share of 50%, when a player's days differ by 0, 3, 6 and 10 points: every set on its own day, then each end on one day");
for (const d of DESIGNS) {
  const at = (sameDay: boolean) => [0, 0.03, 0.06, 0.1].map((days) => pct(Object.values(oddsOf({ ...d, days, sameDay }, 0.5, 0.5)).reduce((x, y) => x + y)).padStart(6)).join(" ");
  console.log(`  ${name(d).padEnd(30)} ${at(false)}   ${at(true)}`);
}
console.log("\nHow often +20 points from 50% is called up on the same days: every set on its own day");
for (const d of DESIGNS) console.log(`  ${name(d).padEnd(30)} ${[0, 0.03, 0.06, 0.1].map((days) => pct(oddsOf({ ...d, days }, 0.5, 0.7).up).padStart(6)).join(" ")}`);

console.log("\nWhat a coach is told after a first count and a re-test that are too close to call: how many pairs, and how true it is");
for (const first of [40, 80, 120]) {
  const told = [0, 0, 0];
  let [never, neither] = [0, 0];
  for (let a = 0; a <= first; a++) {
    for (let b = 0; b <= SET; b++) {
      const [before, after] = [{ hit: a, of: first }, { hit: b, of: SET }];
      if (call(before, after) !== "level") continue;
      told[moreSets(before, after)]++;
      // The best that could still happen is every ball in, and the worst every ball out.
      const could = (way: "up" | "down") => [1, 2].some((n) => call(before, { hit: b + (way === "up" ? n * SET : 0), of: SET * (1 + n) }) === way);
      if (!could("up")) never++;
      if (!could("up") && !could("down")) neither++;
    }
  }
  console.log(`  first ${first}: one more set ${told[1]}, two more ${told[2]}, more won't help ${told[0]}. Could never be called up ${never}, nor either way ${neither}`);
}

console.log("\nThe fewest in that is called up, after a first count that was half in");
for (const first of [40, 80, 120]) {
  const fewest = [40, 80, 120].map((of) => `${Array.from({ length: of + 1 }, (_, hit) => hit).find((hit) => call({ hit: first / 2, of: first }, { hit, of }) === "up")}/${of}`);
  console.log(`  ${first / 2}/${first}: ${fewest.join(", ")}`);
}

/** The chance of any wrong call after this first count, over sets of any sizes, judged at the levels for a first count of
 *  `levels` balls. The page only has full sets and picks the levels itself, so this is written out again here. */
const LEVELS: Record<number, number[]> = { 40: [0.05, 0.03, 0.03], 80: [0.05, 0.015, 0.015] };
const rare = new Map<string, number>();
function wrong(hit: number, first: number, sets: number[], levels: number, share: number): number {
  let [open, of, odds] = [[1], 0, 0];
  sets.forEach((size, look) => {
    of += size;
    const next = Array<number>(of + 1).fill(0);
    spread(size, share).forEach((y, k) => open.forEach((x, h) => (next[h + k] += x * y)));
    open = next.map((chance, h) => {
      const key = [h, of, hit, first].join();
      if (!rare.has(key)) rare.set(key, fisher(h, of, hit, first));
      if (rare.get(key)! >= LEVELS[levels][look]) return chance;
      odds += chance;
      return 0;
    });
  });
  return odds;
}
/** The most `odds` comes to over true shares from 0 to 50%. */
function most(odds: (share: number) => number): string {
  const all = Array.from({ length: 51 }, (_, i) => ({ share: i / 100, odds: odds(i / 100) }));
  const top = all.reduce((a, b) => (b.odds > a.odds ? b : a));
  return `${pct(top.odds)} at ${pct(top.share)}`;
}
const FULL = [SET, SET, SET];
const over = (first: number, share: number, odds: (hit: number) => number) => spread(first, share).reduce((sum, chance, hit) => sum + chance * odds(hit), 0);

console.log("\nWrong calls at the re-test, the second check or both, which share a first count");
for (const [first, sets] of [[40, [SET]], [40, FULL], [80, FULL]] as const) {
  console.log(`  ${first} first, ${sets.length === 1 ? "each of 40" : "each up to 120"}: ${most((p) => over(first, p, (hit) => 1 - (1 - wrong(hit, first, [...sets], first, p)) ** 2))}`);
}
console.log("\nWrong calls if the second set of the first count were chosen after seeing the first, by whoever wants a call most");
console.log(
  `  ${most((p) => {
    const two = spread(SET * 2, p).map((_, hit) => wrong(hit, SET * 2, FULL, 80, p));
    return over(SET, p, (a) => Math.max(wrong(a, SET, FULL, 40, p), over(SET, p, (b) => two[a + b])));
  })}`,
);
console.log("\nWrong calls if short sets were let in: 38 balls first, a re-test of 30, then two sets of 40");
console.log(`  ${most((p) => over(38, p, (hit) => wrong(hit, 38, [30, SET, SET], 40, p)))}`);

/** Players who start at 20 to 70% and have really gained 0 to 30 points, all as likely as each other. */
console.log("\nOf the re-tests a coach is told would probably be settled, the share that are, by what the player has really gained");
for (const first of [40, 80]) {
  for (const gain of [0, 5, 10, 15, 20, 25, 30, null]) {
    let [told, settled] = [0, 0];
    for (const from of [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]) {
      for (const g of gain === null ? [0, 5, 10, 15, 20, 25, 30] : [gain]) {
        const to = Math.min(1, from + g / 100);
        const [A, B] = [spread(first, from), spread(SET, to)];
        for (let a = 0; a <= first; a++) {
          for (let b = 0; b <= SET; b++) {
            const [before, after] = [{ hit: a, of: first }, { hit: b, of: SET }];
            const n = moreSets(before, after);
            if (!n) continue;
            told += A[a] * B[b];
            settled += A[a] * B[b] * settledIn(first / SET, a, b, n, to);
          }
        }
      }
    }
    console.log(`  first ${first}, ${gain === null ? "any of these" : `+${gain}`}: ${pct(settled / told)}`);
  }
}
