// The sums behind "say how many more balls would settle it" (app/coach/settle.ts), printed as the tables in
// app/coach/README.md. Every figure is added up over every way the balls can fall. Nothing is simulated. From the root:
//
//   node --import jiti/register scripts/settle-table.mts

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
