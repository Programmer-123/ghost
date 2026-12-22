import assert from "node:assert/strict";
import { test } from "node:test";
import { fisher } from "../ghost/target/tally";
import { EXTRAS, SET, SPOTS, call, canAdd, chances, moreSets, spread, wouldShow, type Sum } from "./settle";
import { oddsOf, settledIn, spots, worst } from "./settle-odds";

const of40 = (hit: number): Sum => ({ hit, of: SET });
const near = (a: number, b: number, by: number) => Math.abs(a - b) <= by;

test("luck alone is called up or down at most 5 times in 100, whatever a player's true rate", () => {
  // Every way the balls can fall, at true rates 0.2 points apart. A first count of 120 takes the longest to add up, so
  // here its rates are 4 points apart. scripts/settle-table.mts looks as closely at it as at the others.
  assert.ok(worst({ first: 1, again: 3 }, 250).odds <= 0.05);
  assert.ok(worst({ first: 2, again: 3 }, 250).odds <= 0.05);
  assert.ok(worst({ first: 3, again: 3 }, 12).odds <= 0.05);
  // It is the same looked at from the other side, so half the rates are enough.
  const { up, down } = oddsOf({ first: 1, again: 3 }, 0.3, 0.3);
  const other = oddsOf({ first: 1, again: 3 }, 0.7, 0.7);
  assert.ok(near(up, other.down, 1e-12) && near(down, other.up, 1e-12));
});

test("the chances add up, and stopping early is what the stricter levels pay for", () => {
  assert.ok(near(spread(40, 0.37).reduce((a, b) => a + b), 1, 1e-12));
  assert.deepEqual([spread(3, 0), spread(3, 1)], [[1, 0, 0, 0], [0, 0, 0, 1]]);
  // The same three looks, each at 5%, would call luck up or down more than 5 times in 100.
  let odds = 0;
  const set = spread(SET, 0.45);
  for (const [a, chance] of set.entries()) {
    let open = [chance];
    for (let n = 1; n <= 3; n++) {
      const next = Array<number>(n * SET + 1).fill(0);
      open.forEach((x, h) => set.forEach((y, k) => (next[h + k] += x * y)));
      open = next.map((c, h) => {
        if (fisher(h, n * SET, a, SET) >= 0.05) return c;
        odds += c;
        return 0;
      });
    }
  }
  assert.ok(odds > 0.055, `${odds}`);
});

test("a re-test with nothing added is called as it always was", () => {
  for (const first of [30, 38, 40, 75, 80, 120]) {
    for (const after of [30, 35, 40]) {
      for (let a = 0; a <= first; a += 3) {
        for (let b = 0; b <= after; b++) {
          const was = fisher(b, after, a, first) >= 0.05 ? "level" : b / after > a / first ? "up" : "down";
          assert.equal(call({ hit: a, of: first }, { hit: b, of: after }), was);
        }
      }
    }
  }
});

test("sets are only added where the levels were worked out", () => {
  assert.deepEqual([40, 80, 120].map((of) => canAdd({ hit: 20, of })), [true, true, true]);
  assert.deepEqual([30, 39, 75, 160].map((of) => canAdd({ hit: 20, of })), [false, false, false, false]);
  // Anything else added up, as a made-up link might have it, is never called.
  assert.equal(call({ hit: 1, of: 75 }, { hit: 80, of: 80 }), "level");
  assert.equal(call({ hit: 1, of: 40 }, { hit: 160, of: 160 }), "level");
  assert.equal(moreSets({ hit: 12, of: 38 }, of40(20)), 0);
  assert.equal(moreSets(of40(12), { hit: 18, of: 35 }), 0);
});

test("what would settle it, and when nothing would", () => {
  assert.equal(moreSets(of40(20), of40(20)), 0, "the same both times");
  assert.equal(moreSets(of40(18), of40(20)), 0);
  assert.equal(moreSets(of40(18), of40(26)), 2);
  assert.equal(moreSets(of40(18), of40(27)), 1);
  assert.equal(moreSets(of40(18), of40(28)), 0, "it is settled already");
  assert.equal(moreSets(of40(27), of40(18)), 1, "a fall can be settled as well");
  assert.equal(moreSets(of40(18), { hit: 50, of: 80 }), 0, "one more probably wouldn't");
  assert.equal(moreSets(of40(18), { hit: 75, of: 120 }), 0, "two have been added");
  // Nothing can beat a first count this high, whatever is hit after it.
  for (let more = 0; more <= EXTRAS; more++) assert.equal(call(of40(38), { hit: SET * (1 + more), of: SET * (1 + more) }), "level");
  // Too alike, or hidden by how small the counts are.
  assert.equal(wouldShow(of40(18), of40(20)), false);
  assert.equal(wouldShow(of40(18), of40(24)), true);
});

test("the chance of settling it is the exact one", () => {
  for (const [a, b] of [[18, 26], [18, 27], [10, 18], [30, 21]]) {
    const [one, two] = chances(of40(a), of40(b));
    assert.ok(near(one, settledIn(1, a, b, 1, b / SET), 1e-4));
    assert.ok(near(two, settledIn(1, a, b, 2, b / SET), 1e-3));
  }
  assert.equal(chances(of40(18), { hit: 50, of: 80 }).length, 1);
});

test("the jump each choice is said to spot is the one it does", () => {
  const most = (first: number) => Math.max(...[0.2, 0.3, 0.4, 0.5, 0.6].map((from) => spots({ first, again: 1 }, from)));
  assert.equal(Math.round((most(1) * SET) / 100), SPOTS.one);
  assert.equal(Math.round((most(2) * SET) / 100), SPOTS.two);
});
