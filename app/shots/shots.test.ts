// node --import jiti/register --test app/shots/*.test.ts   (on Node 22 add JITI_JSX=1 and the "@/" alias, app/film/README.md)

import assert from "node:assert/strict";
import { test } from "node:test";
import type { Pose, Spot3 } from "../swing/measure";
import { clock, picked, rowsOf } from "./list";
import { LOOK, nameShot } from "./name";

const HIT = 5000;
type Way = { /** Degrees the racket arm goes round, + is a right-hander's forehand. */ round: number; hand?: "right" | "left"; /** Racket hand over the shoulders, m. */ high?: number; /** Which side the camera stands, degrees. */ camera?: number; to?: number };

/** A made-up body turning about its own upright as it hits, seen from any side. Metres, x right, y down, z away. */
function swing({ round, hand = "right", high = -0.2, camera = 0, to = HIT + 400 }: Way): Pose[] {
  const out: Pose[] = [];
  for (let t = HIT - 500; t <= to; t += 1000 / 30) {
    const s = Math.min(1, Math.max(0, (t - HIT + 250) / 500));
    const turn = ((s - 0.5) * round * Math.PI) / 180, c = (camera * Math.PI) / 180;
    // A point `r` from the middle, `a` round from the player's left, on the floor plan; y is down.
    const at = (r: number, a: number, y: number): Spot3 => [r * Math.cos(a + c), y, r * Math.sin(a + c)];
    const w: Spot3[] = Array.from({ length: 33 }, () => [0, 0, 0]);
    w[11] = at(0.18, turn * 0.6, -0.5);
    w[12] = at(0.18, turn * 0.6 + Math.PI, -0.5);
    w[23] = at(0.12, turn * 0.3, 0);
    w[24] = at(0.12, turn * 0.3 + Math.PI, 0);
    w[hand === "right" ? 16 : 15] = at(0.6, turn + Math.PI / 2, -0.5 - high);
    w[hand === "right" ? 15 : 16] = at(0.3, turn * 0.6, -0.2);
    out.push({ t, p: [], w });
  }
  return out;
}
const kind = (w: Way) => nameShot(swing(w), HIT, w.hand ?? "right")?.kind;

test("a forehand and a backhand are told apart from any side of the court", () => {
  for (let camera = 0; camera < 360; camera += 30) {
    assert.equal(kind({ round: 140, camera }), "forehand");
    assert.equal(kind({ round: -140, camera }), "backhand");
  }
});

test("a left-hander is the mirror image", () => {
  assert.equal(kind({ round: -140, hand: "left" }), "forehand");
  assert.equal(kind({ round: 140, hand: "left" }), "backhand");
});

test("a hand well over the shoulders is an overhead, and a bit over is not sure", () => {
  assert.equal(kind({ round: 140, high: 0.45 }), "overhead");
  assert.equal(kind({ round: 140, high: 0.3 }), null);
});

test("someone standing still is not sure", () => assert.equal(kind({ round: 8 }), null));

test("a body lost round the hit has no name, and one long gap isn't bridged", () => {
  assert.equal(nameShot([], HIT, "right"), null);
  assert.equal(nameShot(swing({ round: 140, to: HIT - 100 }), HIT, "right"), null);
  assert.equal(nameShot(swing({ round: 140 }).filter((p) => p.t < HIT - 150 || p.t > HIT + 150), HIT, "right"), null);
});

test("the few pictures the page reads give the same name as all of them", () => {
  const all = swing({ round: 120 }), few = all.filter((_, i) => i % 2 === 0);
  const a = nameShot(all, HIT, "right")!, b = nameShot(few, HIT, "right")!;
  assert.equal(a.kind, b.kind);
  assert.ok(Math.abs(a.turn - b.turn) < 0.1 * a.turn, `${a.turn} ${b.turn}`);
  assert.ok(LOOK.before + LOOK.after < 600);
});

test("the coach's word wins, and a shot that isn't theirs goes", () => {
  const shots = [{ t: HIT, poses: swing({ round: 140 }) }, { t: 9000, poses: [] }, { t: 12000, poses: [] }];
  const rows = rowsOf(shots, "right", new Map([[9000, "backhand"], [12000, "none"]] as const));
  assert.deepEqual(rows, [{ t: HIT, kind: "forehand", said: false }, { t: 9000, kind: "backhand", said: true }]);
  assert.deepEqual(picked(rows, "backhand").map((r) => r.t), [9000]);
  assert.equal(picked(rowsOf(shots, "right", new Map()), "unsure").length, 2);
  assert.equal(clock(83_400), "1:23");
});
