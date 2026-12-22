// What a picked picture is, from its pixels. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/coach/photo.test.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import { SQUARE, WHOLE, filling, panBy, place } from "./frame";
import { badgeShape, lookAt } from "./photo";

type Dot = [number, number, number, number];
const NONE: Dot = [0, 0, 0, 0];
/** A picture `n` square, from what each pixel is. */
const drawn = (n: number, at: (x: number, y: number) => Dot) => Array.from({ length: n * n }, (_, i) => at(i % n, Math.floor(i / n))).flat();
/** A round badge with nothing behind it: its edge in one colour and its middle in another. */
const badge = (edge: Dot, middle: Dot) => drawn(40, (x, y) => ((r) => (r > 18 ? NONE : r > 14 ? edge : middle))(Math.hypot(x - 19.5, y - 19.5)));

test("a dark badge with nothing behind it goes on white, and a light one on black", () => {
  assert.deepEqual(lookAt(badge([10, 20, 60, 255], [255, 255, 255, 255]), 40), { seeThrough: true, behind: "white" }, "navy would vanish on a black page");
  assert.deepEqual(lookAt(badge([255, 255, 255, 255], [10, 20, 60, 255]), 40), { seeThrough: true, behind: "black" });
  assert.deepEqual(lookAt(badge([230, 180, 40, 255], [0, 0, 0, 255]), 40), { seeThrough: true, behind: "black" }, "gold shows");
});

test("a logo saved on white keeps white round it, and a photo is a photo", () => {
  assert.deepEqual(lookAt(drawn(20, (x, y) => (x > 5 && x < 14 && y > 5 && y < 14 ? [200, 0, 0, 255] : [255, 255, 255, 255])), 20), { seeThrough: false, behind: "white" });
  assert.deepEqual(lookAt(drawn(20, (x, y) => [x * 10, y * 10, 90, 255]), 20), { seeThrough: false, behind: "black" });
  assert.equal(lookAt(drawn(20, (x, y) => (x + y === 0 ? NONE : [90, 90, 90, 255])), 20).seeThrough, false, "one clear pixel in a corner is not a badge");
});

test("a badge that is a club's name in a line keeps its shape, up to three times as wide as it's high", () => {
  assert.deepEqual([badgeShape({ w: 400, h: 400 }), badgeShape({ w: 500, h: 200 }), badgeShape({ w: 1200, h: 200 }), badgeShape({ w: 200, h: 400 })], [[1, 1], [2.5, 1], [3, 1], [1, 1]]);
});

test("a photo fills the square and moves no further than its edge", () => {
  const wide = { w: 1600, h: 900 };
  const v = { ...WHOLE, zoom: filling(wide, SQUARE) };
  const b = place(v, wide, 100, 100);
  assert.ok(Math.abs(b.height - 100) < 1e-9 && b.left < 0 && Math.abs(b.left + b.width / 2 - 50) < 1e-9);
  const left = place(panBy(v, wide, 5, 5, SQUARE), wide, 100, 100);
  assert.ok(Math.abs(left.left) < 1e-9 && Math.abs(left.top) < 1e-9);
});
