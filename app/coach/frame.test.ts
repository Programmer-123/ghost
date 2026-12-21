// The sums behind drawing on a video. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/coach/frame.test.ts

import { test } from "node:test";
import assert from "node:assert/strict";
import { MOST_ZOOM, STEP_S, WHOLE, closeOn, filling, keepIn, markFrom, meant, panBy, place, stepFrom, stepTo, toPicture, zoomAt, type Point, type Size, type View } from "./frame";

const WIDE: Size = { w: 1920, h: 1080 };
const TALL: Size = { w: 1080, h: 1920 };
const near = (a: readonly number[], b: readonly number[], by = 1e-9) => a.forEach((x, i) => assert.ok(Math.abs(x - b[i]) < by, `${a} is not ${b}`));

test("all of a picture shows at first, whichever way up it is", () => {
  for (const s of [WIDE, TALL]) {
    const b = place(WHOLE, s, 400, 500);
    assert.ok(b.left >= -1e-9 && b.top >= -1e-9 && b.left + b.width <= 400 + 1e-9 && b.top + b.height <= 500 + 1e-9);
    near([b.width / b.height], [s.w / s.h]);
    near([b.left + b.width / 2, b.top + b.height / 2], [200, 250]);
  }
});

test("a finger finds the same point of the picture that is drawn under it", () => {
  const v: View = { zoom: 3, x: 0.4, y: 0.45 };
  for (const s of [WIDE, TALL]) {
    const b = place(v, s, 800, 1000);
    const [x, y] = toPicture(v, s, 0.25, 0.7);
    near([b.left + x * b.width, b.top + y * b.height], [200, 700], 1e-6);
  }
});

test("zooming keeps what is under the fingers there, and stops at both ends", () => {
  const v = zoomAt(WHOLE, TALL, 4);
  const at: Point = [0.4, 0.55];
  const z = zoomAt(v, TALL, 1.5, ...at);
  near(toPicture(z, TALL, ...at), toPicture(v, TALL, ...at));
  assert.equal(zoomAt(v, TALL, 100).zoom, MOST_ZOOM);
  assert.deepEqual(zoomAt(v, TALL, 0.001), WHOLE);
});

test("a picture can't be dragged out of its window", () => {
  for (const s of [WIDE, TALL]) {
    assert.deepEqual(panBy(WHOLE, s, 0.5, -0.5), WHOLE, "with all of it showing there is nowhere to go");
    const b = place(panBy({ zoom: 6, x: 0.5, y: 0.5 }, s, 50, -50), s, 4, 5);
    near([b.left, b.top + b.height], [0, 5]);
  }
  const v = panBy({ zoom: 4, x: 0.5, y: 0.5 }, TALL, 0.1, 0);
  near(toPicture(v, TALL, 0.6, 0.5), toPicture({ zoom: 4, x: 0.5, y: 0.5 }, TALL, 0.5, 0.5));
  assert.equal(keepIn({ zoom: 0.2, x: 9, y: -9 }, WIDE).zoom, 1);
});

test("a tap on the player fills the window with them", () => {
  for (const s of [WIDE, TALL]) {
    const v = closeOn(WHOLE, s, 0.45, 0.52);
    const b = place(v, s, 4, 5);
    assert.ok(Math.max(b.left, b.top, 4 - b.left - b.width, 5 - b.top - b.height) < 1e-9, "no empty edges");
    assert.ok(Math.abs(toPicture(v, s, 0.5, 0.5)[0] - toPicture(WHOLE, s, 0.45, 0.52)[0]) < 0.12);
  }
  near([filling(WIDE), filling({ w: 400, h: 500 })], [(5 / 4) * (16 / 9), 1]);
});

test("the step buttons learn a video's own rate, and land inside a frame", () => {
  const at60 = Array.from({ length: 40 }, (_, i) => i / 60);
  near([stepFrom(at60)], [1 / 60]);
  near([stepFrom(at60.filter((_, i) => i % 7 !== 3))], [1 / 60], 1e-9);
  assert.equal(stepFrom([0, 0.04]), STEP_S);
  let t = 0;
  for (let i = 1; i <= 30; i++) {
    t = stepTo(t, 1, 1 / 30, 10);
    near([t], [(i + 0.5) / 30], 1e-6);
  }
  near([stepTo(t, -1, 1 / 30, 10)], [29.5 / 30], 1e-6);
  near([stepTo(0, -1, 1 / 30, 10)], [0]);
  assert.ok(stepTo(10, 1, 1 / 30, 10) < 10);
});

test("a mark keeps what its tool needs, and a slip isn't one", () => {
  const path: Point[] = [[0.1, 0.1], [0.2, 0.15], [0.4, 0.3]];
  assert.deepEqual(markFrom("did", "pen", path).at, path);
  assert.deepEqual(markFrom("do", "arrow", path), { ink: "do", tool: "arrow", at: [path[0], path[2]] });
  assert.ok(meant(markFrom("did", "line", path), WHOLE));
  const small: Point[] = [[0.5, 0.5], [0.505, 0.505]];
  assert.ok(!meant(markFrom("did", "line", small), WHOLE));
  assert.ok(meant(markFrom("did", "line", small), { ...WHOLE, zoom: 6 }), "close in, a short line is a real one");
  assert.ok(!meant(markFrom("did", "circle", [[0.5, 0.5]]), WHOLE));
});
