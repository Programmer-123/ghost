import assert from "node:assert/strict";
import { test } from "node:test";
import { covers } from "./video";

test("the picture showing is told apart from the one before it and the one after, at 30, 60 and 240 a second", () => {
  for (const fps of [30, 59.94, 240]) {
    const each = 1 / fps, start = (k: number) => k * each, middle = (k: number) => (k + 0.5) * each;
    for (const k of [0, 1, 919, 20_000]) {
      assert.ok(covers(start(k), middle(k), each), `${fps} a second, picture ${k}`);
      assert.ok(!covers(start(k - 1), middle(k), each), "the one before");
      assert.ok(!covers(start(k + 1), middle(k), each), "the one after");
    }
  }
});
