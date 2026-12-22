// Choosing which hits are used. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS='{"@/":"'$PWD'/"}' node --import jiti/register --test app/film/*.test.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import { addAt, clockOf, flip, noteFor, usedOf, wordsFor, type Listed } from "./chosen";

const heard = (...at: number[]): Listed[] => at.map((ms) => ({ ms, by: "heard", out: false }));
const times = (list: readonly { ms: number }[]) => list.map((h) => h.ms);

test("one added by hand goes in its place in time", () => {
  assert.deepEqual(times(addAt(heard(1000, 5000), 3000)), [1000, 3000, 5000]);
  assert.deepEqual(addAt([], 3000), [{ ms: 3000, by: "by hand", out: false }]);
});

test("one added on a hit that's there takes its place, and is in even if that one was out", () => {
  const list = flip(heard(1000, 5000), 1000);
  assert.deepEqual(addAt(list, 1150), [{ ms: 1150, by: "by hand", out: false }, { ms: 5000, by: "heard", out: false }]);
  assert.deepEqual(times(addAt(list, 1151)), [1000, 1151, 5000]);
  assert.deepEqual(times(addAt(heard(1000, 1200), 1100)), [1100]);
});

test("the first ones left in are used, so leaving one out brings a later one in", () => {
  const list = heard(1, 2, 3, 4, 5);
  assert.deepEqual(times(usedOf(list, 3)), [1, 2, 3]);
  assert.deepEqual(times(usedOf(flip(list, 2), 3)), [1, 3, 4]);
  assert.deepEqual(times(usedOf(flip(flip(list, 2), 2), 3)), [1, 2, 3]);
  assert.deepEqual(usedOf(heard(7), 3), [{ ms: 7, by: "heard" }]); // nothing of the list's own goes with it
});

test("it says why it can't be used yet, and which will be when there are too many", () => {
  assert.match(noteFor(heard(1, 2), 12, 3)!, /at least 3 .* Add 1 more\.$/);
  assert.match(noteFor(flip(heard(1, 2, 3), 2), 12, 3)!, /Add 1 more, or put one back\.$/);
  assert.equal(noteFor(heard(1, 2, 3), 12, 3), null);
  assert.equal(noteFor(heard(1, 2, 3), 3, 3), null);
  assert.match(noteFor(heard(1, 2, 3, 4), 3, 3)!, /^The first 3 /);
});

test("the words follow how the hits were found", () => {
  const seen: Listed = { ms: 9, by: "seen", out: false };
  assert.match(wordsFor([]).title, /No hits heard/);
  assert.match(wordsFor(heard(1)).why, /by their sound/);
  assert.match(wordsFor([seen]).why, /in the picture, not/);
  assert.match(wordsFor([...heard(1), seen]).why, /^Some were heard and some were seen/);
  assert.match(wordsFor(addAt([], 1)).title, /you picked/);
  assert.match(wordsFor(addAt(heard(1), 900)).why, /by their sound/);
});

test("a time reads like the clock on a video", () => {
  assert.deepEqual([0, 999, 61_500, 725_000].map(clockOf), ["0:00", "0:00", "1:01", "12:05"]);
});
