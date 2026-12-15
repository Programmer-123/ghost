// Bowling target mode's plain logic. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/ghost/target/bowling/bowl.test.ts
// The targets here are made-up settings for the tests, not results.

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  EMPTY,
  LENGTH_PRESETS,
  LINE_PRESETS,
  MAX_LENGTH_M,
  bowlerWords,
  cleanName,
  describe,
  fromPresets,
  lengthPreset,
  linePreset,
  moveTo,
  nextName,
  onPitch,
  parseSaved,
  setEdge,
  toYaml,
  type Saved,
  type Target,
} from "./bowl";

const good: Target = fromPresets("good-length", LENGTH_PRESETS[2], LINE_PRESETS[0], "right");
const yorkers: Target = { ...fromPresets("yorkers", LENGTH_PRESETS[0], LINE_PRESETS[1], "left") };

test("the snippet is the bowling: map services/bowltarget reads", () => {
  const s: Saved = { blocks: [good, yorkers], current: 0, arm: "right", side: "over" };
  assert.equal(
    toYaml(s),
    "bowling:\n  bowler_arm: right\n  bowling_side: over\n  batter: right\n  targets:\n" +
      "    good-length:\n      length_from_m: 6.00\n      length_to_m: 8.00\n      line_from_m: 0.10\n      line_to_m: 0.40\n" +
      "    yorkers:\n      length_from_m: 0.40\n      length_to_m: 2.00\n      line_from_m: -0.11\n      line_to_m: 0.11\n" +
      "      batter: left\n",
  );
});

test("names that YAML would misread are quoted, odd characters dropped, blank names left out", () => {
  const one = (name: string) => toYaml({ ...EMPTY, blocks: [{ ...good, name }] });
  assert.match(one("yes"), /\n {4}"yes":\n/);
  assert.match(one("1"), /\n {4}"1":\n/);
  assert.match(one("slower ones"), /\n {4}"slower ones":\n/);
  assert.equal(one("   "), "");
  assert.equal(cleanName('a\nb\t"c"/d\\'), "a b cd");
  assert.equal(cleanName("x".repeat(40)).length, 24);
});

test("a zone stays on the pitch, in order, and at least the narrowest band", () => {
  const t = onPitch({ ...good, length_from_m: 9, length_to_m: -3, line_from_m: 3, line_to_m: 2.9 });
  assert.deepEqual([t.length_from_m, t.length_to_m], [0, 9]);
  assert.deepEqual([t.line_from_m, t.line_to_m], [1.46, 1.5]);
  const far = moveTo(good, 40, 0);
  assert.deepEqual([far.length_from_m, far.length_to_m], [MAX_LENGTH_M - 2, MAX_LENGTH_M]);
  const moved = moveTo(good, 3, -0.05);
  assert.deepEqual([moved.length_from_m, moved.length_to_m, moved.line_from_m, moved.line_to_m], [2, 4, -0.2, 0.1]);
});

test("an edge typed past the other one pushes it, never swaps them", () => {
  const a = setEdge(good, "length_from_m", 9);
  assert.deepEqual([a.length_from_m, a.length_to_m], [9, 9.2]);
  const b = setEdge(good, "line_to_m", -0.5);
  assert.deepEqual([b.line_from_m, b.line_to_m], [-0.54, -0.5]);
  assert.equal(setEdge(good, "length_to_m", Number.NaN), good);
});

test("presets are found again and said in the same words as python -m bowltarget check", () => {
  assert.equal(lengthPreset(good)?.id, "good");
  assert.equal(linePreset(yorkers)?.id, "middle");
  assert.equal(
    describe(good),
    "good length, 6.00 m to 8.00 m from the batter's stumps; off-stump channel, from 0.10 m off side to 0.40 m off side (to a right-hand batter)",
  );
  assert.equal(
    describe({ ...good, line_from_m: -0.2, line_to_m: 0 }),
    "good length, 6.00 m to 8.00 m from the batter's stumps; leg stump, from 0.20 m leg side to the middle-stump line (to a right-hand batter)",
  );
  assert.match(describe({ ...good, length_to_m: 7.5 }), /^your own length, 6\.00 m to 7\.50 m/);
});

test("the off side follows the batter", () => {
  assert.equal(bowlerWords("right", "over", "right"), "Right-arm over the wicket to a right-hand batter: the off side is on your left as you run in");
  assert.match(bowlerWords("left", "round", "left"), /^Left-arm round the wicket to a left-hand batter: the off side is on your right/);
});

test("the remembered state is read back safely", () => {
  assert.deepEqual(parseSaved(null), EMPTY);
  assert.deepEqual(parseSaved("not json"), EMPTY);
  assert.deepEqual(parseSaved('{"blocks":[{"name":3}]}'), EMPTY);
  const s = parseSaved(JSON.stringify({ blocks: [good, { ...yorkers, batter: "nobody" }], current: 7, arm: "left", side: "round" }));
  assert.equal(s.blocks.length, 2);
  assert.equal(s.current, 1);
  assert.equal(s.blocks[1].batter, "right");
  assert.deepEqual([s.arm, s.side], ["left", "round"]);
  assert.equal(nextName([good, { ...good, name: "B1" }]), "B2");
});
