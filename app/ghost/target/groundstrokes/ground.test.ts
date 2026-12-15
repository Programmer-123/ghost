// Groundstroke target mode's plain logic. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/ghost/target/groundstrokes/ground.test.ts
// The targets here are made-up settings for the tests, not results. services/groundtarget/tests/test_targets.py
// parses the same snippet and checks the same words, so the page and the package can't drift apart.

import assert from "node:assert/strict";
import { test } from "node:test";
import { COURT, EMPTY, cleanName, describe, moveTo, newBlock, nextName, onCourt, parseSaved, presetZone, sizeNote, toYaml, type Block, type Saved } from "./ground";

const fhCross = newBlock("fh-cross", "forehand", "cross", "deep");
const bhLine = newBlock("bh-line", "backhand", "line", "back");
const mine: Block = { ...newBlock("my-zone", "forehand"), mode: "custom", zone: { side_from_m: -1, side_to_m: 1, depth_from_m: 9, depth_to_m: 11.885 } };

/** The snippet services/groundtarget/tests/test_targets.py parses (keep the two copies the same). */
const SNIPPET =
  "groundstrokes:\n  hand: right\n  blocks:\n" +
  "    fh-cross:\n      stroke: forehand\n      aim: cross\n      length: deep\n" +
  "    bh-line:\n      stroke: backhand\n      aim: line\n      length: back\n" +
  "    my-zone:\n      stroke: forehand\n      side_from_m: -1.00\n      side_to_m: 1.00\n      depth_from_m: 9.00\n      depth_to_m: 11.885\n";

test("the snippet is the groundstrokes: map services/groundtarget reads", () => {
  const s: Saved = { hand: "right", blocks: [fhCross, bhLine, mine], current: 0 };
  assert.equal(toYaml(s), SNIPPET);
  assert.equal(toYaml({ ...s, blocks: [{ ...fhCross, name: "  " }] }), "");
  assert.match(toYaml({ ...s, blocks: [{ ...fhCross, name: "yes" }] }), /\n {4}"yes":\n/);
});

test("the words are the ones python -m groundtarget check prints", () => {
  assert.equal(
    describe(fhCross, "right"),
    "forehand cross-court, deep (past the service line): from the left sideline to 0.50 m left of the centre line, and from the service line to the baseline",
  );
  assert.equal(
    describe(bhLine, "right"),
    "backhand down the line, deep (the last 3 m): from the left sideline to 0.50 m left of the centre line, and from 8.88 m beyond the net to the baseline",
  );
  assert.equal(
    describe(mine, "right"),
    "forehand, your own zone: from 1.00 m left of the centre line to 1.00 m right of the centre line, and from 9.00 m beyond the net to the baseline",
  );
});

test("cross-court follows the stroke and the hand", () => {
  assert.ok(presetZone("forehand", "right", "cross", "deep").side_to_m < 0);
  assert.ok(presetZone("backhand", "right", "cross", "deep").side_from_m > 0);
  assert.ok(presetZone("forehand", "left", "cross", "deep").side_from_m > 0);
  assert.deepEqual(presetZone("forehand", "right", "cross", "short"), { side_from_m: -4.115, side_to_m: -2, depth_from_m: 1.5, depth_to_m: 5 });
});

test("a zone stays on the court and keeps its size when moved", () => {
  const z = onCourt({ side_from_m: 9, side_to_m: -9, depth_from_m: -3, depth_to_m: 0.1 });
  assert.deepEqual(z, { side_from_m: -4.115, side_to_m: 4.115, depth_from_m: 0, depth_to_m: 0.3 });
  const m = moveTo(mine.zone, 10, 20);
  assert.equal(m.side_to_m, COURT.half_width_m);
  assert.equal(m.depth_to_m, COURT.baseline_m);
  assert.equal(Math.round((m.side_to_m - m.side_from_m) * 100), 200);
  assert.match(sizeNote({ side_from_m: 0, side_to_m: 0.5, depth_from_m: 9, depth_to_m: 11 }), /0\.50 m wide/);
  assert.equal(sizeNote(mine.zone), "");
});

test("names and the remembered state are read back safely", () => {
  assert.equal(cleanName('a:b\n"c"/d'), "ab cd");
  assert.deepEqual(parseSaved(null), EMPTY);
  assert.deepEqual(parseSaved("not json"), EMPTY);
  const s = parseSaved(JSON.stringify({ hand: "left", blocks: [mine, { name: 3 }], current: 9 }));
  assert.equal(s.blocks.length, 1);
  assert.equal(s.current, 0);
  assert.equal(s.hand, "left");
  assert.equal(nextName([fhCross, { ...fhCross, name: "B1" }]), "B2");
});
