// Target mode's plain logic. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/ghost/target/target.test.ts
// The targets here are made-up settings for the tests, not results.

import assert from "node:assert/strict";
import { test } from "node:test";
import { EMPTY, STANDARD_BOX, TIGHT_BOX, cleanName, describe, drawnBox, nextName, onWall, parseSaved, toYaml, type Target } from "./target";

const deep: Target = { name: "deep", x_m: 0.4, y_m: 2.28, ...STANDARD_BOX };

test("the snippet is the targets: map services/targetmode reads", () => {
  const low: Target = { name: "low hard", x_m: 0.5, y_m: 1.1, half_width_m: 0.3, half_height_m: 0.35 };
  assert.equal(
    toYaml([deep, low]),
    'targets:\n  deep:\n    from_forehand_wall_m: 0.40\n    height_m: 2.28\n    half_width_m: 0.40\n    half_height_m: 0.50\n' +
      '  "low hard":\n    from_forehand_wall_m: 0.50\n    height_m: 1.10\n    half_width_m: 0.30\n    half_height_m: 0.35\n',
  );
});

test("names that YAML would misread are quoted, and blank names are left out", () => {
  assert.match(toYaml([{ ...deep, name: "yes" }]), /^targets:\n {2}"yes":/);
  assert.match(toYaml([{ ...deep, name: "1" }]), /^targets:\n {2}"1":/);
  assert.match(toYaml([{ ...deep, name: 'say "hi"' }]), /"say \\"hi\\"":/);
  assert.equal(toYaml([{ ...deep, name: "   " }]), "");
  assert.equal(cleanName("a\nb\tc  "), "a b c");
});

test("a target stays on the wall and its box reaches above the tin", () => {
  const t = onWall({ ...deep, x_m: -1, y_m: 9 });
  assert.equal(t.x_m, 0);
  assert.equal(t.y_m, 4.57);
  const low = onWall({ ...deep, y_m: 0 });
  assert.ok(drawnBox(low).top_m > 0.63);
  assert.equal(drawnBox({ ...deep, y_m: 0.9 }).bottom_m, 0.63);
});

test("the remembered state is read back safely", () => {
  assert.deepEqual(parseSaved(null), EMPTY);
  assert.deepEqual(parseSaved("not json"), EMPTY);
  assert.deepEqual(parseSaved('{"blocks":[{"name":3}]}'), EMPTY);
  const s = parseSaved(JSON.stringify({ blocks: [deep, { ...deep, name: "B2", ...TIGHT_BOX }], current: 7, hand: "left" }));
  assert.equal(s.blocks.length, 2);
  assert.equal(s.current, 1);
  assert.equal(s.hand, "left");
});

test("words and names", () => {
  assert.equal(describe(deep), "0.40 m from the forehand side wall, 2.28 m high (0.50 m above the service line)");
  assert.equal(nextName([deep, { ...deep, name: "B1" }]), "B2");
});
