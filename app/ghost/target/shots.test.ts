// Squash shot types on the target page: the snippet's shot form, the remembered state, and which parts each camera
// spot sees. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/ghost/target/*.test.ts
// The targets are made-up settings and the presets ASSUMED; the coverage counts are PREDICTED by the pinhole copy,
// and must match services/targetmode/tests/test_shots.py's EXPECTED (placement's own model, run by Python).

import assert from "node:assert/strict";
import { test } from "node:test";
import { SHOTS, SPOTS, cover, floorPoints, inView, presetSeen, spotOfId, wallPoints, withParts, withShot } from "./shots";
import { STANDARD_BOX, parseSaved, partsOf, spotOf, toYaml, type Target } from "./target";

const plain: Target = { name: "deep", x_m: 0.4, y_m: 2.28, ...STANDARD_BOX };

test("a block with no shot writes exactly the old entry, and no camera_spot", () => {
  assert.equal(
    toYaml([plain], "centre-back-wall"),
    "targets:\n  deep:\n    from_forehand_wall_m: 0.40\n    height_m: 2.28\n    half_width_m: 0.40\n    half_height_m: 0.50\n",
  );
});

test("a shot block writes targetmode's shot form after camera_spot", () => {
  const cross = withParts(withShot({ ...plain, name: "cross" }, "cross-court-drive"), ["wall", "floor"]);
  const drop = withShot({ ...plain, name: "drop" }, "drop");
  assert.deepEqual(partsOf(drop), ["floor"]);
  assert.equal(
    toYaml([cross, drop, plain], "centre-back-wall"),
    "camera_spot: centre-back-wall\ntargets:\n" +
      "  cross:\n    shot: cross-court-drive\n    wall:\n      from_forehand_wall_m: 3.60\n      height_m: 1.90\n" +
      "      half_width_m: 0.50\n      half_height_m: 0.50\n    floor:\n      from_forehand_wall_m: 5.60\n" +
      "      from_front_wall_m: 7.20\n      half_width_m: 0.80\n      half_length_m: 1.00\n" +
      "  drop:\n    shot: drop\n    floor:\n      from_forehand_wall_m: 0.50\n      from_front_wall_m: 1.00\n" +
      "      half_width_m: 0.50\n      half_length_m: 0.70\n" +
      "  deep:\n    from_forehand_wall_m: 0.40\n    height_m: 2.28\n    half_width_m: 0.40\n    half_height_m: 0.50\n",
  );
  assert.ok(toYaml([cross], "none").startsWith("targets:\n  cross:\n    shot: cross-court-drive"));
});

test("old remembered state loads as before; a shot block and the spot are read back safely", () => {
  const old = parseSaved(JSON.stringify({ blocks: [plain], current: 0, hand: "right" }));
  assert.equal(old.blocks[0].shot, undefined);
  assert.equal(spotOf(old), "centre-back-wall");
  const lob = withParts(withShot({ ...plain, name: "lob" }, "lob"), ["wall", "floor"]);
  const s = parseSaved(JSON.stringify({ blocks: [lob, { ...plain, shot: "smash" }], spot: "backhand-corner", hand: "left" }));
  assert.equal(s.blocks[0].shot, "lob");
  assert.deepEqual(s.blocks[0].parts, ["wall", "floor"]);
  assert.deepEqual(s.blocks[0].floor, { x_m: 0.6, z_m: 9, half_width_m: 0.6, half_length_m: 0.75 });
  assert.equal(s.blocks[1].shot, undefined);
  assert.equal(s.spot, "backhand-corner");
  assert.equal(parseSaved(JSON.stringify({ blocks: [lob], spot: "roof" })).spot, undefined);
  const noFloor = parseSaved(JSON.stringify({ blocks: [{ ...lob, floor: { x_m: "a" } }] }));
  assert.deepEqual(noFloor.blocks[0].parts, ["wall"]);
});

// (front-wall box, floor zone) points in view of 9 for each preset: services/targetmode/tests/test_shots.py EXPECTED
const EXPECTED: Record<string, Record<string, [number, number]>> = {
  "centre-back-wall": { "straight-drive": [9, 9], "cross-court-drive": [9, 9], drop: [9, 9], boast: [9, 9], lob: [0, 2], "volley-drive": [9, 9], "volley-drop": [9, 9] },
  "backhand-corner": { "straight-drive": [6, 9], "cross-court-drive": [6, 5], drop: [9, 9], boast: [9, 9], lob: [0, 6], "volley-drive": [6, 9], "volley-drop": [9, 9] },
};

test("each preset's coverage at the two spots matches placement's model, for either hand", () => {
  for (const hand of ["right", "left"] as const) {
    for (const spot of SPOTS) {
      for (const s of SHOTS) {
        const t = withShot({ ...plain, name: s.id }, s.id);
        const w = cover(spot, hand, t, "wall");
        const f = cover(spot, hand, t, "floor");
        assert.deepEqual([w?.n_in, f?.n_in], EXPECTED[spot.id][s.id], `${hand} ${spot.id} ${s.id}`);
        assert.equal(w?.n, 9);
      }
    }
  }
});

test("a part out of view says why, in the report's words", () => {
  const centre = spotOfId("centre-back-wall")!;
  const lob = withShot({ ...plain, name: "lob" }, "lob");
  const w = cover(centre, "right", lob, "wall")!;
  assert.equal(w.scored, false);
  assert.equal(w.why, "all of the front-wall box is out of view from the centre back-wall spot, so a front-wall point there would never be found and the count would lean");
  assert.match(cover(centre, "right", lob, "floor")!.why, /^most of the floor zone is out of view/);
  const corner = spotOfId("backhand-corner")!;
  const straight = withShot({ ...plain, name: "s" }, "straight-drive");
  assert.match(cover(corner, "right", straight, "wall")!.why, /^part of the front-wall box \(its top\) is out of view/);
  assert.equal(presetSeen(centre, "right", SHOTS.find((s) => s.id === "lob")!), false);
  assert.equal(presetSeen(centre, "right", SHOTS.find((s) => s.id === "boast")!), true);
});

test("the grids are 3 x 3 over the box as drawn and the zone, and a point behind the lens is never in view", () => {
  const t = withShot({ ...plain, name: "s" }, "straight-drive");
  assert.equal(wallPoints(t).length, 9);
  assert.deepEqual(wallPoints(t)[0], [0.4, 1.28, 0]);
  assert.deepEqual(floorPoints(t.floor!)[8], [1, 0, 8.2]);
  assert.deepEqual(inView(SPOTS[0], "right", [[3.2, 1, 9.75]]), [false]);
});
