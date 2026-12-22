import assert from "node:assert/strict";
import { test } from "node:test";
import { canMove, heldBack, leftOut, twoPeople, type LeftOut, type SeenIn } from "./alone";
import { LM, type Pose, type Spot } from "./measure";

/** A body with its hips at (x, y), in picture heights, and a torso `torso` long. */
function body(t: number, x: number, y: number, torso: number, aspect: number): Pose {
  const p: Spot[] = Array.from({ length: 33 }, () => ({ x: x / aspect, y, v: 1 }));
  for (const i of [LM.lShoulder, LM.rShoulder]) p[i] = { x: x / aspect, y: y - torso, v: 1 };
  return { t, p };
}
/** One hit's pictures, 33 ms apart: `path` says where the hips are in each, or null for nobody, or "two" for two people. */
function clip(paths: (number | null | "two")[][], { torso = 0.14, aspect = 16 / 9, each = 33 } = {}): SeenIn {
  const pictures: { t: number; hit: number; people: number; look: number }[] = [], played: Pose[] = [];
  paths.forEach((path, hit) => path.forEach((x, i) => {
    const t = hit * 3000 + i * each;
    pictures.push({ t, hit, people: x === null ? 0 : x === "two" ? 2 : 1, look: pictures.length });
    if (x !== null) played.push(body(t, x === "two" ? 0.8 : x, 0.6, torso, aspect));
  }));
  return { aspect, hits: paths.map((_, hit) => hit * 3000 + each), pictures, played };
}
const still = [0.8, 0.805, 0.81, 0.812, 0.815];

test("a player on their own keeps every swing, moving or standing, near the camera or far", () => {
  assert.deepEqual(leftOut(clip([still, still])), []);
  // A lunge as fast as any seen on the clean clips, 5 torso lengths a second, filmed far away, near, and very near.
  for (const torso of [0.07, 0.14, 0.4]) {
    const lunge = [0, 1, 2, 3, 4].map((i) => 0.5 + i * 0.033 * 5 * torso);
    assert.deepEqual(leftOut(clip([lunge], { torso })), []);
    // The same lunge with most of its pictures never read.
    assert.deepEqual(leftOut(clip([[lunge[0], lunge[4]]], { torso, each: 132 })), []);
  }
});

test("two people in one picture leave that swing out, and only that one", () => {
  assert.deepEqual(leftOut(clip([still, [0.8, 0.8, "two", 0.8], still])), [{ hit: 1, why: "two" }]);
});

test("hips that jump to somebody else leave the swing out, however near the camera or many pictures were skipped", () => {
  for (const torso of [0.07, 0.14, 0.4]) {
    const other = 0.5 + 1.5 * torso; // somebody one and a half torso lengths away, about 75 cm
    assert.deepEqual(leftOut(clip([[0.5, 0.5, other, other]], { torso })), [{ hit: 0, why: "jump" }]);
    assert.deepEqual(leftOut(clip([[0.5, null, null, other]], { torso })), [{ hit: 0, why: "jump" }]);
  }
});

/** A standing body, its hips at (x, y) in picture heights. `feet` is how far each foot is from the middle, in torsos: 0.5 standing, 1.2 in a lunge. */
function standing(x: number, y: number, torso: number, aspect: number, feet = 0.5): Spot[] {
  const p: Spot[] = Array.from({ length: 33 }, () => ({ x: x / aspect, y, v: 1 }));
  const put = (i: number, dx: number, dy: number) => { p[i] = { x: (x + dx * torso) / aspect, y: y + dy * torso, v: 1 }; };
  put(LM.nose, 0, -1.5);
  for (const [i, dx, dy] of [[LM.lShoulder, 0.35, -1], [LM.lHip, 0.2, 0], [LM.lKnee, feet * 0.8, 0.9], [LM.lAnkle, feet, 1.8]]) { put(i, dx, dy); put(i + 1, -dx, dy); }
  return p;
}

test("the same player found twice is one person, and somebody beside them is two, near the camera or far", () => {
  for (const aspect of [16 / 9, 9 / 16]) for (const torso of [0.07, 0.14, 0.3]) {
    const player = standing(0.3, 0.5, torso, aspect), at = (dx: number, dy = 0, size = 1) => twoPeople(player, standing(0.3 + dx * torso, 0.5 + dy * torso, torso * size, aspect), aspect);
    assert.equal(at(0), false, "the very same body");
    assert.equal(at(0.3, 0.1, 1.1), false, "found again, a little moved and bigger");
    assert.equal(at(1.5), true, "beside them");
    assert.equal(at(-2, -0.3, 0.8), true, "further back and to the side");
  }
});

test("a coach close behind a player in a lunge isn't counted, but hips that jump to them still leave the swing out", () => {
  const aspect = 16 / 9, torso = 0.14, player = standing(0.8, 0.6, torso, aspect, 1.2), behind = standing(0.8 + 0.7 * torso, 0.6 - 0.15 * torso, torso * 0.9, aspect);
  assert.equal(twoPeople(player, behind, aspect), false);
  const poses = [player, player, behind, behind].map((p, i): Pose => ({ t: i * 33, p }));
  const pictures = poses.map(({ t }, i) => ({ t, hit: 0, people: 1, look: i }));
  assert.deepEqual(leftOut({ aspect, hits: [33], pictures, played: poses }), [{ hit: 0, why: "jump" }]);
  assert.deepEqual(leftOut({ aspect, hits: [33], pictures, played: poses.map((q) => ({ ...q, p: player })) }), [], "and one it never jumps to costs nothing");
});

test("the player walking between one hit and the next is not a jump", () => {
  assert.deepEqual(leftOut(clip([[0.3, 0.3, 0.3], [1.4, 1.4, 1.4]])), []);
});

test("the order the pictures were read in makes no difference", () => {
  const c = clip([[0.5, 0.505, 0.9, 0.905], still]);
  assert.deepEqual(leftOut({ ...c, pictures: [...c.pictures].reverse(), played: [...c.played].reverse() }), leftOut(c));
});

test("a clip is held back at one swing in five once two people were seen, and at one in three on jumps alone", () => {
  const out = (two: number, jump: number): LeftOut[] => [...Array.from({ length: two }, (_, hit) => ({ hit, why: "two" as const })), ...Array.from({ length: jump }, (_, i) => ({ hit: two + i, why: "jump" as const }))];
  assert.equal(heldBack([], 12), false);
  assert.equal(heldBack(out(2, 0), 12), false);
  assert.equal(heldBack(out(3, 0), 12), true);
  assert.equal(heldBack(out(1, 2), 12), true, "both kinds count once two people were seen");
  assert.equal(heldBack(out(1, 0), 5), true);
  assert.equal(heldBack(out(1, 0), 3), true);
  assert.equal(heldBack(out(0, 3), 12), false, "three jumps in twelve, nobody else seen");
  assert.equal(heldBack(out(0, 4), 12), true);
  assert.equal(heldBack(out(0, 1), 3), false, "one jump is never enough by itself");
  assert.equal(heldBack(out(0, 1), 1), true, "but a clip with nothing left has nothing to show");
});

test("the limit grows with the time between pictures", () => {
  assert.ok(canMove(17) < canMove(33) && canMove(33) < canMove(133));
});

test("a swing whose pictures round the hit are all the same one goes, and that never says somebody else was there", () => {
  const c = clip([still, still, still]), frozen = (hit: number, n: number) => ({ ...c, pictures: c.pictures.map((p, i) => (p.hit === hit && i % 5 < n ? { ...p, look: 99 } : p)) });
  assert.deepEqual(leftOut(frozen(1, 4)), [{ hit: 1, why: "same" }]);
  // Two alike beside a different one: a clip that dropped to fewer pictures a second in dim light has those.
  assert.deepEqual(leftOut(frozen(1, 2)), []);
  assert.equal(heldBack([0, 1, 2].map((hit) => ({ hit, why: "same" as const })), 3), false);
});
