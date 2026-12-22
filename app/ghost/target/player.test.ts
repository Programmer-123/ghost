// The player page's own logic: pace moves the drives' wall box, the words, the first visit, and the hand count.
// Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/ghost/target/*.test.ts
// The heights are PREDICTED (pace.json); every tapped ball here is made up.

import assert from "node:assert/strict";
import { test } from "node:test";
import { PACE_IDS, aimFor, hasPace } from "./pace";
import { SHOTS, START, parsePlayer, withFloor, withPace, withParts, withShot, withWall } from "./shots";
import { EMPTY_TALLY, KEEP, before, changeOf, finish, fisher, inOf, mark, openRound, parseTally, percent, targetKey, undo, type Round, type Tally } from "./tally";
import { toYaml, type Target } from "./target";
import { countsWords, floorSize, questionWords, setName, wallWords } from "./words";

const drive = START.blocks[0];

test("harder is lower and deeper is higher, for every drive", () => {
  for (const s of SHOTS.filter((x) => hasPace(x.id))) {
    const zone = withShot(drive, s.id).floor!;
    const [easy, medium, hard] = PACE_IDS.map((p) => aimFor(s.id, p, zone)!.y_m);
    assert.ok(easy > medium && medium > hard, `${s.id}: ${easy} ${medium} ${hard}`);
    assert.ok(aimFor(s.id, "medium", { ...zone, z_m: 8 })!.y_m > aimFor(s.id, "medium", { ...zone, z_m: 6 })!.y_m);
  }
  assert.deepEqual(SHOTS.filter((x) => hasPace(x.id)).map((x) => x.id), ["straight-drive", "cross-court-drive", "volley-drive"]);
  assert.equal(aimFor("drop", "hard", drive.floor!), null);
});

test("the wall box follows pace and landing until the player moves it", () => {
  assert.equal(drive.y_m, aimFor("straight-drive", "medium", drive.floor!)!.y_m);
  const hard = withPace(drive, "hard");
  assert.ok(hard.y_m < drive.y_m);
  assert.ok(withFloor(hard, { z_m: 8.2 }).y_m > hard.y_m);
  const moved = withWall(hard, { y_m: 2 });
  assert.equal(withFloor(moved, { z_m: 8.2 }).y_m, 2);
  assert.notEqual(withPace(moved, "hard").y_m, 2); // picking a pace asks for its guide again
  assert.equal(withFloor(withParts(drive, ["wall", "floor"]), { z_m: 5 }).y_m, drive.y_m); // a box that counts stays put
});

test("a first visit is one straight drive judged by where it lands, and what is remembered comes back", () => {
  assert.deepEqual([drive.shot, drive.pace, drive.parts], ["straight-drive", "medium", ["floor"]]);
  assert.equal(parsePlayer(null), START);
  assert.equal(parsePlayer("not json"), START);
  const kept = { ...START, blocks: [withWall(withPace(drive, "easy"), { y_m: 2.1 })] };
  assert.deepEqual(parsePlayer(JSON.stringify(kept)).blocks, kept.blocks);
  assert.ok(!toYaml([drive]).includes("wall:")); // the guide is never a target the report scores
});

test("words a player can use", () => {
  assert.equal(wallWords(withPace(drive, "hard")), "halfway between the tin and the service line, close to your forehand side wall");
  assert.match(countsWords(drive), /first bounce lands in the floor box/);
  assert.match(questionWords(withParts(drive, ["wall"])), /wall box/);
  assert.equal(floorSize(drive.floor!), "1 m wide and 2 m long");
  assert.deepEqual([setName("B2", 0), setName("", 2), setName("Backhand", 0)], ["Set 2", "Set 3", "Backhand"]);
});

const tapAll = (t: Tally, marks: string, target: Target, at: number) => [...marks].reduce((s, m, i) => mark(s, target, "right", m === "i", at + i), t);
const ten: Tally = { ...EMPTY_TALLY, goal: 10 };

test("a set fills to its goal, closes, and can be undone or stopped early", () => {
  const key = targetKey(drive, "right");
  let t = tapAll(ten, "ioi", drive, 100);
  assert.equal(openRound(t, key)?.marks, "ioi");
  t = undo(t, 100);
  assert.equal(openRound(t, key)?.marks, "io");
  t = tapAll(t, "iiiiiiii", drive, 200);
  assert.equal(t.rounds.length, 1);
  assert.deepEqual([t.rounds[0].done, inOf(t.rounds[0]), percent(t.rounds[0])], [true, 9, 90]);
  assert.equal(openRound(undo(t, 100), key)?.marks.length, 9); // undo reopens a full set
  t = finish(tapAll(t, "oo", drive, 300), 300);
  assert.deepEqual(t.rounds.map((r) => [r.marks.length, r.done]), [[10, true], [2, true]]);
  assert.equal(undo(tapAll(ten, "i", drive, 1), 1).rounds.length, 0); // no empty set is kept
});

test("a set is compared only with the last one at the same target", () => {
  let t = tapAll(ten, "iiiiiooooo", drive, 100);
  t = tapAll(t, "oooooooooo", withPace(drive, "hard"), 200);
  t = tapAll(t, "iiiiiiiiii", drive, 300);
  assert.equal(before(t, t.rounds[2])?.at, 100);
  assert.equal(before(t, t.rounds[1]), undefined);
  assert.notEqual(targetKey(drive, "right"), targetKey(withFloor(drive, { half_width_m: 0.3 }), "right"));
  assert.notEqual(targetKey(drive, "right"), targetKey(drive, "left"));
  // the guide box doesn't count, so moving it is still the same target
  assert.equal(targetKey(drive, "right"), targetKey(withWall(drive, { y_m: 2.4 }), "right"));
});

test("a small change is called luck; the test is Fisher's exact", () => {
  const r = (n_in: number, n: number): Round => ({ at: 0, target: "t", goal: 40, marks: "i".repeat(n_in) + "o".repeat(n - n_in), done: true });
  assert.equal(changeOf(r(18, 40), undefined), "first");
  assert.equal(changeOf(r(18, 40), r(14, 40)), "luck");
  assert.equal(changeOf(r(29, 40), r(14, 40)), "up");
  assert.equal(changeOf(r(14, 40), r(29, 40)), "down");
  // scipy.stats.fisher_exact([[29, 11], [14, 26]]) and ([[8, 2], [1, 5]])
  assert.ok(Math.abs(fisher(29, 40, 14, 40) - 0.001523722777309393) < 1e-6);
  assert.ok(Math.abs(fisher(8, 10, 1, 6) - 0.034965034965034975) < 1e-6);
  assert.equal(fisher(0, 10, 0, 10), 1);
});

test("the remembered count is read back safely", () => {
  const t = tapAll(ten, "iioo", drive, 5);
  assert.deepEqual(parseTally(JSON.stringify(t)), t);
  for (const raw of [null, "x", "[]", "3"]) assert.deepEqual(parseTally(raw), EMPTY_TALLY);
  assert.deepEqual(parseTally(JSON.stringify({ goal: 7, rounds: [{ at: 1, target: "a", marks: "xyz" }, null, { at: "1" }] })), EMPTY_TALLY);
  const many = Array.from({ length: KEEP + 5 }, (_, at) => ({ at, target: "a", goal: 10, marks: "i", done: true }));
  assert.equal(parseTally(JSON.stringify({ goal: 10, rounds: many })).rounds.length, KEEP);
});
