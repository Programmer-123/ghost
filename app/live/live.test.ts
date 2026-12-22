// node --import jiti/register --test app/live/*.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { LM, type Spot } from "../swing/measure";
import { SwingFinder } from "./finder";
import { GAPS, GIVE_UP, QUIET, Session, WITH_CUES, goalFrom, type Say } from "./session";
import { CHOICES, START, decodeSetup, encodeSetup, lastTime, parseMemory, type Setup } from "./setup";
import { SMALL, moved, type Small } from "./still";
import { ASK_MS, Asking, standing } from "./stand";
import { heard } from "./words";

const LEAN: Setup = { what: "lean3d", way: "more", cue: "Lean over a little more.", hand: "right", from: "Sam" };

/** The same "random" numbers every run. */
function dice(seed: number) {
  let s = seed;
  const flat = () => ((s = (s * 1664525 + 1013904223) >>> 0) + 0.5) / 2 ** 32;
  return (mid: number, sd: number) => mid + sd * Math.sqrt(-2 * Math.log(flat())) * Math.cos(2 * Math.PI * flat());
}
/** Plays a whole practice; `at(phase, swing)` is how the player swings. */
function play(s: Session, at: (phase: Session["phase"], n: number) => number) {
  const said: { n: number; say: Say["say"]; phase: Session["phase"] }[] = [];
  for (let n = 1; s.phase !== "done"; n += 1) {
    assert.ok(n < 200, "a practice always ends");
    const phase = s.phase;
    for (const x of s.swing(1, { value: at(phase, n) })) if (x.say !== "read") said.push({ n, say: x.say, phase });
  }
  return said;
}

// ---- the practice --------------------------------------------------------------------------------------------------

test("a player who finds it hears less and less, then nothing, and the change is called", () => {
  const roll = dice(1), s = new Session(LEAN);
  const said = play(s, (phase) => roll(phase === "first" ? 8 : 24, 2));
  assert.deepEqual(said.map((x) => x.say), ["practice", "there", "there", "last", "done"]);
  const [first, second] = said.filter((x) => x.say === "there");
  assert.equal(first.n - QUIET.want, GAPS[0]);
  assert.equal(second.n - first.n, GAPS[1]);
  const r = s.result();
  assert.ok(r.real && r.by! > 12);
  assert.equal(r.first.length + r.last.length, 2 * QUIET.want);
});

test("a player who can't find it stops being nagged", () => {
  const roll = dice(2), s = new Session(LEAN);
  const said = play(s, () => roll(8, 2));
  assert.equal(said.filter((x) => x.say === "cue").length, GIVE_UP - 1);
  assert.equal(said.at(-1)!.say, "done");
  assert.ok(said.at(-2)!.n <= QUIET.want + GIVE_UP * GAPS[0]);
  assert.equal(s.result().real, false);
});

test("nothing is said about the swing in the quiet parts", () => {
  const roll = dice(3), s = new Session(LEAN);
  for (const x of play(s, () => roll(8, 2))) if (x.phase !== "practice") assert.ok(["practice", "done"].includes(x.say));
});

test("a player who changed nothing is seldom told they have it, steady or not, and is seldom called changed", () => {
  for (const [what, sd] of [["lean3d", 2.3], ["lean3d", 8], ["knee", 14]] as const) {
    const roll = dice(sd * 100);
    let there = 0, checks = 0, real = 0;
    for (let i = 0; i < 600; i += 1) {
      const s = new Session({ ...LEAN, what });
      play(s, () => roll(20, sd));
      there += s.checks.filter(Boolean).length;
      checks += s.checks.length;
      real += Number(s.result().real);
    }
    assert.ok(there / checks < 0.15, `${what} ${sd}: "there" ${there} of ${checks}`);
    assert.ok(real / 600 < 0.06, `${what} ${sd}: called real ${real} of 600`);
  }
});

test("less is less: the goal is on the right side", () => {
  const first = [30, 31, 29, 30, 32, 30, 28, 30];
  assert.ok(goalFrom(first, { what: "lean3d", way: "less" }).line <= 20);
  assert.ok(goalFrom(first, { what: "lean3d", way: "more" }).line >= 40);
});

test("a ball picked up the other way isn't a swing", () => {
  const s = new Session(LEAN);
  for (let i = 0; i < QUIET.want; i += 1) s.swing(1, { value: 8 });
  assert.equal(s.phase, "practice");
  assert.deepEqual(s.swing(-1, { value: 40 }), []);
  assert.equal(s.progress.done, 0);
});

test("swings that can't be read are explained once, not swing by swing", () => {
  const s = new Session(LEAN);
  const said = Array.from({ length: 11 }, () => s.swing(1, { why: "plane" })).flat();
  assert.deepEqual(said, [{ say: "unseen", why: "plane" }]);
  assert.match(heard(said[0], LEAN).words, /side on/);
});

test("asking works only once there are enough swings to answer from", () => {
  const s = new Session(LEAN);
  assert.equal(s.ask(), null);
  for (let i = 0; i < QUIET.want; i += 1) s.swing(1, { value: 8 + (i % 2) });
  assert.deepEqual(s.ask(), { say: "wait" });
  for (let i = 0; i < 3; i += 1) s.swing(1, { value: 30 });
  assert.deepEqual(s.ask(), { say: "there" });
});

test("a knocked phone starts it all again, and skipping goes to the quiet swings", () => {
  const s = new Session(LEAN);
  for (let i = 0; i < QUIET.want + 2; i += 1) s.swing(1, { value: 8 });
  assert.equal(s.progress.of, WITH_CUES);
  assert.deepEqual(s.skip(), { say: "last", stopped: false });
  s.restart();
  assert.deepEqual([s.phase, s.goal, s.progress.done], ["first", null, 0]);
});

test("no number is ever spoken", () => {
  const all: Say[] = [{ say: "there" }, { say: "cue" }, { say: "practice" }, { say: "last", stopped: true }, { say: "last", stopped: false }, { say: "wait" }, { say: "done" }];
  for (const c of CHOICES) for (const x of all) assert.doesNotMatch(heard(x, { ...START, ...c }).words, /\d/);
});

// ---- the link and what is kept --------------------------------------------------------------------------------------

test("a setup survives its link, accents and all", () => {
  for (const c of CHOICES) {
    const s: Setup = { what: c.what, way: c.way, cue: "Plie le genou, José 🎾", hand: "left", from: "Zoë" };
    assert.deepEqual(decodeSetup(encodeSetup(s)), s);
  }
});

test("a broken or odd link is refused, and a long one is cut", () => {
  const code = (v: unknown) => Buffer.from(JSON.stringify(v)).toString("base64url");
  for (const bad of ["", "!!", "abc", code({}), code([2, 0, 1, 0, "x", ""]), code([1, 9, 1, 0, "x", ""]), code([1, "__proto__", 1, 0, "x", ""]), "A".repeat(5000)]) assert.equal(decodeSetup(bad), null, bad.slice(0, 20));
  assert.equal(decodeSetup(code([1, 0, 1, 0, "x".repeat(400), ""]))!.cue.length, 60);
  assert.equal(decodeSetup(code([1, 0, 1, 0, 7, {}]))!.cue, CHOICES[0].cue);
});

test("what this phone keeps comes back, and rubbish doesn't", () => {
  const past = { at: 5, what: "lean3d", way: "more", hand: "right", before: 8, after: 20, real: true } as const;
  const m = parseMemory(JSON.stringify({ setup: LEAN, past: [past, null, { at: "x" }, { ...past, what: "grip" }] }));
  assert.deepEqual(m, { setup: LEAN, past: [past] });
  assert.deepEqual(lastTime(m, LEAN), past);
  assert.equal(lastTime(m, { ...LEAN, way: "less" }), undefined);
  // Kept while the lean was read off the flat picture: the setup carries on, and those numbers aren't put beside today's.
  for (const name of ["lean", "bodyLean"]) assert.deepEqual(parseMemory(JSON.stringify(m).replaceAll("lean3d", name)), { setup: LEAN, past: [] }, name);
  // A link sent before then holds the lean's place in the list.
  assert.equal(decodeSetup(Buffer.from(JSON.stringify([1, 1, 1, 0, "Lean over", ""])).toString("base64url"))!.what, "lean3d");
  for (const raw of [null, "{", "7", '{"setup":{"what":"grip"}}']) assert.deepEqual(parseMemory(raw), { setup: null, past: [] });
});

// ---- the camera ----------------------------------------------------------------------------------------------------

/** A body standing side on; `hand` is where the racket hand is from the shoulders, in torso lengths, up positive. */
function body(u = 0.2, v = -0.6, x = 0.5, over: Partial<Record<number, Partial<Spot>>> = {}): Spot[] {
  const p: Spot[] = Array.from({ length: 33 }, () => ({ x, y: 0.5, v: 0.99 }));
  const put = (i: number, dx: number, y: number) => { p[i] = { x: x + dx, y, v: 0.99 }; };
  put(LM.nose, 0, 0.22);
  for (const i of [LM.lShoulder, LM.rShoulder]) put(i, 0, 0.3);
  for (const i of [LM.lHip, LM.rHip]) put(i, 0, 0.5);
  for (const i of [LM.lAnkle, LM.rAnkle]) put(i, 0, 0.8);
  put(LM.lElbow, 0, 0.4); put(LM.lWrist, 0, 0.5);
  put(LM.rWrist, u * 0.2, 0.3 - v * 0.2);
  for (const [i, o] of Object.entries(over)) p[Number(i)] = { ...p[Number(i)], ...o };
  return p;
}
/** Follows a hand that goes across in `ms`, starting at 1 s. Returns the swings found. */
function follow(ms: number, { fps = 30, way = 1, jumpAt = -1 } = {}) {
  const f = new SwingFinder("right"), found = [];
  for (let t = 0; t < 3000; t += 1000 / fps) {
    const k = Math.min(1, Math.max(0, (t - 1000) / ms)), got = f.push(t, body(way * (-0.9 + 1.8 * k), 0.4 - 1.2 * Math.sin(Math.PI * Math.min(k, 0.6) / 1.2), jumpAt >= 0 && t > jumpAt ? 0.9 : 0.5), 1);
    if (got) found.push(got);
  }
  return found;
}

test("one quick swing is found once, near its hit, at 60, 30 and 15 pictures a second and both ways", () => {
  for (const fps of [60, 30, 15]) for (const way of [1, -1]) {
    const found = follow(250, { fps, way });
    assert.equal(found.length, 1, `${fps} ${way}`);
    assert.equal(found[0].way, way);
    assert.ok(Math.abs(found[0].t - 1212) < 60, `${fps}: ${found[0].t}`);
  }
});

test("a slow reach isn't a swing, nor is a tracker that jumps to somebody else in the middle of one", () => {
  assert.equal(follow(1200).length, 0);
  assert.equal(follow(250, { jumpAt: 1150 }).length, 0);
});

test("where the player stands", () => {
  assert.equal(standing(null), "none");
  assert.equal(standing(body()), "ok");
  assert.equal(standing(body(0, 0, 0.05)), "edge");
  assert.equal(standing(body(0, 0, 0.5, { [LM.lAnkle]: { y: 0.45 }, [LM.rAnkle]: { y: 0.45 } })), "far");
  assert.equal(standing(body(0, 0, 0.5, { [LM.lAnkle]: { v: 0.1 }, [LM.rAnkle]: { v: 0.1 } })), "feet");
  assert.equal(standing(body(0, 0, 0.5, { [LM.nose]: { y: 0.01 } })), "close");
});

test("a hand held up asks once; a passing hand doesn't", () => {
  const up = body(0.2, -0.6, 0.5, { [LM.lWrist]: { y: 0.1 }, [LM.lElbow]: { y: 0.2 } });
  const a = new Asking("right");
  let asked = 0;
  for (let t = 0; t < 3000; t += 33) asked += Number(a.push(t, up));
  assert.equal(asked, 1);
  const b = new Asking("right");
  for (let t = 0; t < 3000; t += 33) assert.equal(b.push(t, t % 1000 < ASK_MS / 2 ? up : body()), false);
});

test("a shifted picture is a moved phone; a brighter one, a blank one or the same one isn't", () => {
  const roll = dice(9), W = SMALL.w + 20, wall = Array.from({ length: W * (SMALL.h + 20) }, () => roll(120, 40));
  const cut = (dx: number, dy: number, light = 0): Small => Float32Array.from({ length: SMALL.w * SMALL.h }, (_, i) => wall[(Math.floor(i / SMALL.w) + 10 + dy) * W + (i % SMALL.w) + 10 + dx] + light);
  const me = [{ x0: 0.4, x1: 0.6, y0: 0.2, y1: 0.95 }];
  assert.equal(moved(cut(0, 0), cut(4, 1), me), true);
  assert.equal(moved(cut(0, 0), cut(0, 0, 30), me), false);
  const blank: Small = new Float32Array(SMALL.w * SMALL.h);
  assert.equal(moved(blank, blank, me), false);
});
