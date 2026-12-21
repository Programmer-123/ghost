import assert from "node:assert/strict";
import { test } from "node:test";
import { actor, type Act } from "./actor";
import { EARLY_MS, LATE_MS } from "./rally";
import { framing, raisedHand, SwingFinder, type Hand } from "./swing";

const A = 4 / 3;
/**
 * Swings every 2.2 s, seen by a camera at the given rate. As in the game, only what is found while a ball is in reach
 * counts and is learned from: the arm going back and coming home again are movements too, but no ball is there for them.
 */
function watch(act: Act & { fps?: number; count?: number; usual?: number }) {
  const { fps = 30, count = 12, hand = "right" } = act, see = actor(act), finder = new SwingFinder(hand as Hand, act.usual ?? 0), peaks = Array.from({ length: count }, (_, i) => 1500 + i * 2200 + (i * 37) % 33);
  const found: { at: number; seenAt: number; height: number; rose: number | null }[] = []; let rose: number | null = null, lost = 0;
  for (let t = 0; t < peaks[count - 1] + 1200; t += 1000 / fps) {
    const near = peaks.reduce((a, b) => (Math.abs(b - t) < Math.abs(a - t) ? b : a)), r = finder.push(t, see(t, t - near), A);
    if (r.rise) { if (rose !== null) lost++; rose = t; }
    if (r.swing) { if (r.swing.at - near > -EARLY_MS && r.swing.at - near < LATE_MS) { found.push({ ...r.swing, rose }); finder.learn(r.swing.speed); } rose = null; }
  }
  const errors = peaks.map((p) => found.map((f) => f.at - p).sort((a, b) => Math.abs(a) - Math.abs(b))[0]).filter((e) => Math.abs(e) < 320);
  const mean = errors.reduce((a, b) => a + b, 0) / errors.length, spread = Math.sqrt(errors.reduce((a, b) => a + (b - mean) ** 2, 0) / errors.length);
  return { found, hits: errors.length, extra: found.length - errors.length, mean, spread, lost };
}

test("full swings are all found, once each, at a steady moment, from 60 down to 20 pictures a second", () => {
  for (const fps of [60, 30, 20]) {
    const r = watch({ fps });
    assert.equal(r.hits, 12, `${fps} fps found ${r.hits}`); assert.ok(r.extra <= 1, `${fps} fps: ${r.extra} extra`);
    assert.ok(r.spread < 40, `${fps} fps: spread ${r.spread.toFixed(0)} ms`); assert.equal(r.lost, 0);
  }
});

test("a small slow swing counts too, and so does a left hand", () => {
  for (const act of [{ size: 0.45 }, { size: 0.6, hand: "left" as Hand }, { hand: "left" as Hand }, { torso: 0.14, noise: 0.002 }]) {
    const r = watch(act); assert.ok(r.hits >= 11, `${JSON.stringify(act)} found ${r.hits}`); assert.ok(r.extra <= 2, `${JSON.stringify(act)}: ${r.extra} extra`); assert.ok(r.spread < 45);
  }
});

test("once it knows you, it speaks before the swing has peaked and corrects itself after", () => {
  const { found } = watch({ fps: 30 }), told = found.slice(3).filter((f) => f.rose !== null);
  assert.ok(told.length >= 6, `${told.length} of ${found.length - 3} spoken early`);
  for (const f of told) assert.ok(f.rose! < f.seenAt);
});

test("standing, swaying and drifting about is not a swing", () => {
  const see = actor({ noise: 0.006 }), f = new SwingFinder("right", 9); let n = 0;
  for (let t = 0; t < 40_000; t += 33) if (f.push(t, see(t, -5000, { dx: 0.12 * Math.sin(t / 1300) }), A).swing) n++;
  assert.equal(n, 0);
});

test("nobody in the picture, or a jump after a gap, makes no swing", () => {
  const see = actor(), f = new SwingFinder("right");
  assert.deepEqual(f.push(0, null, A), { body: null, rise: null, swing: null });
  f.push(100, see(100, -5000), A); assert.equal(f.push(900, see(900, 0), A).swing, null);
});

test("framing says what to do, and a raised hand is the player's own", () => {
  const at = (o: Act, now: Act = {}) => framing(actor(o)(0, -5000, now), A);
  assert.equal(at({}), "ok"); assert.equal(at({ torso: 0.7 }), "close"); assert.equal(at({ torso: 0.05 }), "far"); assert.equal(at({}, { dx: 0.42 }), "edge"); assert.equal(at({}, { dy: -0.2 }), "top"); assert.equal(framing(null, A), "none");
  const up = (raise: Hand | "both" | null) => raisedHand(actor()(0, -5000, { raise }));
  assert.equal(up("right"), "right"); assert.equal(up("left"), "left"); assert.equal(up("both"), "both"); assert.equal(up(null), null);
});
