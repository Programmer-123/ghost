import assert from "node:assert/strict";
import { test } from "node:test";
import { actor, type Act } from "./actor";
import { FULL, FINISH_MS, Shape } from "./shape";
import { BodyReader, framing, raisedHand, type Hand } from "./swing";

const A = 4 / 3;
/** A dozen swings 2.6 s apart, seen by a camera at the given rate. */
function watch(act: Act & { fps?: number }) {
  const { fps = 30, hand = "right" } = act, see = actor(act), body = new BodyReader(), shape = new Shape(hand as Hand), hits = Array.from({ length: 12 }, (_, i) => 1500 + i * 2600 + ((i * 37) % 33));
  const found: { off: number; late: number; up: boolean }[] = [], ends: number[] = []; let last = 0, extra = 0;
  for (let t = 0; t < hits[11] + 1200; t += 1000 / fps) {
    const near = hits.reduce((a, b) => (Math.abs(b - t) < Math.abs(a - t) ? b : a)), pass = shape.push(body.read(t, see(t, t - near), A)!);
    if (pass) { const h = hits.reduce((a, b) => (Math.abs(b - pass.at) < Math.abs(a - pass.at) ? b : a)); if (Math.abs(pass.at - h) < 200) found.push({ off: pass.at - h, late: t - h, up: shape.up(h - 720, h - 470) }); else extra++; last = h; }
    if (last && t > last + FINISH_MS) { ends.push(shape.finish(last + 40, last + FINISH_MS)!); last = 0; }
  }
  return { found, ends, extra, worst: Math.max(...found.map((f) => Math.abs(f.off))), late: Math.max(...found.map((f) => f.late)) };
}

test("every swing is found once, close to the moment it met the ball, from 60 down to 15 pictures a second, either hand", () => {
  for (const hand of ["right", "left"] as const) for (const fps of [60, 30, 20, 15]) {
    const r = watch({ fps, hand }); assert.equal(r.found.length, 12, `${hand} ${fps} fps found ${r.found.length}`); assert.equal(r.extra, 0);
    assert.ok(r.worst < 40, `${hand} ${fps} fps: ${r.worst.toFixed(0)} ms off`); assert.ok(r.late < 60, `${fps} fps: known ${r.late.toFixed(0)} ms after`);
  }
});

test("a hand that stays low, or stops at the ball, is told from one that goes up and through", () => {
  const good = watch({}), low = watch({ up: false }), stop = watch({ through: false });
  assert.ok(good.found.every((f) => f.up) && good.ends.every((e) => e >= FULL)); assert.equal(good.ends.length, 12);
  assert.ok(low.found.length === 12 && low.found.every((f) => !f.up)); assert.ok(stop.ends.every((e) => e < 0.4), stop.ends.join(" "));
});

test("standing still, wandering about or holding a hand up is not a swing", () => {
  const see = actor({ noise: 0.008 }), body = new BodyReader(), shape = new Shape("right"); let found = 0;
  for (let t = 0; t < 20_000; t += 33) if (shape.push(body.read(t, see(t, -5000, { dx: Math.sin(t / 900) * 0.12, raise: t > 12_000 ? "right" : null }), A)!)) found++;
  assert.equal(found, 0);
});

test("raised hands and standing places are told apart", () => {
  const see = actor(); for (const raise of ["left", "right", "both", null] as const) assert.equal(raisedHand(see(0, -5000, { raise })), raise);
  assert.equal(framing(see(0, -5000), A), "ok"); assert.equal(framing(null, A), "none"); assert.equal(framing(actor({ torso: 0.5 })(0, -5000), A), "close"); assert.equal(framing(actor({ torso: 0.07 })(0, -5000), A), "far"); assert.equal(framing(see(0, -5000, { dx: 0.36 }), A), "edge");
});
