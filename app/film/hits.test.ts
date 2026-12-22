// Golf and tennis among voices, on made-up sound. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS='{"@/":"'$PWD'/"}' node --import jiti/register --test app/film/*.test.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import { REACH, momentsOf, shotsIn, type Moment } from "./hits";
import { impactsIn } from "./impacts";
import { dice, hearing, practice, type Noise } from "./make-sound";
import { findingFor } from "./session";

const RATE = 24_000;
const ONE = { clips: [{ clip: 0, shift: 0, rate: 1, by: null }] };
const heard = (x: Float32Array) => momentsOf(ONE, [impactsIn(x)]);
/** Someone talking: each word starts hard, is made of low notes and some breath, and carries on. */
function talk(x: Float32Array, words: readonly number[], loud: number, r: () => number) {
  for (const t of words) {
    const hz = 110 + 60 * r();
    for (let i = 0; i < 0.35 * RATE; i += 1) {
      const s = i / RATE;
      const shape = Math.min(1, s / 0.004) * Math.min(1, (0.35 - s) / 0.1);
      let v = 0.5 * (r() - 0.5);
      for (let k = 2; k < 20; k += 1) v += Math.sin(2 * Math.PI * hz * k * s) / k;
      x[Math.round(t * RATE) + i] += loud * shape * v;
    }
  }
  return x;
}
/** A club or a racket, and someone near the phone who talks between every shot, louder than the hit. */
function lesson(every: number, seed: number) {
  const r = dice(seed);
  const hits = Array.from({ length: 10 }, (_, i) => 3 + every * i + r());
  const p: Noise[] = hits.map((t) => ({ t, loud: 0.12, ring: 0.005, hz: 3200 }));
  const x = hearing(p, { from: 0, seconds: 5 + every * 10, echo: 0.1 }, r);
  return { hits, x: talk(x, hits.flatMap((t) => [t + 0.45 * every, t + 0.45 * every + 0.5]), 0.5, r) };
}
const at = (stops: readonly Moment[], hits: readonly number[]) => hits.filter((t) => stops.some((s) => Math.abs(s.t - t) < 0.03)).length;

test("in golf and tennis a quiet hit is found between louder words, and the words aren't stops", () => {
  for (const [sport, every] of [["golf", 9], ["tennis", 5]] as const) {
    const { hits, x } = lesson(every, 11);
    const stops = shotsIn(heard(x), findingFor(sport));
    assert.equal(at(stops, hits), 10, sport);
    assert.equal(stops.length, 10, sport);
  }
});

test("squash, other and the swing page go by loudness alone, as they did", () => {
  const { hits, x } = lesson(9, 11);
  const moments = heard(x);
  for (const f of [findingFor("squash"), findingFor("other"), { apart: 1.5, reach: REACH.usual }]) {
    assert.ok(!f.struck);
    // The words are louder, so by loudness they are what is stopped at.
    assert.ok(shotsIn(moments, f).length - at(shotsIn(moments, f), hits) >= 10);
  }
  assert.deepEqual([findingFor("squash").apart, findingFor("other").apart], [1.1, 1.1]);
  // Nothing about how a sound starts or stops reaches the squash rule.
  const balls = heard(hearing(practice(dice(61), 20), { from: 0, seconds: 100 }, dice(62)));
  assert.deepEqual(shotsIn(balls, findingFor("squash")).map((m) => m.t), shotsIn(balls.map((m) => ({ ...m, jump: 0, fall: 0 })), findingFor("squash")).map((m) => m.t));
});

test("asking for more shots keeps every one already found", () => {
  for (const sport of ["golf", "tennis"] as const) {
    const moments = heard(lesson(sport === "golf" ? 9 : 5, 12).x);
    let had: Moment[] = [];
    for (let reach: number = REACH.usual; reach <= REACH.most; reach += REACH.step) {
      const now = shotsIn(moments, findingFor(sport, reach));
      assert.ok(had.every((m) => now.some((n) => n.t === m.t)), `${sport} at ${reach}`);
      had = now;
    }
  }
});

test("when nothing sounds like a hit, the loudest sounds are offered rather than nothing", () => {
  const r = dice(13);
  const x = talk(hearing([], { from: 0, seconds: 20 }, r), [4, 12], 0.5, r);
  const moments = heard(x);
  assert.ok(moments.length > 0);
  assert.deepEqual(shotsIn(moments, findingFor("golf")), shotsIn(moments, { ...findingFor("golf"), struck: false }));
  assert.ok(shotsIn(moments, findingFor("golf")).length > 0);
});

test("in a hard room, where hits ring on as long as voices, they are still found", () => {
  const r = dice(14);
  const hits = Array.from({ length: 12 }, (_, i) => 3 + 5 * i + r());
  // The ring of the room under each hit: low, and slow to die.
  const p = hits.flatMap((t): Noise[] => [{ t, loud: 0.5, ring: 0.006, hz: 3000 }, { t: t + 0.004, loud: 0.3, ring: 0.2, hz: 500 }]);
  // Two dry knocks on the phone's stand, which don't ring.
  const dry = [5.6, 30.7].map((t): Noise => ({ t, loud: 0.3, ring: 0.004, hz: 1500 }));
  const moments = heard(hearing([...p, ...dry], { from: 0, seconds: 66, echo: 0.2 }, r));
  assert.ok(dry.every((d) => moments.some((m) => Math.abs(m.t - d.t) < 0.03 && m.jump >= 12 && m.fall >= 4)));
  assert.ok(hits.filter((t) => moments.some((m) => Math.abs(m.t - t) < 0.03 && m.fall < 4)).length >= 10);
  for (const sport of ["golf", "tennis"] as const) assert.equal(at(shotsIn(moments, findingFor(sport)), hits), 12, sport);
});
