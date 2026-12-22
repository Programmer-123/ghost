// Hearing the balls and putting the phones on one clock, on made-up sound. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS='{"@/":"'$PWD'/"}' node --import jiti/register --test app/film/*.test.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import { momentsOf, shotsIn } from "./hits";
import { RISE_HZ, impactsIn, type Heard } from "./impacts";
import { fft, lineUp, onClip, onTake, sortTakes } from "./line-up";
import { joined } from "./listen";
import { dice, hearing, practice, truth, type Noise, type Phone } from "./make-sound";

const ear = (p: readonly Noise[], phone: Phone, seed: number) => impactsIn(hearing(p, phone, dice(seed)));

test("a sound is placed to within a millisecond", () => {
  const p: Noise[] = [1, 2.5, 4.123].map((t) => ({ t, loud: 0.6, ring: 0.008, hz: 3000 }));
  const { impacts } = ear(p, { from: 0, seconds: 6, metres: 0, echo: 0 }, 1);
  assert.equal(impacts.length, 3);
  impacts.forEach((x, i) => assert.ok(Math.abs(x.t - p[i].t) < 0.001, `${x.t}`));
});

test("equal hits are equally loud and all found, with the faint smear a saved video puts in front of each", () => {
  const r = dice(4);
  const hits = Array.from({ length: 40 }, (_, i) => 2 + i * 2.1 + 0.3 * r());
  const p: Noise[] = hits.flatMap((t) => [
    { t: t - 0.002 - 0.0035 * r(), loud: 0.002 + 0.006 * r(), ring: 0.02, hz: 3000 },
    { t, loud: 0.6, ring: 0.007, hz: 3000 },
  ]);
  for (const hiss of [0.0001, 0.001]) {
    const heard = ear(p, { from: 0, seconds: 90, metres: 0, echo: 0, hiss }, 5);
    const near = (list: readonly { t: number; loud: number }[], t: number) => list.filter((x) => Math.abs(x.t - t) < 0.01);
    const loud = hits.map((t) => near(heard.impacts, t)[0]?.loud ?? -Infinity);
    assert.ok(Math.max(...loud) - Math.min(...loud) < 4, `${Math.min(...loud)} to ${Math.max(...loud)} dB`);
    const stops = shotsIn(momentsOf({ clips: [{ clip: 0, shift: 0, rate: 1, by: null }] }, [heard]), { apart: 1.1, reach: 10 });
    assert.equal(hits.filter((t) => near(stops, t).length === 1).length, 40);
    assert.equal(stops.length, 40);
  }
});

test("silence and steady hiss make no sounds", () => {
  assert.equal(impactsIn(new Float32Array(48_000)).impacts.length, 0);
  assert.equal(ear([], { from: 0, seconds: 20, hiss: 0.05 }, 2).impacts.length, 0);
});

test("the fourier transform goes there and back", () => {
  const r = dice(3);
  const [re, im] = [Float64Array.from({ length: 64 }, r), Float64Array.from({ length: 64 }, r)];
  const [a, b] = [re.slice(), im.slice()];
  fft(a, b);
  fft(a, b, true);
  re.forEach((v, i) => assert.ok(Math.abs(v - a[i]) < 1e-12 && Math.abs(im[i] - b[i]) < 1e-12));
});

test("two phones started apart, at different distances, are lined up to well inside one picture", () => {
  for (const seed of [11, 12, 13, 14]) {
    const p = practice(dice(seed), 12, 6);
    const a: Phone = { from: 0, seconds: 60, metres: 2, ppm: 12 };
    const b: Phone = { from: 4.37, seconds: 50, metres: 9, gain: 0.3, hiss: 0.006, ppm: -15, echo: 0.6 };
    const got = lineUp(ear(p, a, seed), ear(p, b, seed + 100));
    const want = truth(a, b);
    assert.ok(got.sure, JSON.stringify(got));
    assert.ok(Math.abs(got.shift + got.rate * 25 - want.shift - want.rate * 25) < 0.004);
  }
});

test("clips of different balls are never put together", () => {
  for (let seed = 20; seed < 32; seed += 1) {
    const [a, b] = [practice(dice(seed), 15), practice(dice(seed + 500), 15)];
    assert.equal(lineUp(ear(a, { from: 0, seconds: 55 }, seed), ear(b, { from: 0, seconds: 55 }, seed + 1)).sure, false);
  }
});

test("any number of clips sort into takes, in any order, and a phone that only overlaps one other still joins", () => {
  const [one, two] = [practice(dice(41), 24, 3), practice(dice(42), 12, 3)];
  const heard = [
    ear(two, { from: 1, seconds: 45, metres: 4 }, 1), // the second go, phone B
    ear(one, { from: 0, seconds: 45 }, 2), // the first go, phone A, which ran out half way
    ear(one, { from: 20, seconds: 65, metres: 6 }, 3), // phone B, started late
    ear(two, { from: 0, seconds: 45 }, 4),
    ear(one, { from: 50, seconds: 35, metres: 8 }, 5), // phone C, which never overlaps phone A
  ];
  const takes = sortTakes(heard);
  assert.deepEqual(takes.map((t) => t.clips.map((c) => c.clip)), [[0, 3], [1, 2, 4]]);
  const at = (clip: number) => takes[1].clips.find((c) => c.clip === clip)!;
  assert.ok(Math.abs(onTake(at(4), 0) - onTake(at(1), 0) - 50) < 0.05);
  assert.ok(Math.abs(onClip(at(2), onTake(at(2), 7)) - 7) < 1e-9);
});

test("a clip read in stretches is the same as one read whole", () => {
  const p = practice(dice(51), 30, 2);
  const x = hearing(p, { from: 0, seconds: 100 }, dice(52));
  const cut = (from: number, to: number) => ({ heard: impactsIn(x.slice(from * 24_000, to * 24_000), from), from: from ? from + 1 : 0, to: to === 100 ? 100 : to - 1 });
  const parts: Heard = joined([cut(0, 41), cut(39, 81), cut(79, 100)], 100);
  const whole = impactsIn(x.slice());
  assert.deepEqual(parts.impacts.filter((i) => i.sharp > 12).map((i) => i.t.toFixed(3)), whole.impacts.filter((i) => i.sharp > 12).map((i) => i.t.toFixed(3)));
  assert.equal(parts.rise.length, 100 * RISE_HZ);
});
