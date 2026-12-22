// node --import jiti/register --test app/swing/*.test.ts
// Made-up sound. What it does on real videos, slowed ones from a real iPhone among them, is in README.
import assert from "node:assert/strict";
import { test } from "node:test";
import { RATE } from "../film/impacts";
import { dice, hearing, practice } from "../film/make-sound";
import { LEAST, highsOf, speedOf } from "./slowed";

/** Played `times` slower with its pitch falling as much, as an iPhone does it: every sound between two samples is worked
 *  out from the 64 round it, so nothing is made up above where the sound now ends. */
function slower(x: Float32Array, times: number): Float32Array {
  const out = new Float32Array(x.length * times);
  for (let i = 0; i < out.length; i += 1) {
    const at = i / times, from = Math.max(0, Math.ceil(at - 32)), to = Math.min(x.length - 1, Math.floor(at + 32));
    for (let k = from; k <= to; k += 1) {
      const d = at - k, near = d === 0 ? 1 : Math.sin(Math.PI * d) / (Math.PI * d);
      out[i] += x[k] * near * (0.42 + 0.5 * Math.cos((Math.PI * d) / 32) + 0.08 * Math.cos((2 * Math.PI * d) / 32));
    }
  }
  return out;
}
const joined = (...parts: Float32Array[]) => Float32Array.from(parts.flatMap((p) => [...p]));
const hall = (seconds: number, seed: number, hiss = 0.002) => hearing(practice(dice(seed), Math.ceil(seconds / 4), 1), { from: 0, seconds, hiss }, dice(seed + 1));
const empty = (seconds: number, seed: number, hiss = 0.002) => hearing([], { from: 0, seconds, hiss }, dice(seed));
const say = (x: Float32Array, file?: { rate?: number; bits?: number }) => speedOf(highsOf(x), file);

test("practice at normal speed is normal, and slowed 4 or 8 times is slowed", () => {
  for (const seed of [1, 2, 3]) {
    const x = hall(8, seed);
    assert.equal(say(x), "normal");
    assert.equal(say(slower(x, 4)), "slowed");
    assert.equal(say(slower(x, 8)), "slowed");
  }
});

test("a slowed middle between two ends at normal speed is found, half a second of play on", () => {
  assert.equal(say(joined(hall(20, 4), slower(hall(0.5, 5), 4), hall(20, 6))), "slowed");
});

test("it needs no hits, and a quiet clip is judged like any other", () => {
  for (const hiss of [0.002, 0.0001]) {
    assert.equal(say(empty(6, 7, hiss)), "normal");
    assert.equal(say(slower(empty(2, 7, hiss), 4)), "slowed");
  }
});

test("too little sound is unknown, never normal or slowed", () => {
  assert.equal(say(new Float32Array(20 * RATE)), "unknown"); // silence
  assert.equal(say(new Float32Array(0)), "unknown");
  assert.equal(say(hall(1.5, 8)), "unknown");
  assert.equal(say(joined(new Float32Array(20 * RATE), hall(1.5, 8))), "unknown");
});

test("a file whose sound was saved too small to hold the highs is unknown", () => {
  const x = hall(8, 8), s = slower(hall(2, 8), 4);
  for (const file of [{ rate: 8000 }, { bits: 16_000 }, { rate: 48_000, bits: 12_000 }]) {
    assert.equal(say(x, file), "unknown");
    assert.equal(say(s, file), "unknown");
  }
  assert.equal(say(x, LEAST), "normal");
  assert.equal(say(s, LEAST), "slowed");
});

test("silence in the middle doesn't hide a slowed clip, or make a normal one look slowed", () => {
  const gap = new Float32Array(3 * RATE), x = hall(2, 9);
  assert.equal(say(joined(x, gap, x, gap, x)), "normal");
  const s = slower(hall(0.5, 9), 4);
  assert.equal(say(joined(s, gap, s)), "slowed");
});

test("a sound read in stretches says the same as read whole", () => {
  const x = slower(hall(4, 10), 4), at = 4096 * 20;
  const highs = Float32Array.from([...highsOf(x.subarray(0, at)), ...highsOf(x.subarray(at))]);
  assert.deepEqual(highs, highsOf(x));
});

test("a muffled or a dull sound isn't enough: something must be missing", () => {
  // Each sample mostly its neighbour's: 12 dB an octave off the highs, as a phone in a case or a pocket.
  const x = hall(8, 11), dull = x.slice();
  for (let pass = 0; pass < 2; pass += 1) for (let i = 1; i < dull.length; i += 1) dull[i] = 0.4 * dull[i] + 0.6 * dull[i - 1];
  assert.equal(say(dull), "normal");
});
