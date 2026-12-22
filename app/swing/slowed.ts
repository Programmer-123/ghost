// Has this video been slowed down? An iPhone's slow-motion clip can be handed over with the slowing baked in: it says
// 30 pictures a second like any other, but its middle runs 4 or 8 times too slow, and its sound with it. The hits are
// then looked for in the wrong places, and the body is measured before or after the swing: on aryan's three such files
// the front knee read 23, 21 and 42 degrees where it was 49, 46 and 49 when he hit the ball (README).
//
// Sound played 4 times slower is also 4 times lower, so nothing is left where the highs should be. That is all this
// looks for. It needs no hits, only some sound: the hall, the hiss of the microphone, feet. It can't tell a clip that
// was slowed with its pitch kept, or one slowed only twice.
//
// Plain sums on plain arrays, so slowed.test.ts can run it.

import { RATE } from "../film/impacts";
import { fft } from "../film/line-up";

/** Samples in a block, a sixth of a second at RATE. */
const BLOCK = 4096;
/** The highs that go missing, and the lows they are held against. Slowed 4 times, a phone's sound ends near 5 kHz. */
const HIGH_HZ = [5500, 7500] as const, LOW_HZ = [500, 1500] as const;
/**
 * Highs this far under the lows are missing, dB. On aryan's three normal side-on videos (7 minutes) the lowest block
 * was -55; the same videos slowed 4 and 8 times had 9 blocks in 10 under -57 and half under -74.
 */
const MISSING_DB = -60;
/** The clip is slowed when this many blocks out of any SPAN in a row have no highs: 1.4 s out of 2. */
const SPAN = 12, MISSING = 8;
/** Lows quieter than this are silence, and say nothing (mean square, so -100 dB). */
const SILENT = 1e-10;
/**
 * What a file's sound needs to hold the highs at all: samples a second, and bits a second for each channel. Squeezed
 * under 20,000 bits a normal video's highs are gone too, all of them, and nothing here could tell it from a slowed one.
 * Those iPhone files have 48,000 and 45,000.
 */
export const LEAST = { rate: 2 * HIGH_HZ[1], bits: 24_000 } as const;

/** How far the highs sit under the lows, dB, a sixth of a second at a time; NaN where there's no sound. Hand it the
 *  sound as decoded, before impactsIn, which filters it. */
export function highsOf(x: Float32Array, rate = RATE): Float32Array {
  const out = new Float32Array(Math.floor(x.length / BLOCK)), re = new Float64Array(BLOCK), im = new Float64Array(BLOCK);
  const bin = (hz: number) => Math.round((hz * BLOCK) / rate);
  const power = ([from, to]: readonly [number, number]) => {
    let sum = 0;
    for (let k = bin(from); k < bin(to); k += 1) sum += re[k] * re[k] + im[k] * im[k];
    return sum;
  };
  for (let b = 0; b < out.length; b += 1) {
    for (let i = 0; i < BLOCK; i += 1) re[i] = x[b * BLOCK + i] * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / BLOCK));
    im.fill(0);
    fft(re, im);
    // Per hertz, so the two bands' widths don't matter. A Hann window keeps 3/8 of the power, and half is in the mirror.
    const low = power(LOW_HZ), high = (power(HIGH_HZ) * (LOW_HZ[1] - LOW_HZ[0])) / (HIGH_HZ[1] - HIGH_HZ[0]);
    out[b] = (2 * low) / (0.375 * BLOCK * BLOCK) < SILENT ? NaN : 10 * Math.log10(high / low + 1e-20);
  }
  return out;
}

export type Speed =
  /** Some of it has been slowed down, its pitch with it. */
  | "slowed"
  /** Nothing says so. */
  | "normal"
  /** Not enough sound to say: under two seconds of it, or saved too small (LEAST). */
  | "unknown";

/** `highs` is highsOf the whole clip, its stretches one after another. `file` is how the file's own sound is saved,
 *  where that's known: samples a second, and bits a second for each channel. */
export function speedOf(highs: Float32Array, file: { rate?: number; bits?: number } = {}): Speed {
  const heard = highs.filter((v) => !Number.isNaN(v)), { rate = LEAST.rate, bits = LEAST.bits } = file;
  if (rate < LEAST.rate || bits < LEAST.bits || heard.length < SPAN) return "unknown";
  let missing = 0;
  for (let i = 0; i < heard.length; i += 1) {
    if (heard[i] < MISSING_DB) missing += 1;
    if (i >= SPAN && heard[i - SPAN] < MISSING_DB) missing -= 1;
    if (missing >= MISSING) return "slowed";
  }
  return "normal";
}
