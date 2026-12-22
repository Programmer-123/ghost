// Finding sharp sounds (a ball on strings, a club, a wall, a clap) in a clip, the same way services/acoustic/onsets.py
// does on the measuring side: keep the band a ball's crack sits in, and look for places where the next 3 ms are far
// louder than the 20 ms before. Then the exact sample is picked where the sound stops looking like background.
// Plain sums on plain arrays, so film.test.ts can run it.

/** The rate the sound is brought down to before it is read. Twice the band's top, with room to spare. */
export const RATE = 24_000;
const BAND_HZ = [1500, 7500] as const;
const STEP_S = 0.0005;
const NEXT_S = 0.003;
const BEFORE_S = 0.02;
const SKIP_S = 0.001;
export const THRESHOLD_DB = 9;
const MIN_GAP_S = 0.03;
/** The low part, for `fall`, and the rate it is read at. */
const LOW_HZ = [200, 1200] as const;
const LOW_RATE = 4000;
/** Saving a video smears a little sound in front of a hit, and the picker can land on that, up to 6 ms early. So how loud a
 *  hit was is read from its loudest 3 ms, starting anywhere from the pick to this long after it, s. */
const SMEAR_S = 0.006;
/** Steps a second in `Heard.rise`, the curve two clips are lined up by. */
export const RISE_HZ = 500;

export type Impact = {
  /** Seconds on the clip's own clock. */
  t: number;
  /** How sharply it stepped up, dB. */
  sharp: number;
  /** How loud it was, dB above the clip's middle level. */
  loud: number;
  /** How far it stood above the sound of the 0.15 s before it, dB. A voice or music builds up. A hit comes out of nowhere. */
  jump?: number;
  /** How far its low part had dropped 0.03 to 0.08 s later, dB. A voice carries on. A struck ball is over. Like `jump`,
   *  there only when it came from sound: a knock on a watch has neither. */
  fall?: number;
};

export type Heard = {
  impacts: Impact[];
  /** How sharply the sound is rising, RISE_HZ times a second, zero where it isn't. */
  rise: Float32Array;
  /** The clip's time at rise[0]. */
  start: number;
  seconds: number;
};

type Biquad = { b0: number; b1: number; b2: number; a1: number; a2: number };
const Q4 = [0.541196100146197, 1.306562964876377]; // a fourth-order Butterworth filter, as two halves
function biquad(kind: "high" | "low", hz: number, rate: number, q: number): Biquad {
  const w = (2 * Math.PI * hz) / rate;
  const alpha = Math.sin(w) / (2 * q);
  const c = Math.cos(w);
  const a0 = 1 + alpha;
  const edge = kind === "low" ? (1 - c) / 2 : (1 + c) / 2;
  return { b0: edge / a0, b1: (kind === "low" ? 1 - c : -(1 + c)) / a0, b2: edge / a0, a1: (-2 * c) / a0, a2: (1 - alpha) / a0 };
}
function run(x: Float32Array, f: Biquad) {
  let [x1, x2, y1, y2] = [0, 0, 0, 0];
  for (let i = 0; i < x.length; i += 1) {
    const v = x[i];
    const y = f.b0 * v + f.b1 * x1 + f.b2 * x2 - f.a1 * y1 - f.a2 * y2;
    x2 = x1;
    x1 = v;
    y2 = y1;
    y1 = y;
    x[i] = y;
  }
}

/** The band a ball's crack sits in. Changes `x` itself, because a long clip is tens of megabytes. */
export function band(x: Float32Array, rate = RATE, [low, high]: readonly [number, number] = BAND_HZ) {
  for (const q of Q4) run(x, biquad("high", low, rate, q));
  for (const q of Q4) run(x, biquad("low", Math.min(high, 0.45 * rate), rate, q));
  return x;
}

/** The power of the low part, once a step. Six samples are averaged into one first, so it is quick. */
function lowPower(x: Float32Array, rate: number): Float32Array {
  const by = Math.max(1, Math.round(rate / LOW_RATE));
  const y = new Float32Array(Math.floor(x.length / by));
  for (let i = 0, at = 0; i < y.length; i += 1) {
    let sum = 0;
    for (let k = 0; k < by; k += 1, at += 1) sum += x[at];
    y[i] = sum / by;
  }
  return powerOf(band(y, rate / by, LOW_HZ), Math.max(1, Math.round((STEP_S * rate) / by)));
}
/** Power in blocks of one step, so the windows below are sums of a few numbers. */
function powerOf(x: Float32Array, step: number): Float32Array {
  const power = new Float32Array(Math.floor(x.length / step));
  for (let i = 0, at = 0; i < power.length; i += 1) {
    let sum = 0;
    for (let k = 0; k < step; k += 1, at += 1) sum += x[at] * x[at];
    power[i] = sum / step;
  }
  return power;
}
/** The mean of a stretch of blocks, from `from` up to `to`, both in seconds from block `at`. */
function around(power: Float32Array, at: number, from: number, to: number): number {
  const [a, b] = [Math.max(0, at + Math.round(from / STEP_S)), Math.min(power.length, at + Math.round(to / STEP_S))];
  let sum = 0;
  for (let i = a; i < b; i += 1) sum += power[i];
  return b > a ? sum / (b - a) : 0;
}
const over = (a: number, b: number) => 10 * Math.log10((a + 1e-14) / (b + 1e-14));

/** The sample where a stretch of sound changes from background to impact (the Akaike picker used for earthquakes). */
function pick(x: Float32Array, from: number, to: number): number {
  const n = to - from;
  if (n < 8) return from + (n >> 1);
  let all = 0;
  for (let i = from; i < to; i += 1) all += x[i] * x[i];
  let [left, best, at] = [0, Infinity, 1];
  for (let k = 1; k < n - 1; k += 1) {
    left += x[from + k - 1] * x[from + k - 1];
    const aic = k * Math.log(left / k + 1e-30) + (n - k - 1) * Math.log((all - left) / (n - k) + 1e-30);
    if (aic < best) [best, at] = [aic, k];
  }
  return from + at;
}

/** The power of the loudest stretch `long` samples long that starts from `from` to `to`. */
function loudest(x: Float32Array, from: number, to: number, long: number): number {
  let sum = 0;
  for (let k = from; k < Math.min(x.length, from + long); k += 1) sum += x[k] * x[k];
  let top = sum;
  for (let k = from; k < Math.min(to, x.length - long); k += 1) {
    sum += x[k + long] * x[k + long] - x[k] * x[k];
    if (sum > top) top = sum;
  }
  return top / Math.max(1, Math.min(long, x.length - from));
}

export function middle(values: ArrayLike<number>): number {
  const v = Float64Array.from(values).sort();
  return v.length ? (v[(v.length - 1) >> 1] + v[v.length >> 1]) / 2 : NaN;
}

/** Every sharp sound in a clip. `x` is one channel at RATE samples a second, and is filtered in place. */
export function impactsIn(x: Float32Array, start = 0, rate = RATE): Heard {
  const low = lowPower(x, rate);
  band(x, rate);
  const seconds = x.length / rate;
  const step = Math.max(1, Math.round(STEP_S * rate));
  const [next, before, skip] = [Math.round(NEXT_S * rate), Math.round(BEFORE_S * rate), Math.round(SKIP_S * rate)];
  const power = powerOf(x, step);
  const blocks = power.length;
  const [bn, bb, bs] = [Math.round(next / step), Math.round(before / step), Math.round(skip / step)];
  // Digital silence (a muted stretch) would make the first breath after it look like an explosion.
  const floor = Math.max(1e-12, middle(power.filter((_, i) => i % 7 === 0)) / 1000);
  const score = new Float32Array(blocks);
  let [ahead, back] = [0, 0];
  for (let i = 0; i < Math.min(bn, blocks); i += 1) ahead += power[i];
  for (let i = 0; i < blocks; i += 1) {
    // ahead = blocks i .. i+bn-1, back = blocks i-bb .. i-bs-1
    if (i >= bb && i + bn <= blocks) score[i] = 10 * Math.log10((ahead / bn + floor) / (Math.max(0, back) / (bb - bs) + floor));
    ahead += (i + bn < blocks ? power[i + bn] : 0) - power[i];
    if (i - bs >= 0) back += power[i - bs];
    if (i - bb >= 0) back -= power[i - bb];
  }
  const gap = Math.round(MIN_GAP_S / STEP_S);
  const quiet = middle(power.filter((_, i) => i % 7 === 0)) + 1e-20;
  const impacts: Impact[] = [];
  const peaks: number[] = [];
  for (let i = 1; i + 1 < blocks; i += 1) if (score[i] >= THRESHOLD_DB && score[i] >= score[i - 1] && score[i] > score[i + 1]) peaks.push(i);
  // The sharpest first, then anything not too close to one already taken.
  const taken: number[] = [];
  const near = new Uint8Array(blocks);
  for (const p of peaks.sort((a, b) => score[b] - score[a])) {
    if (near[p]) continue;
    taken.push(p);
    near.fill(1, Math.max(0, p - gap + 1), Math.min(blocks, p + gap));
  }
  for (const p of taken.sort((a, b) => a - b)) {
    const at = p * step;
    const s = pick(x, Math.max(0, at - Math.round(0.012 * rate)), Math.min(x.length, at + Math.round(0.004 * rate)));
    const k = Math.round(s / step);
    impacts.push({
      t: start + s / rate,
      sharp: score[p],
      loud: 10 * Math.log10(loudest(x, s, s + Math.round(SMEAR_S * rate), next) / quiet + 1e-20),
      jump: over(around(power, k, 0, 0.003), around(power, k, -0.15, -0.003)),
      fall: over(around(low, k, 0, 0.006), around(low, k, 0.03, 0.08)),
    });
  }
  const per = Math.round(1 / STEP_S / RISE_HZ);
  const rise = new Float32Array(Math.floor(blocks / per));
  for (let i = 0; i < rise.length; i += 1) {
    let top = 0;
    for (let k = 0; k < per; k += 1) top = Math.max(top, score[i * per + k]);
    rise[i] = Math.min(20, Math.max(0, top - 4));
  }
  return { impacts, rise, start, seconds };
}
