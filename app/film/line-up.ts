// Putting any number of phones on one clock. Each phone was started by hand at its own moment, but they all heard the
// same balls, so the clips are slid along each other until the sharp sounds land together. Clips that never overlap
// (the same phone, started twice) must be told apart from clips that do, so a line-up only counts when enough separate
// sounds agree on it and no other line-up comes close. Sound takes 3 ms to travel a metre, well inside one picture.
//
// Plain sums, so film.test.ts can run it.

import { RISE_HZ, middle, type Heard, type Impact } from "./impacts";

/** Sounds this far apart after sliding are taken as the same one, s. A phone 10 m further away hears 29 ms late. */
const SAME_S = 0.04;
/** Fewer matched sounds than this is a guess, not a line-up. */
export const MIN_SAME = 4;
/** The next best line-up may match at most this share of the best one's sounds. */
const RIVAL = 0.6;
/** Line-ups closer together than this are one line-up and its own echo, s: they can't put a hit beside the wrong ball. */
const ECHO_S = 0.15;
/** How far the matched sounds may scatter about the line, s (half of one picture at 60 a second). */
const SCATTER_S = 0.008;
const MIN_DRIFT_SPAN_S = 60;
const MIN_DRIFT_PAIRS = 8;

export type LineUp = {
  /** Add this to a time on clip B, then multiply nothing: tA = tB * rate + shift. */
  shift: number;
  rate: number;
  /** How many separate sounds agree, and how far they scatter (s, median distance from the line). */
  same: number;
  scatter: number;
  /** The best other line-up's sounds as a share of this one's: near 1 means it could be either. */
  rival: number;
  sure: boolean;
};

/** In-place FFT of a complex signal whose length is a power of two. */
export function fft(re: Float64Array, im: Float64Array, back = false) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i += 1) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const [cos, sin] = [new Float64Array(half), new Float64Array(half)];
    for (let k = 0; k < half; k += 1) {
      const a = ((back ? 2 : -2) * Math.PI * k) / len;
      cos[k] = Math.cos(a);
      sin[k] = Math.sin(a);
    }
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < half; k += 1) {
        const [p, q] = [i + k, i + k + half];
        const [xr, xi] = [re[q] * cos[k] - im[q] * sin[k], re[q] * sin[k] + im[q] * cos[k]];
        re[q] = re[p] - xr;
        im[q] = im[p] - xi;
        re[p] += xr;
        im[p] += xi;
      }
    }
  }
  if (!back) return;
  for (let i = 0; i < n; i += 1) {
    re[i] /= n;
    im[i] /= n;
  }
}

/** How well b matches a when b's first step sits at a's step `lag`, for every lag from -(b.length-1) to a.length-1. */
function slide(a: Float32Array, b: Float32Array): Float64Array {
  let n = 1;
  while (n < a.length + b.length) n <<= 1;
  const [re, im] = [new Float64Array(n), new Float64Array(n)];
  re.set(a);
  im.set(b);
  fft(re, im); // both at once: a real signal in each half
  const [pr, pi] = [new Float64Array(n), new Float64Array(n)];
  for (let k = 0; k < n; k += 1) {
    const m = (n - k) & (n - 1);
    const [ar, ai] = [(re[k] + re[m]) / 2, (im[k] - im[m]) / 2];
    const [br, bi] = [(im[k] + im[m]) / 2, (re[m] - re[k]) / 2];
    pr[k] = ar * br + ai * bi; // a times b's mirror image
    pi[k] = ai * br - ar * bi;
  }
  fft(pr, pi, true);
  const out = new Float64Array(a.length + b.length - 1);
  for (let lag = -(b.length - 1); lag < a.length; lag += 1) out[lag + b.length - 1] = pr[(lag + n) & (n - 1)];
  return out;
}

type Pair = { a: number; b: number; weight: number };
/** The sounds that land together when B is slid by `shift`, each used once, nearest first. */
function pairs(a: readonly Impact[], b: readonly Impact[], shift: number, within: number, rate = 1): Pair[] {
  const near: { i: number; j: number; d: number }[] = [];
  let from = 0;
  b.forEach((y, j) => {
    const t = y.t * rate + shift;
    while (from < a.length && a[from].t < t - within) from += 1;
    for (let i = from; i < a.length && a[i].t <= t + within; i += 1) near.push({ i, j, d: Math.abs(a[i].t - t) });
  });
  near.sort((p, q) => p.d - q.d);
  const [usedA, usedB] = [new Set<number>(), new Set<number>()];
  const out: Pair[] = [];
  for (const { i, j } of near) {
    if (usedA.has(i) || usedB.has(j)) continue;
    usedA.add(i);
    usedB.add(j);
    out.push({ a: a[i].t, b: b[j].t, weight: Math.min(a[i].sharp, b[j].sharp) });
  }
  return out.sort((p, q) => p.b - q.b);
}

/** Only the clearest sounds: a quiet scuff near one phone isn't heard by another. */
const clear = (h: Heard) => h.impacts.filter((x) => x.sharp >= 12);

/** How many separate moments a set of pairs holds: echoes of one ball within 0.15 s count once. */
function moments(p: readonly Pair[]): number {
  let [n, last] = [0, -Infinity];
  for (const x of p) {
    if (x.b - last > 0.15) {
      n += 1;
      last = x.b;
    }
  }
  return n;
}

/** The shift that puts most sounds together within a few ms, near a rough one. */
function settle(a: readonly Impact[], b: readonly Impact[], rough: number): { shift: number; kept: Pair[] } {
  const all = pairs(a, b, rough, SAME_S);
  if (all.length === 0) return { shift: rough, kept: [] };
  // The densest 10 ms of differences, not their middle: chance pairs spread out, true ones pile up.
  const d = all.map((p) => p.a - p.b).sort((x, y) => x - y);
  let [best, at] = [0, d[0]];
  for (let i = 0, j = 0; i < d.length; i += 1) {
    while (j < d.length && d[j] <= d[i] + 0.01) j += 1;
    if (j - i > best) [best, at] = [j - i, middle(d.slice(i, j))];
  }
  return { shift: at, kept: pairs(a, b, at, 0.015) };
}

type Try = { shift: number; kept: Pair[]; same: number };
/** The best few places clip B could sit on clip A's clock, most separate sounds in agreement first. */
function tries(a: Heard, b: Heard): Try[] {
  if (!a.rise.length || !b.rise.length) return [];
  const c = slide(a.rise, b.rise);
  const [ia, ib] = [clear(a), clear(b)];
  const apart = Math.round(0.06 * RISE_HZ);
  const out: Try[] = [];
  for (let n = 0; n < 12; n += 1) {
    let at = 0;
    for (let i = 1; i < c.length; i += 1) if (c[i] > c[at]) at = i;
    if (c[at] <= 0) break;
    const s = settle(ia, ib, (at - (b.rise.length - 1)) / RISE_HZ + a.start - b.start);
    if (!out.some((t) => Math.abs(t.shift - s.shift) < SAME_S)) out.push({ ...s, same: moments(s.kept) });
    c.fill(0, Math.max(0, at - apart), at + apart + 1);
  }
  const weight = (t: Try) => t.kept.reduce((sum, p) => sum + p.weight, 0);
  return out.filter((t) => t.same > 0).sort((x, y) => y.same - x.same || weight(y) - weight(x));
}

const NONE: LineUp = { shift: 0, rate: 1, same: 0, scatter: Infinity, rival: 1, sure: false };

/** Where clip B sits on clip A's clock. */
export function lineUp(a: Heard, b: Heard): LineUp {
  const tried = tries(a, b);
  const best = tried[0];
  return best ? judged(a, b, best, tried.filter((t) => Math.abs(t.shift - best.shift) > ECHO_S)[0], SCATTER_S) : NONE;
}

const known = new WeakMap<Heard, WeakMap<Heard, LineUp>>();
/** lineUp, worked out once for each pair of clips: the page asks again whenever another clip comes in. */
export function paired(a: Heard, b: Heard): LineUp {
  const of = known.get(a) ?? new WeakMap<Heard, LineUp>();
  const l = of.get(b) ?? lineUp(a, b);
  known.set(a, of.set(b, l));
  return l;
}

/** A ball's wall comes this long after its hit, s, and about as long after every hit when somebody drives steadily. */
const WALL_S = 0.5;
const WATCH_SCATTER_S = 0.012; // it is felt once every 10 ms at best
/**
 * Where a watch's knocks sit on a clip's clock. The wrist feels the hit and never the wall, so the knocks can slide onto
 * the walls nearly as well as onto the hits. The hits come first, so the earliest good place within that reach is it.
 */
export function lineUpWatch(clip: Heard, watch: Heard): LineUp {
  const tried = tries(clip, watch);
  const top = tried[0];
  if (!top) return NONE;
  const near = tried.filter((t) => Math.abs(t.shift - top.shift) <= WALL_S && t.same >= 0.7 * top.same);
  const best = near.reduce((x, y) => (y.shift < x.shift ? y : x), top);
  return judged(clip, watch, best, tried.filter((t) => Math.abs(t.shift - best.shift) > WALL_S)[0], WATCH_SCATTER_S);
}

function judged(a: Heard, b: Heard, best: Try, next: Try | undefined, loosest: number): LineUp {
  const { shift, rate, scatter } = line(best.kept, best.shift);
  const rival = (next?.same ?? 0) / best.same;
  // Of the clear sounds both were running for, enough must be heard by both. Two unrelated clips full of balls match a
  // few by chance.
  const [from, to] = [Math.max(a.start, b.start * rate + shift), Math.min(a.start + a.seconds, (b.start + b.seconds) * rate + shift)];
  const during = (list: readonly Impact[], s: number, r: number) => moments(list.filter((x) => x.sharp >= 15 && x.t * r + s >= from && x.t * r + s <= to).map((x) => ({ a: x.t, b: x.t, weight: 1 })));
  const chances = Math.min(during(a.impacts, 0, 1), during(b.impacts, shift, rate));
  const share = chances ? best.same / chances : 0;
  return { shift, rate, same: best.same, scatter, rival, sure: best.same >= MIN_SAME && rival <= RIVAL && scatter <= loosest && share >= 0.5 };
}

/** A line through the matched sounds. Two phones' clocks run apart by a few ms in five minutes, so on a long clip with
 *  enough sounds the line may tilt. */
function line(kept: readonly Pair[], shift: number): { shift: number; rate: number; scatter: number } {
  const off = (s: number, r: number) => middle(kept.map((p) => Math.abs(p.a - p.b * r - s)));
  const flat = { shift, rate: 1, scatter: off(shift, 1) };
  const span = kept.length ? kept[kept.length - 1].b - kept[0].b : 0;
  if (kept.length < MIN_DRIFT_PAIRS || span < MIN_DRIFT_SPAN_S) return flat;
  // The middle of the slopes between far-apart pairs, so a few wrong ones don't tilt it.
  const slopes: number[] = [];
  for (let i = 0; i < kept.length; i += 1) for (let j = i + 1; j < kept.length; j += 1) if (kept[j].b - kept[i].b > span / 3) slopes.push((kept[j].a - kept[i].a) / (kept[j].b - kept[i].b));
  const rate = middle(slopes);
  if (Math.abs(rate - 1) > 3e-4) return flat; // no phone's clock is that far out
  const s = middle(kept.map((p) => p.a - p.b * rate));
  const tilted = { shift: s, rate, scatter: off(s, rate) };
  return tilted.scatter < flat.scatter ? tilted : flat;
}

export type Placed = {
  /** Which clip, as numbered in what was handed in. */
  clip: number;
  /** Time on the take's clock = the clip's own time * rate + shift. */
  shift: number;
  rate: number;
  /** How it was placed; null for the clip the take's clock belongs to, and for one placed by hand. */
  by: LineUp | null;
};
/** Clips of the same balls, on one clock. A clip nothing lines up with is a take of its own. */
export type Take = { clips: Placed[] };

/** Sorts any number of clips into takes. The clip that hears the most is the clock; the rest join through whichever
 *  clip already in the take they match best, so two phones too far apart to hear each other's sounds still meet. */
export function sortTakes(heard: readonly Heard[]): Take[] {
  const links = new Map<string, LineUp>();
  heard.forEach((a, i) => heard.forEach((b, j) => i < j && links.set(`${i},${j}`, paired(a, b))));
  const link = (i: number, j: number): LineUp => {
    const l = links.get(i < j ? `${i},${j}` : `${j},${i}`)!;
    return i < j ? l : { ...l, rate: 1 / l.rate, shift: -l.shift / l.rate };
  };
  const left = new Set(heard.map((_, i) => i));
  const takes: Take[] = [];
  const size = (i: number) => clear(heard[i]).length;
  while (left.size) {
    const first = [...left].sort((i, j) => size(j) - size(i) || i - j)[0];
    left.delete(first);
    const clips: Placed[] = [{ clip: first, shift: 0, rate: 1, by: null }];
    for (;;) {
      let best: { to: Placed; clip: number; by: LineUp } | null = null;
      for (const to of clips) for (const clip of left) {
        const by = link(to.clip, clip);
        if (by.sure && (!best || by.same > best.by.same)) best = { to, clip, by };
      }
      if (!best) break;
      const { to, clip, by } = best;
      clips.push({ clip, rate: by.rate * to.rate, shift: by.shift * to.rate + to.shift, by });
      left.delete(clip);
    }
    takes.push({ clips: clips.sort((x, y) => x.clip - y.clip) });
  }
  return takes.sort((x, y) => x.clips[0].clip - y.clips[0].clip);
}

export const onTake = (p: Placed, t: number) => t * p.rate + p.shift;
export const onClip = (p: Placed, t: number) => (t - p.shift) / p.rate;
