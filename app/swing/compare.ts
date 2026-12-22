// Two clips of the same player, before and after a fix: which body numbers moved by more than their own swings vary,
// and by more than the tracker gets wrong. A change is only called real when both are true, and never from fewer than
// three readable swings in each clip: one swing against one swing can't tell a change from the next swing. It says the
// body moved; it never says the change caused a better result, or that the fix caused the change.

import { ENOUGH, METRICS, asShown, metric, type MetricId, type Summary } from "./measure";

export type Change = {
  id: MetricId;
  before: number;
  after: number;
  /** after - before, in the measure's own unit. */
  by: number;
  /** Real: beyond chance from the swing-to-swing spread and beyond the tracker's own error. */
  real: boolean;
  /** Two-sided chance of a gap this big if nothing had changed (shuffling which clip each swing came from). Null when a clip
   *  has too few readable swings to say, and then the change is never real. */
  p: number | null;
};

const middle = (xs: readonly number[]) => {
  const s = [...xs].sort((a, b) => a - b), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

/** A small fixed sequence, so the same two clips always give the same answer. */
function shuffler(seed: number) {
  let s = seed >>> 0 || 1;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32);
}

/** Chance of a gap between the two middles at least this big if the swings all came from one player on one day. */
export function chanceOf(a: readonly number[], b: readonly number[], tries = 4000): number {
  const seen = Math.abs(middle(b) - middle(a)), all = [...a, ...b], rand = shuffler(a.length * 7919 + b.length);
  let as = 0;
  for (let k = 0; k < tries; k += 1) {
    const pool = [...all];
    for (let i = pool.length - 1; i > 0; i -= 1) {
      const j = Math.floor(rand() * (i + 1));
      [pool[i], pool[j]] = [pool[j], pool[i]];
    }
    if (Math.abs(middle(pool.slice(a.length)) - middle(pool.slice(0, a.length))) >= seen - 1e-9) as += 1;
  }
  return (as + 1) / (tries + 1);
}

/** The level at which a gap is called more than chance. */
export const CHANCE = 0.05;
/**
 * Readable swings each clip needs before any change can be called, with as many in the other. With fewer, even two sets
 * of swings with nothing in common could be split that way by chance too often for the correction below.
 */
export const TO_CALL = 6;

export function compare(before: readonly Summary[], after: readonly Summary[]): Change[] {
  const out: Change[] = [];
  for (const { id, floor } of METRICS) {
    const [a, b] = [before, after].map((side) => side.find((s) => s.id === id)).map((s) => s && asShown(s));
    if (!a || !b || a.middle === null || b.middle === null) continue;
    const by = b.middle - a.middle;
    const enough = Math.min(a.values.length, b.values.length) >= ENOUGH.swings;
    const p = enough ? chanceOf(a.values, b.values) : null;
    out.push({ id, before: a.middle, after: b.middle, by, p, real: enough && Math.abs(by) >= floor });
  }
  // Several numbers are looked at, so one of them moving by chance is likelier than any one. Holm's correction keeps
  // the chance of calling even one false change across all of them at 5%. Splitting one clip of aryan's in two called a
  // knee change without it (README).
  const tested = out.filter((c) => c.p !== null).sort((x, y) => x.p! - y.p!);
  let still = true;
  tested.forEach((c, i) => {
    still &&= c.p! < CHANCE / (tested.length - i);
    if (!still) c.real = false;
  });
  // Real changes first, biggest against their floor, so the one that matters is on top.
  return out.sort((x, y) => Number(y.real) - Number(x.real) || Math.abs(y.by) / metric(y.id).floor - Math.abs(x.by) / metric(x.id).floor);
}

/** A number as a coach reads it. */
export function show(id: MetricId, v: number): string {
  const { unit } = metric(id);
  if (unit === "deg") return `${Math.round(v)}°`;
  if (unit === "ms") return v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${Math.round(v / 10) * 10} ms`;
  return `${Math.round(v * 100)}%`;
}
export function showBy(id: MetricId, by: number): string {
  const s = show(id, Math.abs(by));
  return `${by > 0 ? "+" : by < 0 ? "−" : ""}${s}`;
}
/** "further from the body", "closer to the body", or "no change" when it's within the tracker's error. */
export function wordFor(c: Change): string {
  if (!c.real) return "no clear change";
  const m = metric(c.id);
  return c.by > 0 ? m.more : m.less;
}
