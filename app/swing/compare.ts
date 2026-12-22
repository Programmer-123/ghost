// Two clips of the same player, before and after a fix: which body numbers moved by more than their own swings vary,
// and by more than the tracker gets wrong. A change is only called real when both are true, and never from fewer than
// three readable swings in each clip: one swing against one swing can't tell a change from the next swing. It says the
// body moved; it never says the change caused a better result, or that the fix caused the change.

import type { Body } from "./body";
import { ENOUGH, METRICS, apart, asShown, metric, type MetricId } from "./measure";

export type Change = {
  id: MetricId;
  before: number;
  after: number;
  /** after - before, in the measure's own unit. */
  by: number;
  /** Real: beyond chance from the swing-to-swing spread and beyond the tracker's own error. */
  real: boolean;
  /** Two-sided chance of a gap this big if nothing had changed (shuffling which clip each swing came from). Null when a clip
   *  has too few readable swings to say, or the two weren't filmed alike, and then the change is never real. */
  p: number | null;
  /** Degrees taken off `after` because the phone was tipped between the two videos, when it was. */
  tilt?: number;
  /** Why it isn't called, when it isn't: WHY_NOT_CALLED has the words. Missing on a real change. */
  why?: NotCalled;
};

/** Why two whole videos can't be compared, whatever their numbers say. */
export type NotAlike = "view" | "old" | "hand";
export const NOT_ALIKE: Record<NotAlike, string> = {
  view: "The two videos see the player from different angles, and that alone moves these numbers. Film the next one from the same spot as the first.",
  old: "The page now checks that both videos were filmed from the same spot, and one of these was read before it did. Open that video again, below, to compare it.",
  hand: "One video was read as right-handed and the other as left-handed. Open the first one again to compare the two.",
};
export type NotCalled = NotAlike | "tilt" | "few" | "small";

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

/**
 * Two videos see the player from the same place when their views are at most this far apart, degrees. Turning aryan's own
 * swings round (README) moves a number by up to VIEW_MOVES a degree, so at this much a change has to be SAME_VIEW *
 * VIEW_MOVES bigger than its floor, and much past it hardly any real change could be called.
 */
export const SAME_VIEW = 25;
export const VIEW_MOVES = 0.4;
/** Most the phone may be tipped between the two videos for a number read against the picture's upright, degrees. Past it
 *  some of aryan's swings stopped reading the same way forward, so it isn't only the lean that a tip changes. */
export const MOST_TIPPED = 12;

/** What `compare` needs of a body. */
export type Filmed = Pick<Body, "summary" | "view" | "hand" | "swings">;

/** Why these two can't be compared at all, or null when they can. */
export function notAlike(before: Filmed, after: Filmed): NotAlike | null {
  if (before.hand !== after.hand) return "hand";
  // A clip with swings and no view was kept before the view was. One with no swings has nothing to compare anyway.
  if ([before, after].some((b) => !b.view && b.summary.some((s) => s.of > 0))) return "old";
  return turnedBy(before, after) > SAME_VIEW ? "view" : null;
}
const turnedBy = (a: Filmed, b: Filmed) => (a.view && b.view ? apart(a.view.turn, b.view.turn) : 0);

/** A clip's number with the scene's turn taken off each swing. Turning a picture clockwise tips everybody in it to the
 *  right: that is more lean for a swing going right, and less for one going left, whichever hand it was played with. */
function straightened(id: MetricId, clip: Filmed, tilt: number): number[] {
  return clip.swings.flatMap((s) => (s.values[id] === undefined ? [] : [s.values[id]! - tilt * s.forward]));
}

/**
 * What moved between two videos. `tilt` is how far the scene is turned in the after video against the before, degrees,
 * clockwise positive (level.ts), or null when that couldn't be told.
 */
export function compare(before: Filmed, after: Filmed, tilt: number | null = null): Change[] {
  const out: Change[] = [], unlike = notAlike(before, after), turned = turnedBy(before, after);
  for (const m of METRICS) {
    const [a, b] = [before, after].map((side) => side.summary.find((s) => s.id === m.id)).map((s) => s && asShown(s));
    if (!a || !b || a.middle === null || b.middle === null) continue;
    const tips = m.level !== undefined && tilt !== null, tooTipped = tips && Math.abs(tilt) > MOST_TIPPED;
    const values = tips && !tooTipped && !unlike ? straightened(m.id, after, tilt) : b.values, now = values === b.values ? b.middle : middle(values);
    const by = now - a.middle, fewest = Math.min(a.values.length, values.length), needed = (tips ? m.level! : m.floor) + VIEW_MOVES * turned;
    const never = unlike ?? (tooTipped ? "tilt" : fewest < ENOUGH.swings ? "few" : null);
    // What to say if it isn't called: short of TO_CALL swings, it may be the swings and not the size.
    out.push({
      id: m.id, before: a.middle, after: now, by, p: never ? null : chanceOf(a.values, values), real: !never && Math.abs(by) >= needed,
      why: never ?? (fewest < TO_CALL ? "few" : "small"), ...(now !== b.middle && { tilt: b.middle - now }),
    });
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
  for (const c of out) if (c.real) delete c.why;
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
  return `${/^0\D/.test(s) ? "" : by > 0 ? "+" : "−"}${s}`;
}
/** Why a change isn't called, as the page says it beside the numbers. */
export const WHY_NOT_CALLED: Record<NotCalled, string> = {
  view: "not compared: filmed from different angles",
  old: "not compared: open the older video again",
  hand: "not compared: one was read as right-handed, the other as left-handed",
  tilt: "not compared: the phone was tipped much further over in one video",
  few: `too few swings to call: it takes about ${TO_CALL} in each video`,
  small: "too small a change to call",
};
/** "further from the body", "closer to the body", or "no change" when it's within the tracker's error. */
export function wordFor(c: Change): string {
  if (!c.real) return "no clear change";
  const m = metric(c.id);
  return c.by > 0 ? m.more : m.less;
}
