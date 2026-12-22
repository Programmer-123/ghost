// Two clips of the same player, before and after a fix: which body numbers moved by more than their own swings vary,
// and by more than the tracker gets wrong. A change is only called real when both are true, and never from fewer than
// six readable swings in each clip (FEWEST). It says the body moved; it never says the change caused a better result, or
// that the fix caused the change.

import type { Body } from "./body";
import { METRICS, apart, asShown, leanOf, median, metric, type MetricId } from "./measure";

export type Change = {
  id: MetricId;
  /** On a number that can go either way (`MetricInfo.across`), the one of these further from nothing is plus, and the
   *  other is minus if it's on the other side. `show` gives the size. */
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
  /** On a called lean in 3D that hardly shows in the picture: it is towards or away from the camera. */
  deep?: true;
  /** Why it isn't called, when it isn't: WHY_NOT_CALLED has the words. Missing on a real change. */
  why?: NotCalled;
};

/** Why two whole videos can't be compared, whatever their numbers say. */
export type NotAlike = "view" | "old" | "hand" | "way";
export const NOT_ALIKE: Record<NotAlike, string> = {
  view: "The two videos see the player from different angles, or their body is turned much further round in one. That alone moves these numbers. Film the next one from the same spot as the first.",
  old: "The page now checks that both videos were filmed from the same spot, and one of these was read before it did. Open that video again, below, to compare it.",
  hand: "One video was read as right-handed and the other as left-handed. Open the first one again to compare the two.",
  way: "They were hitting to the left in one video and to the right in the other. If you told the page which way, check both answers below. If it's right, film the same stroke from the same spot.",
};
export type NotCalled = NotAlike | "tilt" | "few" | "small" | "same";

/** A small fixed sequence, so the same two clips always give the same answer. */
function shuffler(seed: number) {
  let s = seed >>> 0 || 1;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32);
}

/** Each reading's place from the smallest up, equal readings sharing one. */
function placesOf(all: readonly number[]): number[] {
  return all.map((v) => all.reduce((n, x) => n + (x < v ? 1 : x === v ? 0.5 : 0), 0.5));
}

/**
 * Chance that one side's swings read this much higher than the other's if they all came from one player on one day.
 * Asked of the swings' places in order rather than of the gap between the two middles: with 6 or 7 a side there are few
 * middles to shuffle into, and a real change was missed for that alone (README). One wild swing can't make a change.
 */
export function chanceOf(a: readonly number[], b: readonly number[], tries = 4000): number {
  const places = placesOf([...a, ...b]), even = (a.length * (places.length + 1)) / 2, rand = shuffler(a.length * 7919 + b.length);
  const gap = (order: readonly number[]) => Math.abs(order.slice(0, a.length).reduce((sum, x) => sum + x, 0) - even);
  const seen = gap(places), pool = [...places];
  let as = 0;
  for (let k = 0; k < tries; k += 1) {
    for (let i = pool.length - 1; i > 0; i -= 1) {
      const j = Math.floor(rand() * (i + 1));
      [pool[i], pool[j]] = [pool[j], pool[i]];
    }
    if (gap(pool) >= seen - 1e-9) as += 1;
  }
  return (as + 1) / (tries + 1);
}

/** The level at which a gap is called more than chance. */
export const CHANCE = 0.05;
/** Fewer readable swings than this in either video and nothing is called: one or two odd swings would settle it. */
export const FEWEST = 6;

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
  if (turnedBy(before, after) > SAME_VIEW) return "view";
  // Hitting left in one and right in the other, the front leg of one is the back leg of the other, and a body that leans
  // the same way into the ball leans the other way in the picture. One of them is another stroke, or a wrong answer.
  return wayOf(before) * wayOf(after) < 0 ? "way" : null;
}
/** Which way across the picture a clip's hits went: -1 left, 1 right, 0 when nothing says. */
const wayOf = (b: Filmed) => Math.sign(b.swings.reduce((n, s) => n + s.forward, 0));
const turnedBy = (a: Filmed, b: Filmed) => (a.view && b.view ? apart(a.view.turn, b.view.turn) : 0);

/**
 * What moved between two videos. `tilt` is how far the scene is turned in the after video against the before, degrees,
 * clockwise positive (level.ts), or null when that couldn't be told.
 */
export function compare(before: Filmed, after: Filmed, tilt: number | null = null): Change[] {
  const out: Change[] = [], unlike = notAlike(before, after), turned = turnedBy(before, after);
  for (const m of METRICS) {
    const [a, b] = [before, after].map((side) => side.summary.find((s) => s.id === m.id)).map((s) => s && asShown(s));
    if (!a || !b || a.middle === null || b.middle === null) continue;
    // The lean in 3D has a tip turned back swing by swing, so only in swings that kept their trunk. The picture's lean just
    // moves by it: turning a picture clockwise leans everybody in it that much more to the right.
    const read = after.swings.filter((s) => s.values[m.id] !== undefined), solid = m.id === "lean3d";
    const tips = m.level !== undefined && tilt !== null && (!solid || (read.length === b.values.length && read.every((s) => s.trunk)));
    const tooTipped = tips && Math.abs(tilt) > MOST_TIPPED, off = tips && !tooTipped && !unlike ? tilt : 0;
    const values = solid && off ? read.map((s) => s.values[m.id]! + leanOf(s.trunk!, off) - leanOf(s.trunk!)) : b.values.map((v) => v - off);
    const now = solid && off ? median(values) : b.middle - off;
    const by = now - a.middle, few = Math.min(a.values.length, values.length) < FEWEST, needed = (tips ? m.level! : m.floor) + VIEW_MOVES * turned;
    const never = unlike ?? (tooTipped ? "tilt" : few ? "few" : null);
    // The test is on the number as it was read, so leaning 8° one way and then 8° the other is 16° and not nothing. Only
    // then is it put the way round it's shown.
    const way = m.across && (Math.abs(now) > Math.abs(a.middle) ? now : a.middle) < 0 ? -1 : 1;
    out.push({
      id: m.id, before: way * a.middle, after: way * now, by: way * by, p: never ? null : chanceOf(a.values, values), real: !never && Math.abs(by) >= needed,
      why: never ?? "small", ...(off && { tilt: way * off }),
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
  // Two leans that both moved are one change to a coach, so the one that holds from more places says it.
  const flat = out.find((c) => c.id === "bodyLean"), solid = out.find((c) => c.id === "lean3d" && c.real);
  if (flat?.real && solid && !crossed(flat) && solid.by * flat.by > 0) Object.assign(flat, { real: false, why: "same" });
  if (flat && solid && Math.abs(flat.by) < Math.abs(solid.by) / 2) solid.deep = true;
  // Real changes first, biggest against their floor, so the one that matters is on top.
  return out.sort((x, y) => Number(y.real) - Number(x.real) || Math.abs(y.by) / metric(y.id).floor - Math.abs(x.by) / metric(x.id).floor);
}

/** A number as a coach reads it. */
export function show(id: MetricId, v: number): string {
  const { unit, across } = metric(id);
  if (unit === "deg") return `${Math.round(across ? Math.abs(v) : v)}°`;
  if (unit === "ms") return v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${Math.round(v / 10) * 10} ms`;
  return `${Math.round(v * 100)}%`;
}
export function showBy(id: MetricId, by: number): string {
  const s = show(id, Math.abs(by));
  return `${/^0\D/.test(s) ? "" : by > 0 ? "+" : "−"}${s}`;
}
/** True when it went from one side to the other, by numbers a coach can see. */
export const crossed = (c: Change) => metric(c.id).across !== undefined && c.before * c.after < 0 && Math.min(Math.abs(c.before), Math.abs(c.after)) >= 0.5;
/** How much a change moved by. Going from one side to the other is neither more nor less, so it has no sign. In degrees it
 *  is the gap between the two numbers as they are shown, so nobody reads 48° to 50° as +3°. */
export function moved(c: Change): string {
  const by = metric(c.id).unit === "deg" ? Math.round(c.after) - Math.round(c.before) : c.by;
  return crossed(c) ? show(c.id, by) : showBy(c.id, by);
}
/** Why a change isn't called, as the page says it beside the numbers. */
export const WHY_NOT_CALLED: Record<NotCalled, string> = {
  view: "not compared: filmed from different angles",
  old: "not compared: open the older video again",
  hand: "not compared: one was read as right-handed, the other as left-handed",
  way: "not compared: they were hitting left in one video and right in the other",
  tilt: "not compared: the phone was tipped much further over in one video",
  few: `too few swings to call: it takes ${FEWEST} in each video`,
  small: "too small a change to call",
  same: "changed too, with the lean in 3D",
};
/** "leaning over more", "more upright", or "no clear change" when it isn't called. */
export function wordFor(c: Change): string {
  if (!c.real) return "no clear change";
  const m = metric(c.id);
  if (crossed(c)) return m.across!;
  return `${c.by > 0 ? m.more : m.less}${c.deep ? ", towards or away from the camera" : ""}`;
}
