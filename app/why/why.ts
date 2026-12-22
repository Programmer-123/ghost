// One video of one shot, every ball marked in or out by somebody watching: is there anything the player's body did
// differently on the ones that went in? The numbers, how sure a difference has to be and what may be said about it are
// the body check's own (../swing). This file splits one video's swings by the marks, asks `compare`, and works out what
// to say when the answer is "nothing clear", which with twenty balls it usually is.
//
// It says what was different. It never says that's why a ball went in. No React and no browser calls, so why.test.ts can
// run it. No measure is named here: a new one in METRICS is read, compared and shown by itself.

import { bodyOf, viewOf, withWay, type Body } from "../swing/body";
import { FEWEST, SAME_VIEW, chanceOf, CHANCE, compare, type Change, type Filmed } from "../swing/compare";
import { METRICS, apart, metric, readSwing, summarise, whyNot, type Hand, type MetricId, type Pose, type Told } from "../swing/measure";

export type Mark = "in" | "out";
/** One of their balls: when it was hit, ms on the video's clock, and how it was marked. */
export type Ball = { t: number; mark: Mark };
/** One video's swings, the good ones and the misses apart. `shown` is empty in both: the swing drawn is in ghost.ts. */
export type Halves = Record<Mark, Body>;

export const countOf = (balls: readonly Ball[], mark: Mark) => balls.filter((b) => b.mark === mark).length;
/** The ball a swing was: a swing's time is its picture's, a few ms from the hit. */
const ballAt = (balls: readonly Ball[], t: number) => balls.reduce<Ball | null>((best, b) => (best && Math.abs(best.t - t) <= Math.abs(b.t - t) ? best : b), null);

/**
 * Every ball read once and then split by its mark. Read together, because which way they were hitting is worked out from
 * all of a video's swings, and must be the same answer for both halves.
 */
export function halvesOf(poses: readonly Pose[], balls: readonly Ball[], hand: Hand, aspect: number, fps: number, made: number): Halves {
  const all = bodyOf(poses, balls.map((b) => b.t).sort((a, b) => a - b), hand, aspect, fps, false, made);
  return splitBy(all, balls);
}
export function splitBy(all: Body, balls: readonly Ball[]): Halves {
  const half = (mark: Mark): Body => {
    const swings = all.swings.filter((s) => ballAt(balls, s.t)?.mark === mark), view = viewOf(swings, all.hand);
    const { made, hand, aspect, fps, byHand } = all;
    return { made, hand, aspect, fps, byHand, swings, summary: summarise(swings), ...(view && { view }), shown: null };
  };
  return { in: half("in"), out: half("out") };
}
/** The coach's answer to which way they were hitting, given once for the whole video. */
export const told = (h: Halves, way: Told): Halves => ({ in: withWay(h.in, way), out: withWay(h.out, way) });

/**
 * What was different on the ones that went in, `before` being the misses. It is one video, so the phone didn't move and
 * nothing is refused for how it was filmed, as two videos can be. The floors are the body check's, untouched: they are
 * what the tracker gets wrong on one swing, and it's no better inside one video. A body turned further round to the
 * phone still moves these numbers with nothing else changed, so that much more is still asked of a difference.
 */
export function differences(h: Halves): Change[] {
  const turned = h.in.view && h.out.view ? Math.min(SAME_VIEW, apart(h.in.view.turn, h.out.view.turn)) : 0;
  const from = (b: Body, turn: number): Filmed => ({ ...b, view: { turn, arm: "near" } });
  return compare(from(h.out, 0), from(h.in, turned), 0);
}

// ---- what there was to go on ----------------------------------------------------------------------------------------

/** More balls of one kind, so that there are enough to compare, and how many balls that is at the rate they're going. */
export type Short = { mark: Mark; more: number; balls: number | null };
/** Until some have been read: how many of a video's swings a number usually comes from, at the worst. */
const READABLE = 0.5;

/** Which kind there are too few of, for the number that is nearest to having enough. Null when one could be compared. */
export function shortOf(h: Halves, balls: readonly Ball[]): Short[] | null {
  const need = (mark: Mark, id: MetricId) => {
    const read = h[mark].summary.find((s) => s.id === id)?.values.length ?? 0;
    return { mark, missing: Math.max(0, FEWEST - read), share: Math.max(READABLE, read / (h[mark].swings.length || Infinity)) };
  };
  const each = METRICS.map(({ id }) => (["in", "out"] as const).map((mark) => need(mark, id)));
  const sum = (n: (typeof each)[number]) => n[0].missing + n[1].missing;
  const best = each.reduce((a, b) => (sum(b) < sum(a) ? b : a));
  if (!sum(best)) return null;
  return best.filter((n) => n.missing).map(({ mark, missing, share }) => {
    const more = Math.ceil(missing / share), rate = countOf(balls, mark) / (balls.length || 1);
    return { mark, more, balls: rate ? Math.ceil(more / rate) : null };
  });
}

/** Fewer than this many of either kind and "mostly at the end" would be about one or two balls. */
const BUNCH = 3;
/**
 * The misses all came late, or early. Then a body that was different on them may only be a body that was tired, or not
 * warm yet, and the page has to say so. The same test as a number's, asked of the balls' places in the order they were hit.
 */
export function bunched(balls: readonly Ball[]): "late" | "early" | null {
  const order = [...balls].sort((a, b) => a.t - b.t), places = (mark: Mark) => order.flatMap((b, i) => (b.mark === mark ? [i] : []));
  const [ins, outs] = [places("in"), places("out")];
  if (Math.min(ins.length, outs.length) < BUNCH || chanceOf(ins, outs) >= CHANCE) return null;
  const mean = (xs: number[]) => xs.reduce((n, x) => n + x, 0) / xs.length;
  return mean(outs) > mean(ins) ? "late" : "early";
}

/** What the page has to say. */
export type Answer = {
  /** Different for certain, the biggest first. */
  different: Change[];
  /** Compared, and too close to call. */
  close: Change[];
  /** Not compared, each with its reason, as the page says it. */
  left: { id: MetricId; why: string }[];
  short: Short[] | null;
  bunch: "late" | "early" | null;
};
export function answerOf(h: Halves, balls: readonly Ball[]): Answer {
  const all = differences(h), tested = (c: Change) => c.p !== null;
  const left = METRICS.filter(({ id }) => !all.some((c) => c.id === id && tested(c))).map(({ id }) => {
    const [a, b] = (["out", "in"] as const).map((mark) => h[mark].summary.find((s) => s.id === id));
    // A number that was read, but on too few of one kind, says that. Anything else is the reason it couldn't be.
    const why = (a?.middle === null && a.why) || (b?.middle === null && b.why) || null;
    const few = [a, b].some((s) => (s?.of ?? 0) < FEWEST) || !why;
    return { id, why: few ? `it takes ${FEWEST} of each that can be read` : whyNot(id, why!) };
  });
  return { different: all.filter((c) => c.real), close: all.filter((c) => !c.real && tested(c)), left, short: shortOf(h, balls), bunch: bunched(balls) };
}

// ---- which two to draw ----------------------------------------------------------------------------------------------

/**
 * The swing nearest the middle of its half, as its own time: a typical good one or a typical miss, not the best or the
 * worst. When something was different it's judged by that, so the drawing shows what the words say.
 */
export function typical(half: Body, by: readonly MetricId[] = []): number | null {
  const ids = by.length ? by : METRICS.map((m) => m.id);
  let best: number | null = null, least = Infinity;
  for (const s of half.swings) {
    let gap = 0, n = 0;
    for (const id of ids) {
      const middle = half.summary.find((x) => x.id === id)?.middle ?? null, v = s.values[id];
      if (middle === null || v === undefined) continue;
      gap += Math.abs(v - middle) / metric(id).floor;
      n += 1;
    }
    // More of its numbers read is a body more clearly seen, which is worth more than being a little nearer the middle.
    const score = n ? gap / n - n : 1e6;
    if (score < least) [least, best] = [score, s.t];
  }
  return best;
}

// ---- which pictures to read -----------------------------------------------------------------------------------------

/** What the numbers need round a hit, ms, and what is read of the two swings that are drawn. */
export const NEAR = { before: 300, after: 100 } as const;
export const WHOLE = { before: 1000, after: 350 } as const;
/** Pictures a second across those. The hit's own and the ones either side are always read, at the video's own rate. */
const RATE = 30;

/** Middle of a picture's time on screen, ms, so a jump to it lands on it. */
export const timeOf = (k: number, fps: number) => ((k + 0.5) * 1000) / fps;
/** The pictures to read round a hit, by their number in the video, the nearest to the hit first. */
export function picturesOf(hit: number, reach: { before: number; after: number }, fps: number, seconds: number): number[] {
  const each = 1000 / fps, step = Math.max(1, Math.round(fps / RATE)), at = Math.floor(hit / each), want = new Set([at, at - 1, at + 1]);
  for (let k = at; k * each >= hit - reach.before; k -= step) want.add(k);
  for (let k = at; k * each <= hit + reach.after; k += step) want.add(k);
  return [...want].filter((k) => k >= 0 && timeOf(k, fps) < seconds * 1000).sort((a, b) => Math.abs(a - at) - Math.abs(b - at));
}

/** The next hit to read: the first marked as one of theirs, else the one that will be marked next. `marks` are the
 *  hits in order, null where nobody has said yet. Ones that aren't theirs are never read. */
export function nextToRead(marks: readonly { t: number; mark: Mark | "not" | null }[], read: (t: number) => boolean): number | null {
  const open = marks.filter((m) => m.mark !== "not" && !read(m.t));
  return (open.find((m) => m.mark) ?? open[0])?.t ?? null;
}

/**
 * True when a swing's whole second gives it a number, or another number, that the pictures near the hit didn't. Then one
 * of the measures looks further back than NEAR, and every swing needs its whole second.
 */
export function looksFurther(near: readonly Pose[], whole: readonly Pose[], hits: readonly number[], hand: Hand, aspect: number): boolean {
  const same = (a = {}, b = {}) => JSON.stringify(Object.entries(a).sort()) === JSON.stringify(Object.entries(b).sort());
  return hits.some((t) => ([-1, 1] as const).some((way) => {
    const [a, b] = [near, whole].map((poses) => readSwing(poses, t, hand, aspect, [], METRICS, way));
    return !same(a?.values, b?.values);
  }));
}
