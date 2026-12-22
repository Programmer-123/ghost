// Where a good swing goes when it's laid over a miss: the same size of player, standing in the same place at the moment
// of the hit, and from there each moves as they moved. Lengths are in heights of the video's own picture, x to the right
// and y down. For drawing only: the page gives no number about the body. No browser calls, so ghost.test.ts can run it.

import { DRAWN, type Moving } from "../swing/body";
import { LM, median, type Hand, type Spot } from "../swing/measure";

/** A good one, and a miss. */
export type Which = "good" | "miss";
export type Box = { x: number; y: number; w: number; h: number };
/** One swing as it is drawn. Every time is ms from its hit. */
export type Film = {
  aspect: number;
  poses: Moving[];
  /** The pictures kept, and the part of the video each one shows. None for a made-up player. */
  times: number[];
  pictures: Blob[];
  crop: Box;
};

/** What is played of a swing, ms from the hit: from a server's arms going up to the end of the swing. */
export const FROM = -1200, TO = 400;
/** The shape of the window: a phone held up. */
export const WIDE = 4, HIGH = 5;

const at = (s: Spot, aspect: number) => ({ x: s.x * aspect, y: s.y });
const mid = (a: { x: number; y: number }, b: { x: number; y: number }) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
const far = (a: { x: number; y: number }, b: { x: number; y: number }) => Math.hypot(a.x - b.x, a.y - b.y);

/** The body at a moment, between the two pictures either side of it. Null when neither is near: nothing is made up. */
export function bodyAt(poses: readonly Moving[], t: number): Spot[] | null {
  let a: Moving | null = null, b: Moving | null = null;
  for (const p of poses) {
    if (p.t <= t && (!a || p.t > a.t)) a = p;
    if (p.t >= t && (!b || p.t < b.t)) b = p;
  }
  if (!a || !b || b.t - a.t > 150) return (a && t - a.t <= 60 ? a : b && b.t - t <= 60 ? b : null)?.points ?? null;
  const k = b.t > a.t ? (t - a.t) / (b.t - a.t) : 0, to = b.points;
  return a.points.map((s, i) => ({ x: s.x + (to[i].x - s.x) * k, y: s.y + (to[i].y - s.y) * k, v: Math.min(s.v, to[i].v) }));
}

/** How big the player is in the picture: shoulders to hips to ankles, the middle of the whole swing, however they bend. */
function sizeOf({ poses, aspect }: Film): number {
  return median(poses.map(({ points }) => {
    const q = points.map((s) => at(s, aspect));
    const legs = (far(q[LM.lHip], q[LM.lKnee]) + far(q[LM.lKnee], q[LM.lAnkle]) + far(q[LM.rHip], q[LM.rKnee]) + far(q[LM.rKnee], q[LM.rAnkle])) / 2;
    return far(mid(q[LM.lShoulder], q[LM.rShoulder]), mid(q[LM.lHip], q[LM.rHip])) + legs;
  }));
}
/** Where they stand at the hit: under the hips, on the lower foot. By the hips when no foot was seen. */
function standsAt({ poses, aspect }: Film): { x: number; y: number; feet: boolean } | null {
  const body = bodyAt(poses, 0);
  if (!body) return null;
  const hip = mid(at(body[LM.lHip], aspect), at(body[LM.rHip], aspect)), feet = [LM.lAnkle, LM.rAnkle].filter((i) => body[i].v >= DRAWN).map((i) => body[i].y);
  return feet.length === 2 ? { x: hip.x, y: Math.max(...feet), feet: true } : { ...hip, feet: false };
}

/** A point of the good one's video, put on the miss's. */
export type Put = (p: { x: number; y: number }) => { x: number; y: number };
export type Laid = { /** The good one's on the miss's. */ put: Put; scale: number; /** The part of each video that is shown, the players in the same place in both. */ windows: Record<Which, Box> };

/** Room left round the joints for what the tracker doesn't give: the racket, the head and the feet. In player sizes. */
const ROOM = { side: 0.38, top: 0.42, foot: 0.1 };
/** The part of the swing the window is made to fit, ms. Somebody running in from further away comes in from its edge. */
const FITS = { from: -800, to: 250 };

export function laid(good: Film, miss: Film): Laid | null {
  const [a, b] = [standsAt(good), standsAt(miss)], [own, theirs] = [sizeOf(good), sizeOf(miss)];
  if (!a || !b || !(own > 0.02) || !(theirs > 0.02)) return null;
  const scale = theirs / own;
  // One with no feet to stand on and one with: both go by the hips.
  const by = (f: Film, s: { x: number; y: number; feet: boolean }) => (a.feet && b.feet) || !s.feet ? s : { ...s, y: mid(at(bodyAt(f.poses, 0)![LM.lHip], f.aspect), at(bodyAt(f.poses, 0)![LM.rHip], f.aspect)).y };
  const [from, to] = [by(good, a), by(miss, b)];
  const put: Put = (p) => ({ x: to.x + (p.x - from.x) * scale, y: to.y + (p.y - from.y) * scale });
  const joints = (f: Film, where: Put) => f.poses.filter((q) => q.t >= FITS.from && q.t <= FITS.to).flatMap((q) => Object.values(LM).filter((i) => q.points[i].v >= DRAWN).map((i) => where(at(q.points[i], f.aspect))));
  const all = [...joints(miss, (p) => p), ...joints(good, put)];
  if (!all.length) return null;
  const xs = all.map((p) => p.x), ys = all.map((p) => p.y);
  const x0 = Math.min(...xs) - ROOM.side * theirs, x1 = Math.max(...xs) + ROOM.side * theirs, y0 = Math.min(...ys) - ROOM.top * theirs, y1 = Math.max(...ys) + ROOM.foot * theirs;
  // No more room than there is video to fill it with, unless the two swings themselves need it.
  const wide = (across: number, down: number) => Math.max(across, (down * WIDE) / HIGH), needs = wide(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) * 1.06;
  const w = Math.min(wide(x1 - x0, y1 - y0), Math.max(needs, Math.min(miss.aspect, WIDE / HIGH))), h = (w * HIGH) / WIDE;
  // Feet near the bottom of the window, as somebody stands in a photograph.
  const window = { x: (x0 + x1 - w) / 2, y: y1 - h, w, h };
  const box = within(window, miss.aspect);
  return { put, scale, windows: { miss: box, good: { x: from.x + (box.x - to.x) / scale, y: from.y + (box.y - to.y) / scale, w: box.w / scale, h: box.h / scale } } };
}
/** The window moved, where it can be, so there is video in all of it. */
function within(b: Box, aspect: number): Box {
  const inside = (from: number, long: number, all: number) => (long >= all ? (all - long) / 2 : Math.min(all - long, Math.max(0, from)));
  return { ...b, x: inside(b.x, b.w, aspect), y: inside(b.y, b.h, 1) };
}

/** The picture nearest a moment. */
export const nearestTo = (times: readonly number[], t: number) => times.reduce((best, x, i) => (Math.abs(x - t) < Math.abs(times[best] - t) ? i : best), 0);

/** Which hand has the racket: the one that went further, past the hips, in the last fifth of a second before the hit. */
export function handOf({ poses, aspect }: Film): Hand {
  const last = poses.filter((p) => p.t >= -200 && p.t <= 20).sort((a, b) => a.t - b.t);
  const went = (wrist: number) => last.reduce((sum, { points }, i) => {
    const was = last[i - 1]?.points;
    if (!was || points[wrist].v < DRAWN || was[wrist].v < DRAWN) return sum;
    const from = (q: readonly Spot[]) => {
      const [hand, hips] = [at(q[wrist], aspect), mid(at(q[LM.lHip], aspect), at(q[LM.rHip], aspect))];
      return { x: hand.x - hips.x, y: hand.y - hips.y };
    };
    return sum + far(from(points), from(was));
  }, 0);
  return went(LM.lWrist) > went(LM.rWrist) ? "left" : "right";
}

/** How sure the tracker has to be of the hand before its path is drawn: behind the body it guesses, and the path shakes. */
const PATH = 0.7;
/** The playing hand's way through the swing, eased between the pictures: a run of points for each stretch it was seen. */
export function trail({ poses, aspect }: Film, hand: Hand): { t: number; x: number; y: number }[][] {
  const wrist = hand === "right" ? LM.rWrist : LM.lWrist, runs: { t: number; x: number; y: number }[][] = [[]];
  for (const p of [...poses].sort((a, b) => a.t - b.t)) {
    const last = runs[runs.length - 1];
    if (p.points[wrist].v < PATH) { if (last.length) runs.push([]); continue; }
    last.push({ t: p.t, ...at(p.points[wrist], aspect) });
  }
  // One or two points on their own are a guess in the middle of a blur, not a path.
  return runs.filter((r) => r.length > 3).map(eased);
}
type Step = { t: number; x: number; y: number };
/** The same run with three points between every two, on a curve that goes through all of them. */
function eased(run: readonly Step[]): Step[] {
  const slope = (i: number) => {
    const [a, b] = [run[Math.max(0, i - 1)], run[Math.min(run.length - 1, i + 1)]], d = b.t - a.t;
    return { x: (b.x - a.x) / d, y: (b.y - a.y) / d };
  };
  return run.flatMap((a, i) => {
    const b = run[i + 1];
    if (!b) return [a];
    const [m, n, d] = [slope(i), slope(i + 1), b.t - a.t];
    return [0, 0.25, 0.5, 0.75].map((u) => {
      const [h0, h1, h2, h3] = [2 * u ** 3 - 3 * u ** 2 + 1, (u ** 3 - 2 * u ** 2 + u) * d, 3 * u ** 2 - 2 * u ** 3, (u ** 3 - u ** 2) * d];
      return { t: a.t + u * d, x: h0 * a.x + h1 * m.x + h2 * b.x + h3 * n.x, y: h0 * a.y + h1 * m.y + h2 * b.y + h3 * n.y };
    });
  });
}
