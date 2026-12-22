/**
 * Reads the shape of a swing from where the playing hand goes, seen by a camera that faces your chest.
 *
 * You stand facing the screen as if it were the side wall, so the swing runs across the picture and its shape is there to
 * see: how high the hand is before the ball bounces, and whether it comes up again in front afterwards. Everything is in
 * torso lengths (shoulders to hips) from the middle of the shoulders, so size and distance don't matter.
 *
 * What one camera can't see is not here: the racket's face, the grip, the wrist, or how far you are from the ball.
 */
import { LM, type Body, type Hand } from "./swing";

/** Where the hand is: `u` towards the front wall, `v` up, from the middle of the shoulders. The hips are at v = -1. */
export interface Place { t: number; u: number; v: number }

/**
 * Hand up: a quarter of a torso below the shoulders or higher, on the racket side. On 34 of aryan's real forehands the
 * hand sat at -0.05 four tenths of a second before contact. In 327 filmed practice swings without a ball (THETIS), 85%
 * of the experts' got this high and 62% of the beginners'. README, "What was checked".
 */
export const UP = { v: -0.25, u: -0.05 };
/** Swung through: the hand is back up at the chest, in front. At real contact it was at the hips (v = -0.97). */
export const THROUGH = { v: -0.45, u: 0.05, low: -0.9, high: -0.3 };
/** How long after the hit the hand has to come up (ms). On the real forehands it was highest 0.19 s after. */
export const FINISH_MS = 430;
/** Where the hand meets the ball, in front of the chest's middle. Real hands got here within about 0.015 s of contact. */
export const CONTACT_U = 0.3;
const KEEP_MS = 4000, GAP_MS = 220, REST_MS = 320;
/** The hand must have been this far back within this long, and pass the chest at least this fast (torso lengths a second). */
const BACK = -0.22, BACK_MS = 700, SLOWEST = 2.6;

/** One swing: the hand came from behind and passed in front of the chest. */
export interface Pass { /** When the hand reached the place it meets the ball (ms). */ at: number; /** How fast it was going. Never scored. */ rate: number }

export class Shape {
  places: Place[] = [];
  private last = -1e9;
  constructor(readonly hand: Hand) {}

  /** Take in one picture. Returns the swing if the hand has just come through. */
  push(body: Body): Pass | null {
    const wrist = body.points[this.hand === "right" ? LM.rWrist : LM.lWrist];
    if ((wrist.visibility ?? 1) < 0.3) return null;
    // The camera sees a right-hander's front wall on the picture's right; the mirrored screen shows it on the left.
    this.places.push({ t: body.t, u: ((wrist.x - body.cx) / body.torso) * (this.hand === "right" ? 1 : -1), v: (body.cy - wrist.y) / body.torso });
    while (this.places.length && this.places[0].t < body.t - KEEP_MS) this.places.shift();
    return this.passed();
  }
  private passed(): Pass | null {
    const n = this.places.length, a = this.places[n - 2], b = this.places[n - 1];
    if (!a || a.u >= 0 || b.u < 0 || b.t <= a.t || b.t - a.t > GAP_MS || b.v > 0.5) return null;
    // Speed over at least 30 ms, so a 60-a-second camera isn't twice as shaky as a 30.
    const from = this.places.findLast((p) => b.t - p.t >= 30) ?? a, rate = ((b.u - from.u) / (b.t - from.t)) * 1000;
    if (rate < SLOWEST || !this.places.some((p) => p.t >= b.t - BACK_MS && p.u <= BACK)) return null;
    const crossed = a.t + (-a.u / (b.u - a.u)) * (b.t - a.t), at = crossed + Math.min(110, (CONTACT_U / rate) * 1000);
    if (at - this.last < REST_MS) return null;
    this.last = at; return { at, rate };
  }

  get now(): Place | null { return this.places[this.places.length - 1] ?? null; }
  between(from: number, to: number) { return this.places.filter((p) => p.t >= from && p.t <= to); }
  /** Was the hand up at any moment between these times? */
  up(from: number, to: number) { return this.between(from, to).some(isUp); }
  /** How far the hand came back up in front: 0 stopped low, 1 all the way. Null while no picture has come in. */
  finish(from: number, to: number): number | null { return finishOf(this.between(from, to)); }
}

export const isUp = (p: Place) => p.v >= UP.v && p.u <= UP.u;
export function finishOf(places: Place[]): number | null {
  if (!places.length) return null;
  const top = Math.max(THROUGH.low, ...places.filter((p) => p.u >= THROUGH.u).map((p) => p.v));
  return Math.min(1, (top - THROUGH.low) / (THROUGH.high - THROUGH.low));
}
/** The finish that counts as swinging through. */
export const FULL = (THROUGH.v - THROUGH.low) / (THROUGH.high - THROUGH.low);

/**
 * The cyan guide: the hand's path through one forehand, time in ms from the hit. Up to just after the hit it is the middle of
 * 34 of aryan's own real forehands, filmed side-on on 11 December 2026. The finish is where a coaching page puts it, at
 * the shoulder (squashchamps.com), because his own varied too much there to be a guide. Elbow included, to draw an arm.
 */
export const GUIDE: [t: number, u: number, v: number, eu: number, ev: number][] = [
  [-900, 0.3, -0.72, -0.12, -0.62], [-620, -0.62, -0.2, -0.72, -0.24], [-400, -0.67, -0.03, -0.82, -0.08], [-250, -0.67, 0.03, -0.81, 0], [-150, -0.65, 0, -0.8, -0.12], [-100, -0.55, -0.3, -0.66, -0.34],
  [-50, -0.16, -0.78, -0.24, -0.52], [0, 0.29, -0.97, -0.01, -0.63], [50, 0.68, -0.97, 0.24, -0.63], [100, 0.8, -0.78, 0.38, -0.56], [150, 0.74, -0.5, 0.4, -0.48], [220, 0.6, -0.2, 0.36, -0.4], [330, 0.5, -0.08, 0.3, -0.36], [480, 0.46, -0.2, 0.22, -0.4], [900, 0.3, -0.72, -0.12, -0.62],
];
export function guideAt(since: number) {
  const s = Math.max(GUIDE[0][0], Math.min(GUIDE[GUIDE.length - 1][0], since)), i = Math.max(1, GUIDE.findIndex((g) => g[0] >= s)), a = GUIDE[i - 1], b = GUIDE[i], w = (s - a[0]) / (b[0] - a[0]);
  // Smooth through the knots, so the arm doesn't tick from one to the next.
  const p = GUIDE[Math.max(0, i - 2)], n = GUIDE[Math.min(GUIDE.length - 1, i + 1)];
  const at = (k: 1 | 2 | 3 | 4) => {
    const gap = b[0] - a[0], ma = ((b[k] - p[k]) / (b[0] - p[0] || 1)) * gap, mb = ((n[k] - a[k]) / (n[0] - a[0] || 1)) * gap, w2 = w * w, w3 = w2 * w;
    return (2 * w3 - 3 * w2 + 1) * a[k] + (w3 - 2 * w2 + w) * ma + (3 * w2 - 2 * w3) * b[k] + (w3 - w2) * mb;
  };
  return { u: at(1), v: at(2), eu: at(3), ev: at(4) };
}
