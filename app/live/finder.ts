// Finds each swing while the camera is running, from the playing hand alone. There is no microphone: asking an iPhone
// for one turns its own sound down and can stop the camera when the page speaks, and the cue is the whole point.
//
// A swing is the hand coming down from up behind and going right across the body in under a third of a second. The
// hit is taken as the moment the hand has done most of that journey. How close that is to the real hit, on hits timed
// by their sound, is in the README. No React and no browser calls, so live.test.ts can run it.

import { LM, SEEN_ARM, type Hand, type Spot } from "../swing/measure";

/** How far across and down the hand must go, in torso lengths, and how quickly. */
export const SWING = { across: 0.95, down: 0.35, low: -0.5, within: 330 } as const;
/** How much of the journey across is done when the ball is hit. */
export const HIT_SHARE = 0.85;
/** The swing is looked at once this long has passed since it was noticed, so its far end is in view, ms. */
const SETTLE_MS = 230;
/** Two swings are at least this far apart, ms. */
export const APART_MS = 1200;
const KEEP_MS = 1200;
/** Hips that move this many torso lengths between two pictures are somebody else's, or the tracker lost its place. */
const JUMP = 0.6;

/** The hand from the middle of the shoulders, in torso lengths: `u` across the picture, `v` up. */
type Place = { t: number; u: number; v: number };
/** `t`: the hit, ms on the pictures' own clock. `way`: +1 when the hand went to the picture's right. */
export type Found = { t: number; way: -1 | 1 };

export class SwingFinder {
  private places: Place[] = [];
  private hips: { t: number; x: number; y: number } | null = null;
  private torso = 0;
  private due: { at: number; way: -1 | 1 } | null = null;
  private last = -Infinity;

  constructor(private readonly side: Hand) {}

  /** Take in one picture's body, or null when nobody was seen. Returns the swing that has just finished, if one has. */
  push(t: number, p: readonly Spot[] | null, aspect: number): Found | null {
    if (p) this.see(t, p, aspect);
    if (!this.due) {
      const way = this.journey(t - SWING.within - 40, t)?.way;
      if (way && t - this.last > APART_MS) this.due = { at: t + SETTLE_MS, way };
      return null;
    }
    if (t < this.due.at) return null;
    const { at, way } = this.due, j = this.journey(at - SETTLE_MS - 450, t, way);
    this.due = null;
    if (!j) return null;
    this.last = j.t;
    return { t: j.t, way };
  }

  /** The longest quick journey across, with the hand coming down, between two times. */
  private journey(from: number, to: number, only?: -1 | 1): Found | null {
    const ps = this.places.filter((p) => p.t >= from && p.t <= to);
    let best: { a: number; b: number; far: number } | null = null;
    for (let a = 0; a < ps.length; a += 1) {
      for (let b = a + 1; b < ps.length && ps[b].t - ps[a].t <= SWING.within; b += 1) {
        const du = ps[b].u - ps[a].u, far = Math.abs(du);
        if (far < SWING.across || (only && Math.sign(du) !== only) || ps[b].v > SWING.low || ps[a].v - ps[b].v < SWING.down) continue;
        if (!best || far > best.far + 1e-9) best = { a, b, far };
      }
    }
    if (!best) return null;
    const way = ps[best.b].u > ps[best.a].u ? 1 : -1, mark = ps[best.a].u + way * best.far * HIT_SHARE;
    for (let i = best.a + 1; i <= best.b; i += 1) {
      const p = ps[i - 1], q = ps[i];
      if ((q.u - mark) * way >= 0) return { t: p.t + ((mark - p.u) / (q.u - p.u || 1)) * (q.t - p.t), way };
    }
    return { t: ps[best.b].t, way };
  }

  private see(t: number, p: readonly Spot[], aspect: number) {
    const mid = (a: number, b: number) => ({ x: ((p[a].x + p[b].x) / 2) * aspect, y: (p[a].y + p[b].y) / 2 });
    const s = mid(LM.lShoulder, LM.rShoulder), h = mid(LM.lHip, LM.rHip), size = Math.hypot(s.x - h.x, s.y - h.y);
    if (!(size > 0.02)) return;
    if (this.hips && t - this.hips.t < 500 && Math.hypot(h.x - this.hips.x, h.y - this.hips.y) > JUMP * Math.max(this.torso, size)) {
      this.places = [];
      this.due = null;
      this.torso = 0;
    }
    this.hips = { t, ...h };
    this.torso = this.torso ? this.torso + (size - this.torso) * 0.1 : size;
    const w = p[this.side === "right" ? LM.rWrist : LM.lWrist];
    // A hand at full speed is a blur. Its place is still used, since only the whole journey counts, but not a pure guess.
    if (w.v < SEEN_ARM / 3) return;
    this.places.push({ t, u: (w.x * aspect - s.x) / this.torso, v: (s.y - w.y) / this.torso });
    while (this.places.length && this.places[0].t < t - KEEP_MS) this.places.shift();
  }
}
