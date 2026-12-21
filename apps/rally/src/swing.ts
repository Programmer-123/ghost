/**
 * Finds swings in a stream of body landmarks from an ordinary camera.
 *
 * It looks only at how fast the playing arm moves relative to the shoulders, in torso lengths a second, so it doesn't
 * matter how far away the player stands, which way they face or how tall they are. The swing's time is the moment the
 * arm is fastest: elbow speed plus half the wrist's. The wrist alone blurs and jumps; with the elbow the moment is
 * steadier and the hand going back is easier to tell from the swing itself (README, "What was checked").
 */

export type Hand = "left" | "right";
export interface Point { x: number; y: number; visibility?: number }

export interface Swing {
  /** When the arm was fastest, on the same clock as the frames (ms). */
  at: number;
  /** When we knew about it: the frame after the peak (ms). */
  seenAt: number;
  /** Peak arm speed, torso lengths a second. */
  speed: number;
  /** Height of the hand at the peak: 1 at the shoulders, 0 at the hips. */
  height: number;
}

export interface Body {
  t: number;
  /** Shoulder centre and torso length in frame heights, not mirrored. */
  cx: number; cy: number; torso: number;
  hand: { x: number; y: number };
  /** Arm speed, torso lengths a second. */
  speed: number;
  /** The landmarks, x scaled by the frame's aspect so both axes share a unit. */
  points: Point[];
}

/** MediaPipe pose landmark numbers. */
export const LM = { nose: 0, lEar: 7, rEar: 8, lShoulder: 11, rShoulder: 12, lElbow: 13, rElbow: 14, lWrist: 15, rWrist: 16, lHip: 23, rHip: 24, lKnee: 25, rKnee: 26, lAnkle: 27, rAnkle: 28 } as const;

/** Slowest peak that can count, whatever the player's own speed: below this it's a gesture, not a swing. */
const FLOOR = 2.6;
/** A peak must reach this share of the player's usual one to be looked at. */
const SHARE = 0.38;
/** From this share up it is the swing. Below, it may be the hand going back, so wait to see if a faster peak follows. */
const SURE = 0.8;
const WAIT_MS = 130;
/** How long after passing that speed the arm usually peaks. Only a first guess; the peak itself corrects it. */
const RISE_MS = 20;
/** Faster than any arm: the tracker has jumped to another point. Real full-pace drives peaked between 14 and 36. */
const CEILING = 60;
/** The arm must slow to this share of the peak before another swing can start. */
const SETTLE = 0.45;
const REST_MS = 260;
/** With a gap longer than this between frames there is no speed to measure. */
const GAP_MS = 220;
/** Speed is measured over at least this long, so a 60-a-second camera isn't twice as shaky as a 30. */
const SPAN_MS = 25;
const MIN_VISIBLE = 0.3;

const mid = (a: Point, b: Point) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
const seen = (p: Point | undefined, least = 0.5) => !!p && (p.visibility ?? 1) >= least;

/** Head, shoulders and at least one hand in view: enough to play. Hips help but a seated player may hide them. */
export function framing(points: Point[] | null, aspect: number): "none" | "close" | "far" | "edge" | "top" | "ok" {
  if (!points || !seen(points[LM.lShoulder]) || !seen(points[LM.rShoulder]) || !seen(points[LM.nose])) return "none";
  const l = points[LM.lShoulder], r = points[LM.rShoulder];
  const width = Math.hypot((l.x - r.x) * aspect, l.y - r.y);
  const height = torsoOf(points.map((p) => ({ ...p, x: p.x * aspect })));
  const size = Math.max(width * 1.35, height);
  if (size > 0.62) return "close";
  if (size < 0.09) return "far";
  const c = mid(l, r);
  // Room for the hand to swing inside the picture on both sides.
  if (c.x * aspect < size * 0.7 || (1 - c.x) * aspect < size * 0.7) return "edge";
  if (points[LM.nose].y < 0.1) return "top";
  return "ok";
}

function torsoOf(p: Point[]) {
  const sh = mid(p[LM.lShoulder], p[LM.rShoulder]);
  const wide = Math.hypot(p[LM.lShoulder].x - p[LM.rShoulder].x, p[LM.lShoulder].y - p[LM.rShoulder].y) * 1.35;
  if (!seen(p[LM.lHip], 0.4) && !seen(p[LM.rHip], 0.4)) return wide;
  const hp = mid(p[LM.lHip], p[LM.rHip]);
  return Math.max(wide, Math.hypot(sh.x - hp.x, sh.y - hp.y));
}

/** A hand held up beside the head, wrist above the chin and elbow below it. Returns which one, "both", or null. */
export function raisedHand(points: Point[] | null): Hand | "both" | null {
  if (!points || !seen(points[LM.nose])) return null;
  const chin = points[LM.nose].y * 0.65 + mid(points[LM.lShoulder], points[LM.rShoulder]).y * 0.35;
  const up = (wrist: number, elbow: number) => seen(points[wrist], 0.3) && points[wrist].y < chin && points[wrist].y < points[elbow].y;
  const l = up(LM.lWrist, LM.lElbow), r = up(LM.rWrist, LM.rElbow);
  return l && r ? "both" : l ? "left" : r ? "right" : null;
}

interface Sample { t: number; speed: number; height: number }
export interface Rise { at: number; height: number }
export interface Reading {
  body: Body | null;
  /** The arm has just passed the speed only your swing reaches: the hit can start now, a frame or two before its peak. */
  rise: Rise | null;
  /** The finished reading, with the swing's true time. Follows every rise, unless the camera loses you. */
  swing: Swing | null;
}

export class SwingFinder {
  hand: Hand;
  /** The player's usual peak speed. Learned from their swings, so a gentle swing counts as much as a hard one. */
  usual: number;
  private recent: number[] = [];
  private torso = 0;
  private places: { t: number; x: number; y: number; ex: number; ey: number }[] = [];
  private past: Sample[] = [];
  private held: Swing | null = null;
  private armed = true;
  private lastSwing = -1e9;
  private peak = 0;
  private rising = false;

  constructor(hand: Hand, usual = 0) { this.hand = hand; this.usual = usual; }

  get threshold() { return Math.max(FLOOR, this.usual * SHARE); }

  /** Learn from a swing the player meant. The upper third of the last nine, so a few half swings don't lower the bar. */
  learn(speed: number) {
    this.recent.push(speed);
    if (this.recent.length > 9) this.recent.shift();
    const sorted = [...this.recent].sort((a, b) => a - b);
    this.usual = sorted[Math.floor((sorted.length - 1) * 0.67)];
  }

  push(t: number, raw: Point[] | null, aspect: number): Reading {
    if (!raw || !seen(raw[LM.lShoulder], MIN_VISIBLE) || !seen(raw[LM.rShoulder], MIN_VISIBLE)) return this.lose();
    const points = raw.map((p) => ({ ...p, x: p.x * aspect }));
    const size = torsoOf(points);
    if (!(size > 0.02)) return this.lose();
    this.torso = this.torso ? this.torso + (size - this.torso) * 0.12 : size;
    const c = mid(points[LM.lShoulder], points[LM.rShoulder]);
    const wrist = points[this.hand === "right" ? LM.rWrist : LM.lWrist];
    const elbow = points[this.hand === "right" ? LM.rElbow : LM.lElbow];
    const x = (wrist.x - c.x) / this.torso, y = (wrist.y - c.y) / this.torso;
    const ex = (elbow.x - c.x) / this.torso, ey = (elbow.y - c.y) / this.torso;
    const body: Body = { t, cx: c.x, cy: c.y, torso: this.torso, hand: { x: wrist.x, y: wrist.y }, speed: 0, points };

    const latest = this.places[this.places.length - 1], last = this.places.findLast((p) => t - p.t >= SPAN_MS);
    if (latest && (t <= latest.t || t - latest.t > GAP_MS)) this.places = [];
    this.places.push({ t, x, y, ex, ey }); if (this.places.length > 8) this.places.shift();
    if (!last || this.places.length < 2) { this.past = []; return { body, rise: null, swing: null }; }
    const speed = (Math.hypot(x - last.x, y - last.y) / 2 + Math.hypot(ex - last.ex, ey - last.ey)) / ((t - last.t) / 1000);
    if (speed > CEILING || !seen(wrist, MIN_VISIBLE)) { this.past = []; this.places = []; return { body, rise: null, swing: null }; }
    body.speed = speed;
    // A speed between two frames belongs halfway between them, and so does the hand's height.
    this.past.push({ t: (t + last.t) / 2, speed, height: 1 - (y + last.y) / 2 });
    if (this.past.length > 3) this.past.shift();
    if (!this.armed) {
      this.peak = Math.max(this.peak, speed);
      if (speed < Math.max(this.peak * SETTLE, FLOOR * 0.7)) this.armed = true;
      return { body, rise: null, swing: null };
    }
    const swing = this.judge(t), now = this.past[this.past.length - 1];
    let rise: Rise | null = null;
    if (!swing && !this.rising && this.usual > 0 && speed >= Math.max(this.threshold, this.usual * SURE) && now.t - this.lastSwing >= REST_MS) {
      this.rising = true; rise = { at: now.t + RISE_MS, height: now.height };
    }
    if (swing) this.rising = false;
    return { body, rise, swing };
  }

  private judge(t: number): Swing | null {
    if (this.past.length === 3) {
      const [a, b, d] = this.past;
      const top = b.speed >= this.threshold && b.speed >= a.speed && b.speed > d.speed && b.t - this.lastSwing >= REST_MS;
      if (top && b.speed > (this.held?.speed ?? 0)) this.held = { at: b.t + topOf(a, b, d), seenAt: t, speed: b.speed, height: b.height };
    }
    const held = this.held;
    if (!held || (held.speed < this.usual * SURE && t - held.at < WAIT_MS)) return null;
    this.held = null; this.armed = false; this.peak = held.speed; this.lastSwing = held.at;
    return { ...held, seenAt: t };
  }

  private lose(): Reading { this.places = []; this.past = []; this.held = null; this.rising = false; return { body: null, rise: null, swing: null }; }
}

/** Where a curve through three speeds has its top, as an offset from the middle one (ms). */
function topOf(a: Sample, b: Sample, d: Sample) {
  const l = b.t - a.t, r = d.t - b.t;
  if (l <= 0 || r <= 0) return 0;
  const sl = (b.speed - a.speed) / l, sr = (d.speed - b.speed) / r;
  if (sl - sr <= 0) return 0;
  // The slope is sl at -l/2 and sr at +r/2; it is zero in between.
  const at = -l / 2 + (sl / (sl - sr)) * ((l + r) / 2);
  return Math.max(-l / 2, Math.min(r / 2, at));
}
