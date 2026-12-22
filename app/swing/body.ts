// One clip's body numbers, ready to show and keep: every hit read, the clip's middle and spread for each number, and
// the one swing that sits closest to the middle, to draw. No React and no browser calls but the types, so
// measure.test.ts can run it.

import type { Refused } from "./contact";
import { METRICS, LM, around, asShown, metric, middleTurn, nearest, readSwings, summarise, tellWay, type Hand, type MetricId, type Pose, type Spot, type Summary, type SwingRead, type Told } from "./measure";

/** The least a point's `v` may be to be drawn. A part the tracker couldn't see isn't drawn where it guessed. */
export const DRAWN = 0.3;

/**
 * One picture of the drawn swing on its way to the hit. `t` is ms from the drawn picture, `shown.t`: negative before it,
 * 0 at it. `points` has the form of `shown.points` (all 33, by number), rounded, and a point the tracker didn't see is
 * { x: 0, y: 0, v: 0 }, which DRAWN leaves out.
 */
export type Moving = { t: number; points: Spot[] };

/** Where a clip's camera stood round the player at the hits: the middle of its swings' `turn`, degrees, and whether the
 *  playing arm was on the near or the far side of the body from there. */
export type View = { turn: number; arm: "near" | "far" };

export type Body = {
  /** ms since 1970. */
  made: number;
  hand: Hand;
  aspect: number;
  fps: number;
  /** True when the clip had no sound, so only the moment the coach picked was read. */
  byHand: boolean;
  swings: SwingRead[];
  summary: Summary[];
  /** Missing on bodies kept before 22 Dec 2026, which `compare` then won't call a change on. */
  view?: View;
  /** Which way they were hitting, given by the coach because the page couldn't tell. */
  told?: Told;
  /**
   * The sounds in the clip that weren't this player's hit, and why (contact.ts). Missing on a body kept before that was
   * checked: some of its swings may have been measured when the ball reached the wall, so it isn't compared.
   */
  refused?: Refused[];
  /** The swing drawn: closest to the clip's middle on every number that could be read. */
  shown: {
    t: number;
    points: Spot[];
    forward: -1 | 0 | 1;
    /**
     * The same swing's other pictures, in time order, from about 1 s before the hit to 0.1 s after. Only pictures that
     * were read: the gaps between them aren't even and may be long, and nothing is smoothed or filled in. Missing on
     * bodies kept before it was added (22 Dec 2026), and when only the hit's own picture was read.
     */
    motion?: Moving[];
  } | null;
};

/** How far back `motion` goes, ms: the 1 s the tracker reads, and a picture to spare. */
const MOVING_FROM = -1050;
/** Needed to line a body up (lineUp): a picture without them can't be placed beside another, so it's left out. */
const PLACED = [LM.lShoulder, LM.rShoulder, LM.lHip, LM.rHip];

function motionOf(poses: readonly Pose[], hit: number, hits: readonly number[]): Moving[] {
  const at = (x: number, places: number) => Number(x.toFixed(places));
  return around(poses, hit, hits)
    .filter((q) => q.t - hit >= MOVING_FROM && PLACED.every((i) => (q.p[i]?.v ?? 0) >= DRAWN))
    .sort((a, b) => a.t - b.t)
    .map((q) => ({ t: at(q.t - hit, 1), points: q.p.map((s) => (s.v >= DRAWN ? { x: at(s.x, 4), y: at(s.y, 4), v: at(s.v, 2) } : { x: 0, y: 0, v: 0 })) }));
}

/** The view a clip's swings were filmed from. Undefined when none could say. */
export function viewOf(swings: readonly SwingRead[], hand: Hand): View | undefined {
  const turns = swings.flatMap((s) => s.turn ?? []);
  if (!turns.length) return undefined;
  const turn = middleTurn(turns);
  // From the player's left (0 to 180) the right arm is the far one.
  return { turn, arm: (turn > 0) === (hand === "right") ? "far" : "near" };
}

export function bodyOf(poses: readonly Pose[], hits: readonly number[], hand: Hand, aspect: number, fps: number, byHand: boolean, made = Date.now(), refused: Refused[] = []): Body {
  const swings = readSwings(poses, hits, hand, aspect);
  const summary = summarise(swings);
  let best: SwingRead | null = null, bestGap = Infinity;
  for (const s of swings) {
    let gap = 0, n = 0;
    for (const m of summary) {
      const v = s.values[m.id];
      if (m.middle === null || v === undefined) continue;
      gap += Math.abs(v - m.middle) / metric(m.id).floor;
      n += 1;
    }
    // A swing with more of its numbers read beats one that happens to sit near the middle on one.
    const score = n ? gap / n - n * 0.5 : Infinity;
    if (score < bestGap) { bestGap = score; best = s; }
  }
  const at = best ? nearest(poses, best.t) : -1;
  const motion = best ? motionOf(poses, best.t, hits) : [], view = viewOf(swings, hand);
  return {
    made, hand, aspect, fps, byHand, swings, summary, refused, ...(view && { view }),
    shown: best && at >= 0 ? { t: best.t, points: poses[at].p, forward: best.forward, ...(motion.length > 1 && { motion }) } : null,
  };
}

/** True when the page couldn't tell which way they were hitting, so the coach is asked. */
export const asksWay = (b: Body) => b.swings.some((s) => s.either);
/** The same body with the coach's answer: every number that hangs on it read again from what was kept. */
export function withWay(b: Body, told: Told): Body {
  const swings = tellWay(b.swings, told), forward = told === "left" ? -1 : told === "right" ? 1 : 0;
  return { ...b, told, swings, summary: summarise(swings), shown: b.shown && { ...b.shown, forward } };
}

const dayOf = (ms: number) => new Date(ms).setHours(0, 0, 0, 0);
/** True when this video was read on an earlier day than `at`, a count's time: the two aren't from one visit. */
export const readBefore = (b: Body, at: number) => dayOf(b.made) < dayOf(at);

/** The lines of a body, as pairs of point numbers. Face and hands left out: they say nothing here and clutter it. */
export const BONES: readonly [number, number][] = [
  [LM.lShoulder, LM.rShoulder], [LM.lHip, LM.rHip], [LM.lShoulder, LM.lHip], [LM.rShoulder, LM.rHip],
  [LM.lShoulder, LM.lElbow], [LM.lElbow, LM.lWrist], [LM.rShoulder, LM.rElbow], [LM.rElbow, LM.rWrist],
  [LM.lHip, LM.lKnee], [LM.lKnee, LM.lAnkle], [LM.rHip, LM.rKnee], [LM.rKnee, LM.rAnkle],
];

/**
 * A body moved so its hips are at (0, 0), scaled so its torso is 1 long, with up as up and forward to the right, so two
 * swings filmed from different distances or sides can be laid over each other. `tilt` is degrees clockwise the picture is
 * turned against the one it's laid over (level.ts), taken off here so a tipped phone isn't drawn as a lean.
 */
export function lineUp(points: readonly Spot[], aspect: number, forward: -1 | 0 | 1, tilt = 0): { x: number; y: number; v: number }[] {
  const p = points.map((s) => ({ x: s.x * aspect, y: -s.y, v: s.v }));
  const hip = { x: (p[LM.lHip].x + p[LM.rHip].x) / 2, y: (p[LM.lHip].y + p[LM.rHip].y) / 2 };
  const sh = { x: (p[LM.lShoulder].x + p[LM.rShoulder].x) / 2, y: (p[LM.lShoulder].y + p[LM.rShoulder].y) / 2 };
  const torso = Math.hypot(sh.x - hip.x, sh.y - hip.y) || 1;
  const flip = forward === -1 ? -1 : 1, c = Math.cos((tilt * Math.PI) / 180) / torso, n = Math.sin((tilt * Math.PI) / 180) / torso;
  return p.map((s) => ({ x: ((s.x - hip.x) * c - (s.y - hip.y) * n) * flip, y: (s.x - hip.x) * n + (s.y - hip.y) * c, v: s.v }));
}

/** One of a clip's numbers as it may be shown. Undefined on a body kept before the page had it. */
export function numberOf(b: Body, id: MetricId): Summary | undefined {
  const s = b.summary.find((x) => x.id === id);
  return s && asShown(s);
}
/** Numbers this clip can show, in the page's order. */
export const shownOf = (b: Body) => METRICS.flatMap((m) => numberOf(b, m.id) ?? []).filter((s) => s.middle !== null);
