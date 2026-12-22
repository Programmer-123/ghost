// One clip's body numbers, ready to show and keep: every hit read, the clip's middle and spread for each number, and
// the one swing that sits closest to the middle, to draw. No React and no browser calls but the types, so
// measure.test.ts can run it.

import type { Refused } from "./contact";
import { METRICS, LM, metric, nearest, readSwing, summarise, type Hand, type Pose, type Spot, type Summary, type SwingRead } from "./measure";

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
  /**
   * The sounds in the clip that weren't this player's hit, and why (contact.ts). Missing on a body kept before that was
   * checked: some of its swings may have been measured when the ball reached the wall, so it isn't compared.
   */
  refused?: Refused[];
  /** The swing drawn: closest to the clip's middle on every number that could be read. */
  shown: { t: number; points: Spot[]; forward: -1 | 0 | 1 } | null;
};

export function bodyOf(poses: readonly Pose[], hits: readonly number[], hand: Hand, aspect: number, fps: number, byHand: boolean, made = Date.now()): Body {
  const swings = hits.map((t) => readSwing(poses, t, hand, aspect)).filter((s): s is SwingRead => !!s);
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
  return {
    made, hand, aspect, fps, byHand, swings, summary,
    shown: best && at >= 0 ? { t: best.t, points: poses[at].p, forward: best.forward } : null,
  };
}

/** The lines of a body, as pairs of point numbers. Face and hands left out: they say nothing here and clutter it. */
export const BONES: readonly [number, number][] = [
  [LM.lShoulder, LM.rShoulder], [LM.lHip, LM.rHip], [LM.lShoulder, LM.lHip], [LM.rShoulder, LM.rHip],
  [LM.lShoulder, LM.lElbow], [LM.lElbow, LM.lWrist], [LM.rShoulder, LM.rElbow], [LM.rElbow, LM.rWrist],
  [LM.lHip, LM.lKnee], [LM.lKnee, LM.lAnkle], [LM.rHip, LM.rKnee], [LM.rKnee, LM.rAnkle],
];

/**
 * A body moved so its hips are at (0, 0), scaled so its torso is 1 long, with up as up and forward to the right, so two
 * swings filmed from different distances or sides can be laid over each other.
 */
export function lineUp(points: readonly Spot[], aspect: number, forward: -1 | 0 | 1): { x: number; y: number; v: number }[] {
  const p = points.map((s) => ({ x: s.x * aspect, y: -s.y, v: s.v }));
  const hip = { x: (p[LM.lHip].x + p[LM.rHip].x) / 2, y: (p[LM.lHip].y + p[LM.rHip].y) / 2 };
  const sh = { x: (p[LM.lShoulder].x + p[LM.rShoulder].x) / 2, y: (p[LM.lShoulder].y + p[LM.rShoulder].y) / 2 };
  const torso = Math.hypot(sh.x - hip.x, sh.y - hip.y) || 1;
  const flip = forward === -1 ? -1 : 1;
  return p.map((s) => ({ x: ((s.x - hip.x) / torso) * flip, y: (s.y - hip.y) / torso, v: s.v }));
}

/** Numbers this clip can show, in the page's order. */
export const shownOf = (b: Body) => METRICS.map((m) => b.summary.find((s) => s.id === m.id)!).filter((s) => s.middle !== null);
