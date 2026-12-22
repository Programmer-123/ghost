/**
 * The body as thirteen points, in torso lengths from the middle of the shoulders, x to the screen's right and y down.
 * Yours comes from the camera, mirrored, so your front hand is on the front wall's side of the screen. The other player and the
 * cyan guide are drawn from the guide swing in shape.ts.
 */
import { guideAt } from "./shape";
import { LM, type Body, type Hand, type Point } from "./swing";

/** nose, shoulders, elbows, wrists, hips, knees, ankles; left before right, as the player's own sides. */
export const JOINTS = [LM.nose, LM.lShoulder, LM.rShoulder, LM.lElbow, LM.rElbow, LM.lWrist, LM.rWrist, LM.lHip, LM.rHip, LM.lKnee, LM.rKnee, LM.lAnkle, LM.rAnkle] as const;
export const BONES: [number, number][] = [[1, 2], [1, 3], [3, 5], [2, 4], [4, 6], [1, 7], [2, 8], [7, 8], [7, 9], [9, 11], [8, 10], [10, 12]];
export interface Joint { x: number; y: number; on: boolean }
export type Figure = Joint[];

const STANDING: [number, number][] = [[0, -0.46], [-0.34, 0], [0.34, 0], [-0.42, 0.52], [0.42, 0.52], [-0.4, 0.98], [0.4, 0.98], [-0.2, 1], [0.2, 1], [-0.32, 1.85], [0.32, 1.85], [-0.38, 2.72], [0.38, 2.72]];

/** Legs the camera can't see are drawn standing, below wherever your hips are. Nothing is judged from them. */
export function figureOf(body: Body): Figure {
  const f: Figure = JOINTS.map((k) => { const p: Point = body.points[k]; return { x: -(p.x - body.cx) / body.torso, y: (p.y - body.cy) / body.torso, on: (p.visibility ?? 1) > 0.4 }; });
  // In a mirror your left hand is on the left.
  for (const hip of [7, 8]) if (!f[hip].on) f[hip] = { x: STANDING[hip][0], y: 1, on: true };
  for (const [leg, above] of [[9, 7], [10, 8], [11, 9], [12, 10]]) if (!f[leg].on) f[leg] = { x: f[above].x + STANDING[leg][0] - STANDING[above][0], y: f[above].y + STANDING[leg][1] - STANDING[above][1], on: true };
  return f;
}

export const wristOf = (hand: Hand) => (hand === "right" ? 6 : 5);
export const elbowOf = (hand: Hand) => (hand === "right" ? 4 : 3);

/** The same body turned round, so a left-hander can share a court with a right-hander: their swing goes towards the same front wall. */
const SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11];
export const turned = (f: Figure): Figure => SWAP.map((i) => ({ ...f[i], x: -f[i].x }));

/** Ease one figure towards another, so 30 camera pictures a second look smooth on a 60 or 120 Hz screen. */
export function ease(from: Figure | null, to: Figure, share: number): Figure {
  if (!from) return to;
  return to.map((p, i) => ({ x: from[i].x + (p.x - from[i].x) * share, y: from[i].y + (p.y - from[i].y) * share, on: p.on }));
}

/**
 * Where the racket's head is, in the same units. The camera can't see a racket you aren't holding, so this is a rule: it
 * carries on from the forearm, and points up while the hand is up behind you.
 */
export function racketOf(f: Figure, hand: Hand) {
  const w = f[wristOf(hand)], e = f[elbowOf(hand)], front = hand === "right" ? -1 : 1, u = w.x * front;
  let dx = w.x - e.x, dy = w.y - e.y - 0.12; const n = Math.hypot(dx, dy) || 1; dx /= n; dy /= n;
  const up = Math.max(0, Math.min(1, (0.85 - w.y) / 0.5)) * Math.max(0, Math.min(1, (0.15 - u) / 0.4));
  dx = dx * (1 - up) + -front * 0.42 * up; dy = dy * (1 - up) - 0.9 * up; const m = Math.hypot(dx, dy) || 1;
  return { x: w.x + (dx / m) * 1.14, y: w.y + (dy / m) * 1.14, dx: dx / m, dy: dy / m };
}

/** A whole player making the guide swing. `since`: ms since the hit (negative before). `stride`: where in a step they are. */
export function guideFigure(since: number, hand: Hand, stride = 0, running = 0): Figure {
  const g = guideAt(since), s = hand === "right" ? -1 : 1, turn = Math.max(-1, Math.min(1, g.u * 1.1)), at = (u: number, v: number): Joint => ({ x: u * s, y: -v, on: true });
  const step = Math.sin(stride) * running, lift = Math.max(0, Math.cos(stride)) * running, other = Math.max(0, -Math.cos(stride)) * running;
  const near = at(-0.08 + turn * 0.22, 0.01), far = at(0.08 - turn * 0.22, 0), elbow = at(g.eu, g.ev), wrist = at(g.u, g.v), hold = at(0.52 - turn * 0.3, -0.42), idle = at(0.7 - turn * 0.5, -0.62);
  const back = at(-0.17, -1), front = at(0.17, -1), kneeB = at(-0.4 - step * 0.35, -1.78 + lift * 0.12), kneeF = at(0.46 + step * 0.35, -1.76 + other * 0.12), footB = at(-0.62 - step * 0.75, -2.72 + lift * 0.4), footF = at(0.66 + step * 0.75, -2.72 + other * 0.4);
  // Your hitting side is the back foot, on a forehand.
  return hand === "right" ? [at(0.05, 0.46), far, near, hold, elbow, idle, wrist, front, back, kneeF, kneeB, footF, footB] : [at(0.05, 0.46), near, far, elbow, hold, wrist, idle, back, front, kneeB, kneeF, footB, footF];
}
