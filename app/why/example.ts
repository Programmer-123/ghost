// Two made-up sets of twenty forehands, so a coach can see what the page gives back before they film anything: one where
// nothing was clearly different, as most sets turn out, and one where something was. The player is worked out here, joint
// by joint, and goes through the same code as a real one. Always labelled MOCK. The tests use the same player.

import { LM, type Pose, type Spot, type Spot3 } from "../swing/measure";
import type { Film } from "./ghost";
import { FROM, TO } from "./ghost";
import { answerOf, halvesOf, typical, type Ball, type Halves } from "./why";

/** A run of numbers that is the same every time. */
export function dice(seed: number) {
  let s = seed >>> 0 || 1;
  const next = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 2 ** 32);
  for (let i = 0; i < 5; i += 1) next();
  /** Somewhere round nothing, most often within 1 of it. */
  const near = () => Math.sqrt(-2 * Math.log(next() || 1e-9)) * Math.cos(2 * Math.PI * next());
  return { next, near };
}

/** One made-up forehand, by a right-hander seen side on and hitting to the right. Degrees at the hit, metres, and how
 *  much slower than usual they swung. */
export type Swing = { knee: number; lean: number; reach?: number; along?: number; slow?: number; /** How far the tracker is out, degrees. */ out?: { knee: number; lean: number } };

type Key = readonly [t: number, x: number, y: number];
// Metres from the hips (the hands from the neck), up as up. Time is ms from the hit.
const HAND: readonly Key[] = [[-1100, 0.24, -0.32], [-820, 0.14, -0.26], [-620, -0.28, -0.02], [-460, -0.5, 0.1], [-320, -0.56, 0.02], [-200, -0.52, -0.2], [-110, -0.36, -0.4], [-50, -0.06, -0.43], [0, 0.26, -0.33], [50, 0.49, -0.17], [110, 0.5, 0.06], [190, 0.3, 0.22], [300, 0.1, 0.22], [450, 0.04, 0.14]];
const OTHER: readonly Key[] = [[-1100, 0.28, -0.28], [-820, 0.22, -0.2], [-620, 0.24, -0.06], [-460, 0.4, 0], [-320, 0.5, -0.03], [-200, 0.46, -0.08], [-110, 0.32, -0.16], [0, 0.12, -0.22], [110, 0.06, -0.16], [300, 0.14, 0.02], [450, 0.16, 0.06]];
const FRONT: readonly Key[] = [[-1100, 0.14, 0], [-560, 0.14, 0], [-420, 0.26, 0.07], [-280, 0.5, 0.02], [-220, 0.54, 0], [450, 0.54, 0]];
const BACK: readonly Key[] = [[-1100, -0.16, 0], [-760, -0.16, 0], [-640, -0.24, 0.04], [-540, -0.3, 0], [-40, -0.3, 0], [110, -0.27, 0.06], [300, -0.12, 0.1], [450, -0.02, 0.06]];
/** Hips across, and how far they are turned to the camera, 0 side on to 1 square to it. */
const HIPS: readonly Key[] = [[-1100, 0, 0.3], [-820, -0.02, 0.45], [-560, -0.09, 0.9], [-320, -0.02, 1], [-160, 0.1, 0.95], [0, 0.2, 0.7], [150, 0.25, 0.35], [450, 0.27, 0.2]];
/** Body lean away from the hit's own, degrees, and how much of the hit's knee bend is there. */
const POSTURE: readonly Key[] = [[-1100, 4, 0.55], [-820, 1, 0.6], [-560, -6, 0.75], [-320, -5, 0.8], [-160, -2, 0.95], [0, 0, 1], [60, 1, 0.98], [150, 2, 0.8], [450, 1, 0.5]];

/** Between the points either side, easing through each of them. */
function along(keys: readonly Key[], t: number, i: 1 | 2): number {
  if (t <= keys[0][0]) return keys[0][i];
  const k = keys.findIndex((q) => q[0] >= t);
  if (k < 0) return keys[keys.length - 1][i];
  const [a, b] = [keys[k - 1], keys[k]], slope = (j: number) => {
    const [p, q, r] = [keys[j - 1], keys[j], keys[j + 1]];
    if (!p || !r || (q[i] - p[i]) * (r[i] - q[i]) <= 0) return 0;
    return (r[i] - p[i]) / (r[0] - p[0]);
  };
  const d = b[0] - a[0], u = (t - a[0]) / d, [m, n] = [slope(k - 1) * d, slope(k) * d];
  return a[i] * (2 * u ** 3 - 3 * u ** 2 + 1) + m * (u ** 3 - 2 * u ** 2 + u) + b[i] * (3 * u ** 2 - 2 * u ** 3) + n * (u ** 3 - u ** 2);
}

type V = { x: number; y: number };
const BODY = { torso: 0.5, shoulders: 0.19, hips: 0.12, leg: 0.43, upper: 0.3, fore: 0.27, ankle: 0.09 };
/** The joint between two ends of a limb, bent to the side asked for. */
function joint(a: V, b: V, one: number, two: number, side: 1 | -1): V {
  const d = Math.min(Math.hypot(b.x - a.x, b.y - a.y), (one + two) * 0.999) || 1e-6, u = { x: (b.x - a.x) / d, y: (b.y - a.y) / d };
  const w = (d * d + one * one - two * two) / (2 * d), h = Math.sqrt(Math.max(0, one * one - w * w));
  return { x: a.x + u.x * w - u.y * h * side, y: a.y + u.y * w + u.x * h * side };
}

/** Half the picture's height in metres is up at the player's waist: how big they are in it, and where. */
const VIEW = { metres: 2.5, floor: 0.9, x: 0.8 };
export const ASPECT = 16 / 9;

export function swingPoses(s: Swing, hit: number, fps: number, reach: { before: number; after: number }, rand = dice(1)): Pose[] {
  const { knee, lean, reach: far = 1, along: up = 0, slow = 1, out = { knee: 0, lean: 0 } } = s, poses: Pose[] = [];
  const each = 1000 / fps;
  for (let k = Math.max(0, Math.ceil((hit - reach.before) / each)); (k + 0.5) * each <= hit + reach.after; k += 1) {
    const at = (k + 0.5) * each, t = (at - hit) / slow, square = along(HIPS, t, 2);
    const feet = { l: { x: along(FRONT, t, 1), y: BODY.ankle + along(FRONT, t, 2) }, r: { x: along(BACK, t, 1), y: BODY.ankle + along(BACK, t, 2) } };
    // As low as the front knee's bend puts them, once the front foot is down; before that, on whichever leg is shorter.
    const bend = (Math.max(6, knee + out.knee) * along(POSTURE, t, 2) * Math.PI) / 180, long = BODY.leg * Math.sqrt(2 + 2 * Math.cos(bend));
    const hipX = along(HIPS, t, 1), hx = { l: hipX + BODY.hips * square, r: hipX - BODY.hips * square };
    const high = (foot: V, x: number, l: number) => foot.y + Math.sqrt(Math.max(0.05, l * l - (foot.x - x) ** 2));
    const [byFront, byBack] = [high(feet.l, hx.l, long), high(feet.r, hx.r, BODY.leg * 1.985)], down = Math.min(1, Math.max(0, (t + 300) / 160));
    const hipY = Math.min(byFront, byBack) * (1 - down) + byFront * down;
    // Up on the toe of the back foot when the hips are higher than that leg reaches.
    feet.r.y = Math.max(feet.r.y, hipY - Math.sqrt((BODY.leg * 1.985) ** 2 - (feet.r.x - hx.r) ** 2));
    const tip = ((lean + out.lean + along(POSTURE, t, 1)) * Math.PI) / 180, neck = { x: hipX + BODY.torso * Math.sin(tip), y: hipY + BODY.torso * Math.cos(tip) };
    const turn = Math.min(1, square + 0.05) * (t > 60 ? Math.max(-0.7, 1 - (t - 60) / 130) : 1), sh = { l: { x: neck.x + BODY.shoulders * turn, y: neck.y }, r: { x: neck.x - BODY.shoulders * turn, y: neck.y - 0.02 * square } };
    const arm = (from: V, keys: readonly Key[], more: number): [V, V] => {
      const to = { x: neck.x + along(keys, t, 1) * more, y: neck.y + along(keys, t, 2) + (keys === HAND ? up : 0) }, d = Math.hypot(to.x - from.x, to.y - from.y), most = (BODY.upper + BODY.fore) * 0.985;
      const hand = d > most ? { x: from.x + ((to.x - from.x) * most) / d, y: from.y + ((to.y - from.y) * most) / d } : to;
      return [joint(from, hand, BODY.upper, BODY.fore, t < -60 && keys === HAND ? -1 : 1), hand];
    };
    const [rElbow, rWrist] = arm(sh.r, HAND, far), [lElbow, lWrist] = arm(sh.l, OTHER, 1);
    const hips = { l: { x: hx.l, y: hipY }, r: { x: hx.r, y: hipY } };
    const points: Partial<Record<number, V>> = {
      [LM.nose]: { x: neck.x + 0.05 + 0.05 * (1 - square), y: neck.y + 0.25 }, [LM.lShoulder]: sh.l, [LM.rShoulder]: sh.r, [LM.lElbow]: lElbow, [LM.rElbow]: rElbow, [LM.lWrist]: lWrist, [LM.rWrist]: rWrist,
      [LM.lHip]: hips.l, [LM.rHip]: hips.r, [LM.lKnee]: joint(hips.l, feet.l, BODY.leg, BODY.leg, 1), [LM.rKnee]: joint(hips.r, feet.r, BODY.leg, BODY.leg, 1), [LM.lAnkle]: feet.l, [LM.rAnkle]: feet.r,
    };
    const p: Spot[] = [], w: Spot3[] = [];
    for (let i = 0; i < 33; i += 1) {
      const q = points[i];
      // A hair of shake on every point, as the tracker's have.
      const shaken = q && { x: q.x + rand.near() * 0.002, y: q.y + rand.near() * 0.002 };
      p.push(shaken ? { x: (VIEW.x + shaken.x / VIEW.metres) / ASPECT, y: VIEW.floor - shaken.y / VIEW.metres, v: 0.99 } : { x: 0, y: 0, v: 0 });
      w.push(shaken ? [shaken.x - hipX, hipY - shaken.y, 0] : [0, 0, 0]);
    }
    poses.push({ t: at, p, w });
  }
  return poses;
}

export type Example = { made: number; balls: Ball[]; halves: Halves; films: { in: Film; out: Film } };
export type Which = "same" | "different";

/** Which of the twenty were misses: ten of each, all through the set. */
const MISSES = new Set([1, 2, 5, 6, 8, 11, 12, 15, 17, 18]);
const FPS = 30;
const APART = 6200;

/** A made-up set. `same`: every ball hit by the same swing, give or take. `different`: the front knee bent more on the good ones. */
export function exampleOf(which: Which, made: number): Example {
  const rand = dice(which === "same" ? 11 : 7);
  const balls = Array.from({ length: 20 }, (_, i): Ball => ({ t: 4000 + i * APART + Math.round(rand.near() * 400), mark: MISSES.has(i) ? "out" : "in" }));
  const poses = balls.flatMap(({ t, mark }) => {
    const bent = which === "same" ? 37 : mark === "in" ? 45 : 27;
    return swingPoses({ knee: bent + rand.near() * 4.5, lean: 6 + rand.near() * 2.5, reach: 1 + rand.near() * 0.05, along: rand.near() * 0.025, slow: 1 + rand.near() * 0.05 }, t, FPS, { before: -FROM + 150, after: TO + 50 }, rand);
  });
  const halves = halvesOf(poses, balls, "right", ASPECT, FPS, made), by = answerOf(halves, balls).different.map((c) => c.id);
  const film = (mark: Ball["mark"]): Film => {
    const t = typical(halves[mark], by)!, hit = balls.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a)).t;
    return { hit, aspect: ASPECT, poses: poses.filter((p) => p.t >= hit + FROM - 60 && p.t <= hit + TO + 60).map((p) => ({ t: p.t - hit, points: p.p })), times: [], pictures: [], crop: { x: 0, y: 0, w: 1, h: 1 } };
  };
  return { made, balls, halves, films: { in: film("in"), out: film("out") } };
}

