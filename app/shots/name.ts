// Which shot was that? From the body round one hit: forehand, backhand, overhead, or "not sure".
//
// A plain rule, not a trained model. Seen from above, a right-hander's forehand turns anticlockwise: the racket hand
// goes round the body from their right to their left and the shoulders turn the same way. A backhand turns the other
// way. A left-hander is the mirror image. Turning about the body's own upright looks the same from any side of the
// court, so the rule doesn't care where the phone stood. An overhead (a serve or a smash) is hit with the racket hand
// well above the shoulders. The numbers below were set on some people's swings and tested once on others' (README).
//
// It names the side the ball was hit from and nothing else. A drive, a drop and a boast are the same body with a
// different ball, so it never claims to tell those apart. No React and no browser calls, so name.test.ts can run it.

import { LM, type Hand, type Pose, type Spot3 } from "../swing/measure";

export type Kind = "forehand" | "backhand" | "overhead";
export type Named = {
  /** Null is "not sure". */
  kind: Kind | null;
  /** How far the racket hand and the shoulders went round the body; + is the forehand way. */
  turn: number;
  /** The racket hand's highest point over the shoulders, in torso lengths. */
  high: number;
};

/** What has to be read round a hit, ms, and the gap between the pictures the rule looks at. */
export const LOOK = { before: 267, after: 267, step: 1000 / 15 } as const;
/** Under this much turn either way it says "not sure". */
export const LEAST_TURN = 0.5;
/** A racket hand this far over the shoulders is an overhead; within `NEAR_HIGH` under that it is "not sure". */
export const HIGH = 0.7;
export const NEAR_HIGH = 0.2;
/** The longest gap in the tracked pictures that is still bridged, ms. */
const GAP = 250;

type V3 = readonly [number, number, number];
const mid = (a: V3, b: V3): V3 => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];

/** The body at a moment, between the two pictures either side of it. Null where there are none near enough. */
function at(poses: readonly (Pose & { w: Spot3[] })[], t: number): V3[] | null {
  const k = poses.findIndex((p) => p.t >= t);
  if (k < 0) {
    const last = poses[poses.length - 1];
    return last && t - last.t <= LOOK.step / 2 ? last.w : null;
  }
  const b = poses[k], a = poses[k - 1];
  if (!a) return b.t - t <= LOOK.step / 2 ? b.w : null;
  if (b.t - a.t > GAP) return null;
  const s = (t - a.t) / (b.t - a.t || 1);
  return a.w.map((p, i) => [p[0] + (b.w[i][0] - p[0]) * s, p[1] + (b.w[i][1] - p[1]) * s, p[2] + (b.w[i][2] - p[2]) * s] as const);
}

/** The shot at `hit` (ms), or null when the body couldn't be followed round it. `poses` in time order. */
export function nameShot(poses: readonly Pose[], hit: number, hand: Hand): Named | null {
  const seen = poses.filter((p): p is Pose & { w: Spot3[] } => !!p.w && p.t >= hit - LOOK.before - GAP && p.t <= hit + LOOK.after + GAP);
  const bodies: V3[][] = [];
  for (let t = hit - LOOK.before; t <= hit + LOOK.after + 1; t += LOOK.step) {
    const b = at(seen, t);
    if (b) bodies.push(b);
    else if (bodies.length) break;
  }
  if (bodies.length < 6) return null;
  const torsos = bodies.map((b) => {
    const s = mid(b[LM.lShoulder], b[LM.rShoulder]), h = mid(b[LM.lHip], b[LM.rHip]);
    return Math.hypot(s[0] - h[0], s[1] - h[1], s[2] - h[2]);
  }).sort((a, b) => a - b);
  const size = torsos[torsos.length >> 1];
  if (!(size > 0)) return null;

  // Seen from above, about the middle of the trunk, in torso lengths. The tracker's x is the picture's right and its z
  // is away from the camera, so (x, z) is the floor. A left-hander is turned into a right-hander by swapping the arms
  // and the direction.
  const wrist = hand === "right" ? LM.rWrist : LM.lWrist, sign = hand === "right" ? 1 : -1;
  const reach = bodies.map((b) => {
    const c = mid(mid(b[LM.lShoulder], b[LM.rShoulder]), mid(b[LM.lHip], b[LM.rHip]));
    return [(b[wrist][0] - c[0]) / size, (b[wrist][2] - c[2]) / size] as const;
  });
  const chest = bodies.map((b) => [(b[LM.lShoulder][0] - b[LM.rShoulder][0]) / size, (b[LM.lShoulder][2] - b[LM.rShoulder][2]) / size] as const);
  let sweep = 0, trunk = 0;
  for (let i = 1; i < bodies.length; i += 1) {
    const [x, z, dx, dz] = step(reach[i - 1], reach[i]);
    sweep += x * dz - z * dx;
    const [cx, cz, ex, ez] = step(chest[i - 1], chest[i]);
    trunk += (cx * ez - cz * ex) / (cx * cx + cz * cz + 0.05);
  }
  const turn = sign * (sweep + trunk);
  const high = Math.max(...bodies.map((b) => (mid(b[LM.lShoulder], b[LM.rShoulder])[1] - b[wrist][1]) / size)); // y is down
  const kind: Kind | null = high >= HIGH ? "overhead" : high >= HIGH - NEAR_HIGH || Math.abs(turn) < LEAST_TURN ? null : turn > 0 ? "forehand" : "backhand";
  return { kind, turn, high };
}

/** The middle of a small move, and the move. */
function step(a: readonly [number, number], b: readonly [number, number]): [number, number, number, number] {
  return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, b[0] - a[0], b[1] - a[1]];
}
