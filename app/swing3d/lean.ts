// How far over the body is at the hit, from the tracker's 3D points instead of the flat picture. The picture's lean is
// only the part of it that shows from where the camera stands: aryan's own 21 swings, filmed by two phones at once,
// read 5 or 6 degrees from one and 18 or 19 from the other. In 3D they read 20 from both.
//
// Nothing here is on the page. It is for app/swing to pick up, and docs/frontier/BODY3D.md says what it was tested on
// and what it can't do. It never says which way the body leans: that failed its test.

import { LM, SEEN, median, type Pose } from "../swing/measure";

/** Pictures this near the hit are read, ms, and at least this many of them. */
export const BESIDE_MS = 40;
export const FEWEST_PICTURES = 3;
/** Readings further apart than this across those pictures are the tracker jumping, not a body moving, degrees. */
export const JUMP = 12;

const deg = (r: number) => (r * 180) / Math.PI;

/**
 * The trunk's angle from upright in one picture, 0 to 180 degrees, or null when it can't be seen. `turned` is how far
 * the scene is turned clockwise in the picture, degrees, when that is known (`turnBetween` in app/filming/level.ts).
 */
export function leanIn(pose: Pose, turned = 0): number | null {
  const w = pose.w, need = [LM.lShoulder, LM.rShoulder, LM.lHip, LM.rHip];
  if (!w || need.some((i) => !w[i] || (pose.p[i]?.v ?? 0) < SEEN)) return null;
  const along = (k: 0 | 1 | 2) => (w[LM.lShoulder][k] + w[LM.rShoulder][k] - w[LM.lHip][k] - w[LM.rHip][k]) / 2;
  const x = along(0), up = -along(1), z = along(2), size = Math.hypot(x, up, z);
  if (!(size > 0)) return null;
  // Clockwise in the picture sends an upright body's shoulders to the right, so the scene is turned back to the left.
  const r = (turned * Math.PI) / 180;
  return deg(Math.acos(Math.max(-1, Math.min(1, (up * Math.cos(r) + x * Math.sin(r)) / size))));
}

/** The lean at a hit: the middle of the pictures round it. Null when too few show it, or the tracker jumped. */
export function leanAt(poses: readonly Pose[], hit: number, turned = 0): number | null {
  const near = poses.filter((p) => Math.abs(p.t - hit) <= BESIDE_MS);
  const got = near.flatMap((p) => leanIn(p, turned) ?? []);
  if (got.length < FEWEST_PICTURES || got.length < near.length / 2) return null;
  return Math.max(...got) - Math.min(...got) > JUMP ? null : median(got);
}
