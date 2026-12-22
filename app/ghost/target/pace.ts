// How high to aim on the front wall for a landing zone at each pace: a harder ball comes back further, so it has to
// be aimed lower. The heights are PREDICTED by the repo's ball flight from ASSUMED speeds and contact spots
// (services/targetmode/pace.py). pace.json is that module's own output (`python -m targetmode pace --write`), and its
// tests check that the file is up to date. No React, so player.test.ts can run it.

import TABLE from "./pace.json";
import type { Floor, ShotId } from "./target";

export const PACE_IDS = ["easy", "medium", "hard"] as const;
export type PaceId = (typeof PACE_IDS)[number];

/** The ball's speed off the racket at each pace, km/h (ASSUMED). */
export const PACE_KMH: Record<PaceId, number> = TABLE.speeds_kmh;

type Heights = Record<PaceId, (number | null)[]>;
const HEIGHTS = TABLE.heights_m as Partial<Record<ShotId, Heights>>;
const DEPTHS: readonly number[] = TABLE.depths_m;
/** The guide box is never drawn smaller or bigger than this, above and below its middle. */
const HALF_M = [0.15, 0.6] as const;

/** Does pace move this shot's aim (the drives)? */
export function hasPace(shot: ShotId | undefined): shot is ShotId {
  return Boolean(shot && HEIGHTS[shot]);
}

export type Guide = {
  y_m: number;
  half_height_m: number;
  /** False when a ball at this pace is predicted to fall short of the zone's middle however high it goes. */
  reaches: boolean;
};

/** Where on the front wall to aim so the first bounce lands in the zone, at this pace; null for a shot with no pace. */
export function aimFor(shot: ShotId | undefined, pace: PaceId, floor: Floor): Guide | null {
  if (!hasPace(shot)) return null;
  const known = (HEIGHTS[shot] as Heights)[pace].flatMap((h, i) => (h === null ? [] : [[DEPTHS[i], h] as const]));
  if (known.length === 0) return null;
  const [first, last] = [known[0], known[known.length - 1]];
  const at = (z: number): number => {
    if (z <= first[0]) return first[1];
    for (let i = 1; i < known.length; i++) {
      const [z0, h0] = known[i - 1];
      const [z1, h1] = known[i];
      if (z <= z1) return h0 + ((h1 - h0) * (z - z0)) / (z1 - z0);
    }
    return last[1];
  };
  const half = (at(floor.z_m + floor.half_length_m) - at(floor.z_m - floor.half_length_m)) / 2;
  return {
    y_m: Math.round(at(floor.z_m) * 100) / 100,
    half_height_m: Math.round(Math.min(HALF_M[1], Math.max(HALF_M[0], half)) * 100) / 100,
    reaches: floor.z_m <= last[0],
  };
}
