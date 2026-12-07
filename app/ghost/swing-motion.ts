// The long exposure behind a figure on /ghost: the hitting wrist's path through the swing and a few
// earlier poses of the arm, as strobes. Display only: every point is a joint read from the swing
// file, where the file has it. Plain TypeScript with no three.js (as swing.ts).

import type { Vec3 } from "@/lib/ghost/types";
import type { Hand, LoadedSwing, SkeletonPose } from "./swing";

/** How a figure has moved so far, in the figure's own coordinates (the scene draws it). */
export type FigureMotion = {
  /** The hitting wrist at every frame of the swing. The same array for the same swing, so it is drawn once. */
  path: readonly Vec3[];
  /** One flag per path point: the file marks the wrist guessed on that frame. */
  pathGuessed: readonly boolean[];
  /** How many path points the replay has passed. */
  played: number;
  /** Where the wrist is now, to join the path to the figure. Null when the file marks it guessed now. */
  tip: Vec3 | null;
  /** Earlier poses of the swing. `age` runs from 0 (now) to 1 (gone): older strobes are fainter. */
  echoes: readonly { pose: SkeletonPose; age: number }[];
  hand: Hand;
};

const WRIST: Record<Hand, number> = { R: 16, L: 15 };
/** Seconds of swing between strobe poses, and how many stay behind the figure. */
const STROBE_GAP_S = 0.025;
const STROBES = 8;
const NONE_GUESSED: readonly boolean[] = [];

type Exposure = {
  path: Vec3[];
  pathGuessed: boolean[];
  /** Frames between strobe poses. */
  every: number;
  /** Strobe poses by frame, made when first shown. */
  poses: Map<number, SkeletonPose>;
};

const exposures = new WeakMap<LoadedSwing, Partial<Record<Hand, Exposure>>>();

function exposure(s: LoadedSwing, hand: Hand): Exposure {
  let byHand = exposures.get(s);
  if (!byHand) exposures.set(s, (byHand = {}));
  let made = byHand[hand];
  if (!made) {
    const wrist = WRIST[hand];
    made = byHand[hand] = {
      path: s.swing.frames.map((frame) => frame.joints[wrist]),
      pathGuessed: s.swing.frames.map((_, i) => s.guessed.frames[i]?.[wrist] === true),
      every: Math.max(1, Math.round(s.swing.fps * STROBE_GAP_S)),
      poses: new Map(),
    };
  }
  return made;
}

/**
 * The exposure at timeline time tau (seconds from contact). `now` is the pose the figure is drawn
 * in at tau (samplePose), so the path ends exactly at the drawn wrist. Strobes sit on fixed frames
 * of the swing, so they hold still while the figure moves on, and fade as it leaves them behind.
 */
export function motionAt(s: LoadedSwing, hand: Hand, tau: number, now: SkeletonPose): FigureMotion {
  const made = exposure(s, hand);
  const frames = s.swing.frames;
  const end = frames.length - 1;
  const t = Math.min(Math.max(s.contactT + tau, frames[0].t), frames[end].t);
  // The last frame at or before t.
  let last = 0;
  let high = end;
  while (last < high) {
    const middle = (last + high + 1) >> 1;
    if (frames[middle].t <= t) last = middle;
    else high = middle - 1;
  }
  const span = last < end ? frames[last + 1].t - frames[last].t : 0;
  const position = last + (span > 0 ? (t - frames[last].t) / span : 0); // in frames, with the fraction

  const echoes: { pose: SkeletonPose; age: number }[] = [];
  for (let frame = Math.floor(position / made.every) * made.every; frame >= 0; frame -= made.every) {
    const age = (position - frame) / (STROBES * made.every);
    if (age >= 1) break;
    let pose = made.poses.get(frame);
    if (!pose) {
      pose = { joints: frames[frame].joints, racket: null, guessed: s.guessed.frames[frame] ?? NONE_GUESSED };
      made.poses.set(frame, pose);
    }
    echoes.push({ pose, age });
  }

  const wrist = WRIST[hand];
  return {
    path: made.path,
    pathGuessed: made.pathGuessed,
    played: last + 1,
    tip: now.guessed[wrist] === true ? null : now.joints[wrist],
    echoes,
    hand,
  };
}
