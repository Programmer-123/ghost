// The example on the front page: a made-up player, one real picture, and five balls to call In or Out. Everything in it
// is made up and says so, except the sums: the count is what the visitor taps, and what it means comes from the same
// test every real result gets. No React, so try.test.ts can run it.

import { floorFor, verdict, type Count, type Verdict } from "../coach/plan";

type Point = [x: number, y: number];
export type Pick = {
  id: "knees" | "feet" | "chest";
  title: string;
  /** What the player is told, as a coach would say it. */
  cue: string;
  /** Drawn on the picture, in its own pixels: what they did (orange), and what to do (cyan, an arrow). */
  did: Point[];
  go: [Point, Point];
};

/** The picture is public/coach/example-swing.jpg, 1216 by 912, and this is the part of it that's shown. */
export const PICTURE = { w: 1216, h: 912, view: { x: 352, y: 404, w: 576, h: 480 } } as const;

export const PICKS: readonly Pick[] = [
  { id: "knees", title: "Bend the knees", cue: "Bend your knees. Get down to it.", did: [[592, 612], [604, 692], [573, 784]], go: [[452, 560], [452, 716]] },
  { id: "feet", title: "Get closer to the ball", cue: "One more step. Get close to it.", did: [[618, 722], [618, 754], [618, 738], [820, 738], [820, 722], [820, 754]], go: [[646, 776], [776, 776]] },
  { id: "chest", title: "Keep the chest up", cue: "Chest up, all the way through.", did: [[566, 590], [596, 500], [648, 462]], go: [[508, 570], [508, 440]] },
];

/** The box to land in, in metres from the forehand side wall and from the front wall. */
const f = floorFor({ shot: "straight-drive", size: "standard" });
export const BOX = { near: f.z_m - f.half_length_m, far: f.z_m + f.half_length_m, wide: f.x_m + f.half_width_m };

export type Ball = { x: number; z: number; /** Where it bounced, for someone who can't see the picture. */ words: string };
/** The balls to call: two in, one of them only just, and three out. */
export const BALLS: readonly Ball[] = [
  { x: 1.85, z: 7.9, words: "It bounced wide of the box." },
  { x: 0.46, z: 7.72, words: "It bounced in the box." },
  { x: 0.62, z: 6.46, words: "It bounced short of the box." },
  { x: 0.88, z: 8.45, words: "It bounced just inside a corner of the box." },
  { x: 1.32, z: 8.86, words: "It bounced wide of the box, and too deep." },
];
export const isIn = (b: Ball) => b.x <= BOX.wide && b.z >= BOX.near && b.z <= BOX.far;

/** The balls already counted, one letter each: "i" in, "o" out. */
export const SO_FAR = "ooiooiooiooooiooiooioiooiooiooioioi";
/** What the same player hits two weeks later. */
const LATER = 25;

export type End = { before: Count; after: Count; means: Verdict };
/** The two counts, once the last balls have been called. */
export function endOf(taps: string): End {
  const marks = SO_FAR + taps;
  const before: Count = { at: 0, kind: "first", hit: marks.split("i").length - 1, of: marks.length };
  const after: Count = { at: 1, kind: "retest", hit: LATER, of: marks.length };
  return { before, after, means: verdict(before, after) };
}
