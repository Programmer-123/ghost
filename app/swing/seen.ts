// The moment of a hit from the player's hand alone, for when the sound can't say: a loud hall, a soft shot, a video
// with no sound. Something else says roughly where the hit is; this takes the tracked points round that moment and
// settles it, or refuses.
//
// Two things in the hand's own movement give the time. Its burst of speed ends at the hit (contact.ts, whose code finds
// the burst here too), which says that there was a swing and roughly when. But where that end falls depends on where
// the phone stands: about 25 ms early from behind, 10 late from the side. In a drive the hand also comes down to the
// ball and goes up after it, and up and down look the same from behind as from the side. So where the hand clearly
// turns from down to up beside the end of the burst, that turn is the moment. Where it doesn't, only the end of the
// burst is known, and that isn't good enough to measure a body at.
//
// It can't see the ball, so a practice swing is settled like any other (README, "The hit from the hand alone").
//
// No browser calls, so seen.test.ts can run it.

import { LOOK, SWINGING, dropsOf, travelOf } from "./contact";
import { LM, median, torsoOf, type Hand, type Pose } from "./measure";

/** How far either side of the rough moment the hit is looked for, ms. */
export const OFF_MS = 150;
/** Pictures needed before the earliest moment it could be and after the latest, ms: the hand's burst, and it slowing down. */
const LEAD_MS = 200, TAIL_MS = 170;
/** A burst that ends by at least this share of the clearest end counts, and the first one is the hit: the hand has a second one in the follow-through. */
const FIRST_SHARE = 0.6;
/** How long before and after the end of the burst the hand's turn may come and still belong to it, ms. */
const TURN_MS = { before: 100, after: 170 } as const;
/** Torso lengths the hand must come down before its turn, and go up after it, within that time, for it to be a turn at all. */
const TURN_DEEP = { down: 0.25, up: 0.1 } as const;
/** How much further off than asked for a hit may still come out, ms: the most a settled moment is itself out by. */
const SLACK_MS = 45;
/** The longest gap between two bodies beside the hit, ms. */
const GAP_MS = 100;

/**
 * The times to track the body at, ms, for a hit somewhere near `rough`: 21 pictures at the usual 30 a second. When the
 * answer is `unclear`, asking again with `every` at 1000 / 60 settles most of them, if the video has the pictures.
 */
export const seenLook = (rough: number, off: number = OFF_MS, every: number = LOOK.every): number[] =>
  Array.from({ length: Math.floor((2 * off + LEAD_MS + TAIL_MS) / every) + 1 }, (_, i) => rough - off - LEAD_MS + i * every);

/**
 * Why no moment was settled. `still`: no swing near here. `edge`: a swing, but further off than was looked. `unclear`:
 * a swing, but its hand doesn't clearly turn, so when it met the ball isn't known. `unseen`: too few pictures with a
 * body in them.
 */
export type NotSeen = "still" | "edge" | "unclear" | "unseen";
export const NOT_SEEN: Record<NotSeen, string> = {
  still: "the hand wasn't swinging here",
  edge: "there's a swing near here, but not at this moment",
  unclear: "there's a swing here, but the moment of the hit isn't clear enough to measure",
  unseen: "the player couldn't be seen clearly enough here",
};
/**
 * `t` is the moment to measure the body at, on the same clock as the poses: contact.ts's `seenAt` isn't needed. With
 * `unclear`, `about` is where the hand's burst ended. It can be 150 ms out: enough to list a swing by, not to measure one.
 */
export type SeenHit = { t: number } | { why: NotSeen; about?: number };

/** Where the hand turns from down to up nearest the end of its burst, ms, or null when it doesn't clearly. */
function turnNear(poses: readonly Pose[], end: number, wrist: number, torso: number): number | null {
  const near = poses.filter((p) => p.t >= end - TURN_MS.before && p.t <= end + TURN_MS.after), up = near.map((p) => -p.p[wrist].y / torso);
  let low = 0;
  up.forEach((y, i) => { if (y < up[low]) low = i; });
  if (low === 0 || low === near.length - 1) return null;
  if (Math.max(...up.slice(0, low)) - up[low] < TURN_DEEP.down || Math.max(...up.slice(low + 1)) - up[low] < TURN_DEEP.up) return null;
  // Between pictures: the bottom of the curve through the lowest one and its two neighbours.
  const [a, b, c] = [low - 1, low, low + 1].map((i) => ({ t: near[i].t - near[low].t, y: up[i] - up[low] }));
  const s = (c.y / c.t - a.y / a.t) / (c.t - a.t), slope = c.y / c.t - s * c.t;
  return b.t + near[low].t + (s > 0 ? Math.max(a.t / 2, Math.min(c.t / 2, -slope / (2 * s))) : 0);
}

/** The hit nearest `rough` ms, from the hand alone. `poses` are the bodies found at `seenLook(rough, off)`, in time order. */
export function seenHit(poses: readonly Pose[], rough: number, hand: Hand, aspect: number, off: number = OFF_MS): SeenHit {
  const from = rough - off, to = rough + off;
  const round = poses.filter((p) => p.t >= from - LEAD_MS - LOOK.every && p.t <= to + TAIL_MS + LOOK.every), way = travelOf(round, hand, aspect);
  if (!way) return { why: "unseen" };
  const drops = dropsOf(way), ends = drops.filter((d, i) => d.drop > 0 && d.speed >= SWINGING && !(drops[i - 1]?.drop > d.drop) && !(drops[i + 1]?.drop >= d.drop));
  const clearest = Math.max(...ends.map((d) => d.drop)), end = ends.find((d) => d.drop >= clearest * FIRST_SHARE);
  if (!end) return { why: "still" };
  const turn = turnNear(round, end.t, hand === "right" ? LM.rWrist : LM.lWrist, median(round.map((p) => torsoOf(p.p.map((s) => ({ x: s.x * aspect, y: s.y }))))));
  const t = turn ?? end.t;
  if (t < from - SLACK_MS || t > to + SLACK_MS) return { why: "edge" };
  const before = round.filter((p) => p.t <= t).pop(), after = round.find((p) => p.t > t);
  if (!before || !after || after.t - before.t > GAP_MS) return { why: "unseen" };
  return turn === null ? { why: "unclear", about: end.t } : { t };
}
