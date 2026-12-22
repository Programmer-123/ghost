// Which swings to leave out of a clip, whatever their numbers say. Mostly: was the player the only person in the picture?
// The tracker can follow somebody standing near them instead, and then
// the page reports a change that never happened: with a second player pasted into aryan's clip, a front knee went from
// 40 degrees to 10. It can't be told which of two people is the player, so this only decides what to leave out. A
// swing goes when the tracker saw two people in any of its pictures, or when the hips it followed moved further than a
// person can. When enough of a clip's swings go, the whole clip is held back.
//
// A swing also goes when the pictures round its hit are all one and the same: the browser didn't move the video on
// (video.ts waits for it to), so whatever was read there isn't the hit.
//
// No browser calls, so alone.test.ts can run it, and one place, so everything that asks gets the same answer.

import { LM, type Pose } from "./measure";

type Points = readonly { x: number; y: number }[];

/** Why a swing was left out: two people were seen in one of its pictures, the body jumped from one place to another, or
 *  its pictures were all the same one. */
export type LeftOut = { /** Its place in the clip's hits, 0 is the first. */ hit: number; why: "two" | "jump" | "same" };
/** What this needs from a clip that was read (tracker.ts). `played` holds the body found in each picture that had one, and
 *  pictures that looked exactly alike have the same `look`. */
export type SeenIn = { aspect: number; hits: readonly number[]; pictures: readonly { t: number; hit: number; people: number; look: number }[]; played: readonly Pose[] };

/** Pictures this near a hit, ms, are the ones its numbers come from (measure.ts). Three of them that are one is no accident. */
const ROUND_MS = 70, ALIKE = 3;

/**
 * The furthest a player's hips can go between two pictures, in torso lengths, so it doesn't matter how near the camera
 * is or how many pictures were skipped: a little for the tracker's own wobble, and 8 torsos a second. On every clean clip
 * here (three of aryan's from two sides, 200 tennis swings) the hips never moved more than half this far.
 */
const WOBBLE = 0.25, FASTEST = 8;
export const canMove = (ms: number) => WOBBLE + (FASTEST * ms) / 1000;

/** A clip is held back when this share of its swings go, once two people have been seen in at least one of them. */
const SHARE = 1 / 5;
/** Jumps alone need more: the tracker can jump to a reflection or a poster in a swing or two of a good clip. */
const JUMPS_ALONE = 1 / 3;

/** The swings to leave out, in the clip's order, each with its reason. "two" is the surer one, so it's given when both are true. */
export function leftOut({ aspect, hits: at0, pictures, played }: SeenIn): LeftOut[] {
  const bodies = new Map(played.map((p) => [p.t, p]));
  const hits = [...new Set(pictures.map((p) => p.hit))].sort((a, b) => a - b);
  return hits.flatMap((hit): LeftOut[] => {
    const mine = pictures.filter((p) => p.hit === hit).sort((a, b) => a.t - b.t);
    if (mine.some((p) => p.people > 1)) return [{ hit, why: "two" }];
    const round = mine.filter((p) => Math.abs(p.t - at0[hit]) <= ROUND_MS);
    if (round.length >= ALIKE && round.every((p) => p.look === round[0].look)) return [{ hit, why: "same" }];
    const at = mine.flatMap((p) => (bodies.has(p.t) ? [{ t: p.t, ...hipsOf(bodies.get(p.t)!, aspect) }] : []));
    if (at.length < 2) return [];
    const torso = [...at.map((a) => a.torso)].sort((a, b) => a - b)[at.length >> 1];
    const jumped = at.some((b, i) => i > 0 && Math.hypot(b.x - at[i - 1].x, b.y - at[i - 1].y) > canMove(b.t - at[i - 1].t) * torso);
    return jumped ? [{ hit, why: "jump" }] : [];
  });
}

/** Whether so many of a clip's swings were left out for somebody else that none of it should be used. `hits` is how many it
 *  has in all. */
export function heldBack(all: readonly LeftOut[], hits: number): boolean {
  const out = all.filter((o) => o.why !== "same");
  if (!out.length) return false;
  if (out.length >= hits) return true;
  return out.some((o) => o.why === "two") ? out.length >= hits * SHARE : out.length > 1 && out.length >= hits * JUMPS_ALONE;
}

/** Somebody else's body middle is this far from the player's, in torsos, and the two boxes share less than this of their area. */
const APART = 0.5, SHARED = 0.25; // from 520 hits on 200 public clips: 23 were flagged without it, at least 15 plainly one player twice
const BOX = [LM.nose, LM.lShoulder, LM.rShoulder, LM.lHip, LM.rHip, LM.lKnee, LM.rKnee, LM.lAnkle, LM.rAnkle];
/**
 * Whether two bodies found in one picture are two people. The tracker often gives the same player twice, a little moved,
 * so it takes both. Somebody close behind the player, or crossing them, counts as the player here. Then only the hips
 * jumping from one to the other gives them away, and nothing does when those are under half a torso apart.
 */
export function twoPeople(a: Points, b: Points, aspect: number): boolean {
  const [one, two] = [a, b].map((p) => {
    const { x, y, sh, torso } = hipsOf({ p }, aspect), xs = BOX.map((i) => p[i].x * aspect), ys = BOX.map((i) => p[i].y);
    return { x: (x + sh.x) / 2, y: (y + sh.y) / 2, torso, x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys) };
  });
  const area = (q: typeof one) => (q.x1 - q.x0) * (q.y1 - q.y0);
  const both = Math.max(0, Math.min(one.x1, two.x1) - Math.max(one.x0, two.x0)) * Math.max(0, Math.min(one.y1, two.y1) - Math.max(one.y0, two.y0));
  return Math.hypot(one.x - two.x, one.y - two.y) >= APART * Math.max(one.torso, two.torso) && both < SHARED * (area(one) + area(two) - both);
}

function hipsOf({ p }: { p: Points }, aspect: number) {
  const mid = (a: number, b: number) => ({ x: ((p[a].x + p[b].x) / 2) * aspect, y: (p[a].y + p[b].y) / 2 });
  const hip = mid(LM.lHip, LM.rHip), sh = mid(LM.lShoulder, LM.rShoulder);
  return { ...hip, sh, torso: Math.hypot(sh.x - hip.x, sh.y - hip.y) };
}
