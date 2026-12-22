// Was the player the only person in the picture? The tracker can follow somebody standing near them instead, and then
// the page reports a change that never happened: with a second player pasted into aryan's clip, a front knee went from
// 40 degrees to 10. It can't be told which of two people is the player, so this only decides what to leave out. A
// swing goes when the tracker saw two people in any of its pictures, or when the hips it followed moved further than a
// person can. When enough of a clip's swings go, the whole clip is held back.
//
// No browser calls, so alone.test.ts can run it, and one place, so everything that asks gets the same answer.

import { LM, type Pose } from "./measure";

/** Why a swing was left out: two people were seen in one of its pictures, or the body jumped from one place to another. */
export type LeftOut = { /** Its place in the clip's hits, 0 is the first. */ hit: number; why: "two" | "jump" };
/** What this needs from a clip that was read (tracker.ts). `played` holds the body found in each picture that had one. */
export type SeenIn = { aspect: number; pictures: readonly { t: number; hit: number; people: number }[]; played: readonly Pose[] };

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
export function leftOut({ aspect, pictures, played }: SeenIn): LeftOut[] {
  const bodies = new Map(played.map((p) => [p.t, p]));
  const hits = [...new Set(pictures.map((p) => p.hit))].sort((a, b) => a - b);
  return hits.flatMap((hit): LeftOut[] => {
    const mine = pictures.filter((p) => p.hit === hit).sort((a, b) => a.t - b.t);
    if (mine.some((p) => p.people > 1)) return [{ hit, why: "two" }];
    const at = mine.flatMap((p) => (bodies.has(p.t) ? [{ t: p.t, ...hipsOf(bodies.get(p.t)!, aspect) }] : []));
    if (at.length < 2) return [];
    const torso = [...at.map((a) => a.torso)].sort((a, b) => a - b)[at.length >> 1];
    const jumped = at.some((b, i) => i > 0 && Math.hypot(b.x - at[i - 1].x, b.y - at[i - 1].y) > canMove(b.t - at[i - 1].t) * torso);
    return jumped ? [{ hit, why: "jump" }] : [];
  });
}

/** Whether so many of a clip's swings were left out that none of it should be used. `hits` is how many it has in all. */
export function heldBack(out: readonly LeftOut[], hits: number): boolean {
  if (!out.length) return false;
  if (out.length >= hits) return true;
  return out.some((o) => o.why === "two") ? out.length >= hits * SHARE : out.length > 1 && out.length >= hits * JUMPS_ALONE;
}

function hipsOf({ p }: Pose, aspect: number) {
  const mid = (a: number, b: number) => ({ x: ((p[a].x + p[b].x) / 2) * aspect, y: (p[a].y + p[b].y) / 2 });
  const hip = mid(LM.lHip, LM.rHip), sh = mid(LM.lShoulder, LM.rShoulder);
  return { ...hip, torso: Math.hypot(sh.x - hip.x, sh.y - hip.y) };
}
