// Learning from the player's taps. Once they have said In or Out to a few stops and "Not my shot" to a few others, the
// stops still to come can be held against both: how loud, how sharp, how sudden, how soon it was over. The ones that
// sound like the "Not my shot" ones are offered, all together. Nothing here skips anything: the page asks, the player
// says yes, and it can be undone.
//
// It compares sounds. It can't tell two players apart, and nothing on screen should say it can.
//
// Squash only. In three real squash recordings, played back with every offer accepted, no real shot was skipped. Golf and
// tennis were tried on clips from many phones joined together, and there too many real shots were offered.
//
// Plain sums, so alike.test.ts can run it.

import type { Sport } from "../coach/words";
import { momentsOf, type Moment } from "./hits";
import { middle } from "./impacts";
import type { Take } from "./line-up";
import { answer, type Clip, type Marked, type Shot } from "./session";

export const LEARNS: readonly Sport[] = ["squash"];
/** This many of each before anything is offered. */
const LEAST = 3;
/** A stop has to be this much nearer to the "Not my shot" ones than to the player's own, dB, all four sums together. */
const NEARER_DB = 10;
/** ...and the player's own taps have to be told apart by sound: at most this share of them on the wrong side. */
const SLIPS = 0.1;
const SAME_S = 0.05;

const SUMS = ["loud", "sharp", "jump", "fall"] as const;
export type Sound = Pick<Moment, (typeof SUMS)[number]>;
const middles = (group: readonly Sound[]) => SUMS.map((k) => middle(group.map((m) => m[k])));
/** How far a sound is from the middle of a group, dB. */
const away = (m: Sound, from: readonly number[]) => SUMS.reduce((sum, k, i) => sum + Math.abs(m[k] - from[i]), 0);

/** Which of `rest` sound like the ones that weren't shots. None, until the player's own taps can be told apart. */
export function alikeTo(mine: readonly Sound[], not: readonly Sound[], rest: readonly Sound[]): boolean[] {
  const [toMine, toNot] = [middles(mine), middles(not)];
  // Each tap against its own group without it, and against the other group.
  const slips = (group: readonly Sound[], other: readonly number[]) => group.filter((m) => away(m, middles(group.filter((x) => x !== m))) >= away(m, other)).length;
  const clear = mine.length >= LEAST && not.length >= LEAST && slips(mine, toNot) + slips(not, toMine) <= SLIPS * (mine.length + not.length);
  return rest.map((m) => clear && away(m, toNot) + NEARER_DB < away(m, toMine));
}

/** The stops with no answer yet that sound like the ones answered "Not my shot". A take at a time: that is one place, and
 *  one set of phones. */
export function offer(sport: Sport, shots: readonly Shot[], takes: readonly Take[], clips: readonly Clip[]): Shot[] {
  if (!LEARNS.includes(sport)) return [];
  const heard = clips.map((c) => c.heard ?? { impacts: [], rise: new Float32Array(0), start: 0, seconds: c.seconds });
  return takes.flatMap((take, i) => {
    const all = shots.filter((s) => s.take === i);
    if (all.filter((s) => s.mark === "not").length < LEAST) return [];
    const moments = momentsOf(take, heard);
    const known = all.flatMap((shot) => {
      const near = moments.filter((m) => Math.abs(m.t - shot.t) <= SAME_S).sort((a, b) => Math.abs(a.t - shot.t) - Math.abs(b.t - shot.t))[0];
      return near ? [{ shot, sound: near }] : [];
    });
    const sounds = (which: (s: Shot) => boolean) => known.filter((k) => which(k.shot)).map((k) => k.sound);
    const rest = known.filter((k) => !k.shot.mark);
    const alike = alikeTo(sounds((s) => s.mark === "in" || s.mark === "out"), sounds((s) => s.mark === "not"), rest.map((k) => k.sound));
    return rest.flatMap((k, n) => (alike[n] ? [k.shot] : []));
  });
}

/** The answers once the player has said yes. To undo it, the page puts back the answers it had before. */
export const skipped = (marks: readonly Marked[], takes: readonly Take[], offered: readonly Shot[]): Marked[] => offered.reduce<Marked[]>((all, shot) => answer(all, takes, shot, "not"), [...marks]);
