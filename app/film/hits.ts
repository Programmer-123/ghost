// From sharp sounds to shots. A ball makes several: strings, wall, floor. The player wants one stop per shot, at the
// moment of the hit, so the loudest sound of each stretch is found first and then the hit just before it, because from
// behind the court the front wall can be louder than the racket. This finds where to look. It never decides In or Out,
// and it can't tell whose shot it was.
//
// Plain sums, so film.test.ts can run it.

import { type Heard } from "./impacts";
import { onTake, type Take } from "./line-up";

/** One sharp sound on the take's clock, heard by one phone or several. */
export type Moment = { t: number; loud: number; sharp: number; clips: number; /** The most any phone heard. */ jump: number; fall: number };

const SAME_S = 0.04;
/** The hit is looked for this long before the loudest sound, s: a ball reaches a wall 4 to 6 m away in 0.07 to 0.35 s. */
const LEAD_S = 0.4;
/** ...and may be this much quieter than it, dB. */
const LEAD_DB = 14;
/** A sound this soon before the loudest one is nearly always its own hit, so it may be quieter still. Filmed from behind,
 *  21 drives on 11 December had the wall 0.08 to 0.11 s after the strings and 7 to 17 dB louder. */
const SOON_S = 0.14;
const SOON_DB = 20;

/** Every sharp sound in a take, once each, however many phones heard it. */
export function momentsOf(take: Take, heard: readonly Heard[]): Moment[] {
  const all = take.clips.flatMap((p) => heard[p.clip].impacts.map((x) => ({ ...x, jump: x.jump ?? 0, fall: x.fall ?? 0, t: onTake(p, x.t), clip: p.clip }))).sort((a, b) => a.t - b.t);
  const out: (Moment & { of: Set<number>; sum: number })[] = [];
  for (const x of all) {
    const last = out[out.length - 1];
    if (last && x.t - last.t < SAME_S && !last.of.has(x.clip)) {
      last.of.add(x.clip);
      last.sum += x.loud;
      last.loud = last.sum / last.of.size;
      last.sharp = Math.max(last.sharp, x.sharp);
      last.jump = Math.max(last.jump, x.jump);
      last.fall = Math.max(last.fall, x.fall);
      last.clips = last.of.size;
    } else out.push({ t: x.t, loud: x.loud, sharp: x.sharp, clips: 1, jump: x.jump, fall: x.fall, of: new Set([x.clip]), sum: x.loud });
  }
  return out.map(({ t, loud, sharp, clips, jump, fall }) => ({ t, loud, sharp, clips, jump, fall }));
}

export type Finding = {
  /** The least time between two shots, s. */
  apart: number;
  /** dB below a typical loud shot that still counts. More finds more, and more that aren't shots. */
  reach: number;
  /** Only sounds that start and stop like a struck ball are looked at. */
  struck?: boolean;
};
/**
 * The usual reach found all 47 drives in a 9 minute clip whose drives were marked by eye, with 12 stops that weren't
 * drives (scripts/film-check.mts). 14 found the same 47 with 50. Rallies and soft shots need more, so it can be turned up.
 */
export const REACH = { least: 6, usual: 10, most: 34, step: 4 } as const;

/** The hit behind a loud sound: the loudest of the sounds that lead up to it and aren't too quiet to have caused it. */
function hitBefore(moments: readonly Moment[], m: Moment): Moment | undefined {
  let best: Moment | undefined;
  for (const x of moments) {
    const lead = m.t - x.t;
    if (lead > 0.05 && lead <= LEAD_S && x.loud >= m.loud - (lead <= SOON_S ? SOON_DB : LEAD_DB) && !(best && best.loud >= x.loud)) best = x;
  }
  return best;
}

/** A struck ball jumps this far above the 0.15 s before it, and its low part has dropped this far 0.03 to 0.08 s later, dB. */
const JUMP_DB = 12;
const FALL_DB = 4;
/** Loudness matters less for a sound that passes both, so it may be this much quieter still than a typical loud one, dB. */
const ROOM_DB = 10;
/** Asking for more, or for fewer, eases or tightens both by the same dB as the reach. */
const likeStruck = (m: Moment, reach: number, rings: boolean) => m.jump >= JUMP_DB + REACH.usual - reach && (rings || m.fall >= FALL_DB + REACH.usual - reach);
/** In a hard room everything rings on, hits too, so the second check says nothing there. This many sudden sounds, with
 *  under a quarter of them passing it, is such a room: a squash court is one, and an indoor range or tennis hall may be. */
const RINGS_LEAST = 10;
function ringing(moments: readonly Moment[]): boolean {
  const sudden = moments.filter((m) => m.jump >= JUMP_DB);
  return sudden.length >= RINGS_LEAST && 4 * sudden.filter((m) => m.fall >= FALL_DB).length < sudden.length;
}
const stepsTo = (reach: number) => Array.from({ length: Math.max(0, Math.ceil((reach - REACH.usual) / REACH.step)) + 1 }, (_, i) => Math.min(reach, REACH.usual + i * REACH.step));

/** The moment of each shot, in order. */
export function shotsIn(moments: readonly Moment[], { apart, reach, struck }: Finding): Moment[] {
  // With `struck`, the sounds most like a hit take their places first, then the next most, a step of the reach at a time,
  // so asking for more only ever adds. When not one sound in the take is like a hit, the loudest are offered, as they
  // are for squash: a stop too many is one tap.
  const rings = !!struck && ringing(moments);
  const rounds = struck && moments.some((m) => likeStruck(m, REACH.usual, rings)) ? stepsTo(reach).map((r) => moments.filter((m) => likeStruck(m, r, rings))) : [moments];
  const room = rounds[0] === moments ? 0 : ROOM_DB;
  const taken: { m: Moment; from: readonly Moment[] }[] = [];
  let level = -Infinity;
  for (const from of rounds) {
    for (const m of [...from].sort((a, b) => b.loud - a.loud)) if (taken.every((x) => Math.abs(x.m.t - m.t) >= apart)) taken.push({ m, from });
    // A typical loud shot: a quarter of the way down the list, so one slammed door doesn't set the level.
    if (taken.length && level === -Infinity) level = taken[Math.floor(taken.length / 4)].m.loud;
  }
  const out: Moment[] = [];
  for (const { m, from } of taken.filter((x) => x.m.loud >= level - reach - room).sort((a, b) => a.m.t - b.m.t)) {
    const hit = hitBefore(from, m) ?? m;
    if (!out.length || hit.t - out[out.length - 1].t >= apart / 2) out.push(hit);
  }
  return out;
}
