// What the page heard, and what it may have missed. A sound isn't a ball until the player says so, so the page only
// ever says it heard hits, or that a watch felt them. A mishit is often a quiet one, so a count made from sound alone
// can leave it out and look better than it was: the result asks whether there were more until the player says no or
// there is nothing more to hear, and this says when that question applies, what listening harder would find, and what
// to remember so it isn't asked again.
//
// No React, so missed.test.ts can run it.

import type { Sport } from "../coach/words";
import { REACH } from "./hits";
import type { Take } from "./line-up";
import { findingFor, isOwn, shotsOf, type Clip, type Shot } from "./session";

export const hits = (n: number) => (n === 1 ? "1 hit" : `${n} hits`);

/** What was found in one take, and how: by sound, or by the wrist when a watch was on. The player's own are told apart. */
export function foundWords(shots: readonly Shot[], byWatch: boolean, own = false): string {
  if (own) return `${shots.length} marked by you`;
  const added = shots.filter((s) => s.byHand).length;
  const found = shots.length - added;
  return `${found ? hits(found) : "No hits"} ${byWatch ? "felt" : "heard"}${added ? `, ${added} added` : ""}`;
}

type Film = { takes: readonly Take[]; clips: readonly Clip[]; shots: readonly Shot[]; /** The takes a watch was on for. */ felt: ReadonlySet<number>; /** Clips the player marked while they played. */ own: readonly number[] };
/** Whether to ask if there were more, and what to say was heard. Only a take found by its sound can be missing a quiet
 *  one, and only until the player has said that was all of them. One more found or added says there were quiet ones, so
 *  it's asked again. */
export function maybeMissed({ takes, clips, shots, felt, own }: Film, answered: (clip: number) => boolean): { heard: number; not: number } | null {
  const open = takes.some((t, i) => !felt.has(i) && !isOwn(t, own) && t.clips.some((p) => clips[p.clip].heard) && !t.clips.some((p) => answered(p.clip)) && shots.some((s) => s.take === i));
  const heard = shots.filter((s) => !s.byHand);
  return open ? { heard: heard.length, not: heard.filter((s) => s.mark === "not").length } : null;
}
export function heardWords({ heard, not }: { heard: number; not: number }): string {
  const but = not === 0 ? "" : not < heard ? `, and ${not} ${not === 1 ? "wasn't" : "weren't"} yours` : heard === 1 ? ", and it wasn't yours" : ", and none were yours";
  return `heard ${hits(heard)}${but}.`;
}

type Look = Omit<Parameters<typeof shotsOf>[0], "finding">;
export type More = { reach: number; more: number; first: Pick<Shot, "take" | "t"> };
/** The least extra listening that hears something new, and where the first new hit is. Null when there is nothing more. */
export function harder(look: Look, sport: Sport, reach: number): More | null {
  const at = (r: number) => shotsOf({ ...look, finding: findingFor(sport, r) });
  const now = at(reach);
  for (let r = reach + REACH.step; r <= REACH.most; r += REACH.step) {
    const fresh = at(r).filter((s) => !now.some((x) => x.take === s.take && Math.abs(x.t - s.t) < 0.01));
    const first = fresh.find((s) => !s.mark) ?? fresh[0];
    if (first) return { reach: r, more: fresh.length, first: { take: first.take, t: first.t } };
  }
  return null;
}

/** Kept in this browser by a clip's size in bytes, beside its answers: how hard it was listened to, so hits marked
 *  after listening harder are still there next time, and whether the player has said there were no more. */
export type Ears = { size: number; reach: number; asked: boolean }[];
const KEPT_CLIPS = 24;
export function parseEars(raw: string | null): Ears {
  try {
    const v: unknown = JSON.parse(raw ?? "[]");
    return (Array.isArray(v) ? v : []).flatMap((e) =>
      Number.isFinite(e?.size) && Number.isFinite(e.reach) ? [{ size: e.size, reach: Math.min(REACH.most, Math.max(REACH.least, e.reach)), asked: e.asked === true }] : [],
    );
  } catch {
    return [];
  }
}
/** Once asked, a clip stays asked. */
export const remember = (ears: Ears, sizes: readonly number[], { reach, asked }: { reach: number; asked: boolean }): Ears =>
  [...ears.filter((e) => !sizes.includes(e.size)), ...sizes.map((size) => ({ size, reach, asked: asked || wasAsked(ears, size) }))].slice(-KEPT_CLIPS);
export const wasAsked = (ears: Ears, size: number) => ears.some((e) => e.size === size && e.asked);
/** How hard to listen once these clips are chosen. Listening harder never hides a hit that was already there, so the
 *  hardest any of them needs is right for all. `now` is null when there are no clips yet. */
export function reachFor(ears: Ears, sizes: readonly number[], now: number | null): number {
  const were = sizes.map((size) => ears.find((e) => e.size === size)?.reach ?? now ?? REACH.usual);
  return Math.max(now ?? REACH.least, ...were);
}
