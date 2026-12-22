// The shots of one practice as a list a coach picks from: the names, how many of each, and the coach's own word over
// the page's. No React and no browser calls.

import type { Hand } from "../swing/measure";
import { nameShot, type Kind } from "./name";
import type { Shot } from "./read";

export const KINDS: readonly { id: Kind; one: string; many: string }[] = [
  { id: "forehand", one: "Forehand", many: "Forehands" },
  { id: "backhand", one: "Backhand", many: "Backhands" },
  { id: "overhead", one: "Overhead", many: "Overheads" },
];
/** What a coach may call a shot: a kind, or "none" for a sound that wasn't their player hitting the ball. */
export type Said = Kind | "none";
export type Pick = "all" | Kind | "unsure";
export type Row = { t: number; kind: Kind | null; /** The coach named it. */ said: boolean };

/** Every shot, named: the coach's own word where there is one, the rule's otherwise. The ones called "none" are gone. */
export function rowsOf(shots: readonly Shot[], hand: Hand, said: ReadonlyMap<number, Said>): Row[] {
  return shots.flatMap(({ t, poses }): Row[] => {
    const word = said.get(t);
    if (word === "none") return [];
    return [word ? { t, kind: word, said: true } : { t, kind: nameShot(poses, t, hand)?.kind ?? null, said: false }];
  });
}
export const picked = (rows: readonly Row[], pick: Pick) => (pick === "all" ? [...rows] : rows.filter((r) => (pick === "unsure" ? r.kind === null : r.kind === pick)));
/** 83400 is "1:23". */
export const clock = (ms: number) => `${Math.floor(ms / 60_000)}:${String(Math.floor(ms / 1000) % 60).padStart(2, "0")}`;
export const nameOf = (kind: Kind | null) => KINDS.find((k) => k.id === kind)?.one ?? "Not sure";
