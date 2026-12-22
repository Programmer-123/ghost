// What the page heard, in words. A sound isn't a ball until the player says so, so the page only ever says it heard
// hits, or that a watch felt them.
//
// No React, so missed.test.ts can run it.

import type { Shot } from "./session";

export const hits = (n: number) => (n === 1 ? "1 hit" : `${n} hits`);

/** What was found in one take, and how: by sound, or by the wrist when a watch was on. The player's own are told apart. */
export function foundWords(shots: readonly Shot[], byWatch: boolean): string {
  const added = shots.filter((s) => s.byHand).length;
  const found = shots.length - added;
  return `${found ? hits(found) : "No hits"} ${byWatch ? "felt" : "heard"}${added ? `, ${added} added` : ""}`;
}
