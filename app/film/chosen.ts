// Which of the hits found in a video get used, and the words for it. Sound misses a soft shot and lets in somebody
// else's, so whoever opened the video leaves out the wrong ones and adds the missed ones before anything is measured.
//
// No React, so chosen.test.ts can run it.

export type FoundHit = { /** Milliseconds on the clip's own clock. */ ms: number; by: "heard" | "seen" | "by hand" };
/** A hit on the list. One left out stays on it, so it can be put back. */
export type Listed = FoundHit & { out: boolean };

/** Nobody hits twice this quickly, ms, so one added this close to another is the same hit in a better place. */
const SAME_MS = 150;

/** Adds one by hand, in order. */
export const addAt = (list: readonly Listed[], ms: number): Listed[] => [...list.filter((h) => Math.abs(h.ms - ms) > SAME_MS), { ms, by: "by hand" as const, out: false }].sort((a, b) => a.ms - b.ms);
export const flip = (list: readonly Listed[], ms: number): Listed[] => list.map((h) => (h.ms === ms ? { ...h, out: !h.out } : h));
/** The ones that will be measured: the first `most` that are left in. */
export const usedOf = (list: readonly Listed[], most: number): FoundHit[] => list.filter((h) => !h.out).slice(0, most).map(({ ms, by }) => ({ ms, by }));

export const clockOf = (ms: number) => `${Math.floor(ms / 60_000)}:${String(Math.floor(ms / 1000) % 60).padStart(2, "0")}`;

/** What the list is, and why it is worth a look. */
export function wordsFor(list: readonly Listed[]): { title: string; why: string } {
  const [heard, seen] = [list.some((h) => h.by === "heard"), list.some((h) => h.by === "seen")];
  if (!list.length) return { title: "No hits heard.", why: "That happens in a noisy hall, with soft shots, or when a video has no sound. You can pick the hits out yourself." };
  if (!heard && !seen) return { title: "The hits you picked.", why: "Add any others you can see." };
  const how = heard && seen ? "Some were heard and some were seen in the picture, so somebody else's shot can get in and a soft one can be missed." : heard ? "They were found by their sound, so a noisy hall, another court or somebody else's shot can get in, and a soft one can be missed." : "They were found in the picture, not by their sound, so somebody else's shot can get in and one can be missed.";
  return { title: "Are these their hits?", why: `${how} Leave out the wrong ones and add any that are missing.` };
}

/** Why the list can't be used yet, or which of it will be. */
export function noteFor(list: readonly Listed[], most: number, least: number): string | null {
  const kept = list.filter((h) => !h.out).length;
  if (kept < least) return `It takes at least ${least} hits to give a number. Add ${least - kept} more${kept < list.length ? ", or put one back" : ""}.`;
  return kept > most ? `The first ${most} you leave in are measured. Leave some out to use later ones.` : null;
}

export const measureWords = (n: number) => (n === 0 ? "Measure them" : n === 1 ? "Measure this one" : `Measure these ${n}`);
