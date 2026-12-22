// What a coach might see in a shot, and one thing to say about each: a list to pick from, so nobody has to type
// courtside. The words are only a start. The coach picks one and can change it before a player sees it, and nothing
// here says a player has the fault. The cards are in cues/, one file for each sport, loaded when a form opens. No
// React, so cues.test.ts can run it.

import { FIXES, type FixId } from "./fixes";
import type { Plan } from "./plan";
import { sportOf } from "./words";

/** One thing to see, and one thing to say. `when` = where it applies, or where other coaches would say something else. */
export type Card = { id: string; fault: string; cue: string; when: string; drill: string; /** One of the nine that links leave out. */ fix: FixId | null; /** Which shot it is for, where the list has more than one. */ shot?: string };
type Kept = { id: string; fault: string; cue: string; when: string; drill: string; shots: string[]; words: string[]; side: "forehand" | "backhand" | "either" };

const LIBRARY: Record<string, () => Promise<{ default: unknown }>> = {
  squash: () => import("./cues/squash.json"),
  tennis: () => import("./cues/tennis.json"),
};
/** The sports there are cards for, besides squash. */
const SPORTS = Object.keys(LIBRARY).filter((s) => s !== "squash");

/** The nine squash fixes as a coach would see them, rather than as what to do about them. */
const SEEN: Record<FixId, string> = {
  turn_shoulders_more: "Shoulders not turning enough",
  turn_shoulders_less: "Body opening up to the front wall",
  contact_forward: "Hitting it too late",
  contact_back: "Rushing, and hitting it too early",
  straighten_elbow: "Arm cramped at the hit",
  bend_elbow: "Arm stiff at the hit",
  close_stance: "Feet facing the front wall",
  firm_wrist: "Racket face wobbling",
  hold_wrist_cock: "Racket head dropping too early",
};
const NINE: readonly Card[] = FIXES.map((f) => ({ id: f.id, fault: SEEN[f.id], cue: f.cue, when: "", drill: f.drill, fix: f.id }));

const flat = (s: string) => ` ${s.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim()} `;
/** How well a card fits what the coach typed: the longest of its names found in it. Better at the end, since a "second
 *  serve return" is a return, and better still when it is the shot's own name and not another word for it. */
function fit(card: Kept, typed: string): number {
  const found = (names: readonly string[], own: number) =>
    names.map(flat).map((n) => (n.trim() && typed.includes(n) ? n.length + (typed.endsWith(n) ? 6 : 0) + own : 0));
  return Math.max(0, ...found(card.shots, 1), ...found(card.words, 0));
}

/** The cards for a shot, best first. Empty when there are none for it. */
export function pick(cards: readonly Kept[], aim: Plan["aim"]): Card[] {
  const card = (c: Kept): Card => ({ id: c.id, fault: c.fault, cue: c.cue, when: c.when, drill: c.drill, fix: null });
  if (aim.on === "court") {
    const own = cards.filter((c) => (c.shots.includes(aim.shot) || c.shots.includes("any")) && (c.side === "either" || c.side === aim.stroke)).map(card);
    // A drive's nine are about the drive. For any other shot the ones made for it come first.
    return aim.shot === "straight-drive" || aim.shot === "cross-court-drive" ? [...NINE, ...own] : [...own, ...NINE];
  }
  const typed = flat(aim.shot);
  const other = typed.includes(" backhand ") ? "forehand" : typed.includes(" forehand ") ? "backhand" : null;
  const able = cards.filter((c) => c.side !== other).map((c) => ({ c, fits: fit(c, typed) }));
  const best = Math.max(0, ...able.map((a) => a.fits));
  if (!best) return [];
  // The best fits say which shot was meant, and every card for that shot belongs in the list.
  const meant = new Set(able.filter((a) => a.fits >= best - 1).flatMap((a) => a.c.shots));
  const list = able.filter((a) => a.c.shots.some((s) => meant.has(s))).sort((a, b) => b.fits - a.fits).map((a) => a.c);
  const mixed = new Set(list.map((c) => c.shots[0])).size > 1;
  return list.map((c) => ({ ...card(c), ...(mixed ? { shot: c.shots[0] } : {}) }));
}

/** Which file has a shot's cards. */
export function libraryOf(aim: Plan["aim"]): string | null {
  const sport = sportOf({ aim });
  if (sport in LIBRARY) return sport;
  const typed = aim.on === "words" ? flat(aim.shot) : "";
  return SPORTS.find((s) => typed.includes(` ${s} `)) ?? null;
}

export async function cardsOf(library: string): Promise<readonly Kept[]> {
  const load = LIBRARY[library];
  return load ? ((await load()).default as Kept[]) : [];
}
