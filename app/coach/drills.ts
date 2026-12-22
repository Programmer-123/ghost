// Other ways to practise the fix a coach has already set, for when the drill isn't moving the count. They are in
// drills/, one file for each sport, read only when a coach looks. They are only ever suggestions: a player sees one
// after their own coach has picked it. No React, so drills.test.ts can run it.

import type { Card } from "./cues";
import type { Hand, Plan } from "./plan";

/** `goes` = the cards it trains. `easier` and `harder` are for this drill only, and mostly empty. */
export type Drill = { drill: string; stroke: string; easier: string; harder: string; goes: string[] };

const LIBRARY: Record<string, () => Promise<{ default: unknown }>> = {
  squash: () => import("./drills/squash.json"),
  tennis: () => import("./drills/tennis.json"),
};
/** Every one is written for a right-hander, so a left-hander gets it the other way round. */
export async function drillsIn(library: string, hand: Hand): Promise<readonly Drill[]> {
  const load = LIBRARY[library];
  const all = load ? ((await load()).default as Drill[]) : [];
  return hand === "right" ? all : all.map((d) => ({ ...d, drill: otherWay(d.drill), easier: otherWay(d.easier), harder: otherWay(d.harder) }));
}

/** "Right" is a side before a part of the body, or on its own after "to the", "with your", "points" and the like. The
 *  rest of the time it means correct, or exactly: "the right spot", "right behind you". "Left" is always a side. */
const PART = /^[- ](hand|foot|leg|arm|elbow|hip|wrist|shoulder|cheek|heel)/i;
const ALONE = [/\b(?:(?:to|with|helping) (?:the|your)|move|points) $/i, /^(?:$|[.,;:]| (?:\(|(?:of|and|while)\b))/i] as const;
/** A right-hander's drill for a left-hander. */
export const otherWay = (words: string) =>
  words.replace(/\b(?:left|right)\b/gi, (side, at: number) => {
    const after = words.slice(at + side.length);
    if (/right/i.test(side) && !PART.test(after) && !(ALONE[0].test(words.slice(0, at)) && ALONE[1].test(after))) return side;
    const other = /right/i.test(side) ? "left" : "right";
    return /^[A-Z]/.test(side) ? other[0].toUpperCase() + other.slice(1) : other;
  });

/** Offered at once. More than this is a list to read, not a choice. */
export const FEW_DRILLS = 4;
/** Words in a drill's stroke that have to be in the shot too: a serve drill is no use to a forehand. */
const KINDS = ["serve", "return", "volley", "slice", "overhead", "lob", "approach", "drop", "boast", "counter", "kill", "swinging", "half"];
/** Of each pair, a shot is one or the other. */
const SIDES = [["forehand", "backhand"], ["one-handed", "two-handed"]] as const;

/** Whether a drill for this stroke suits the shot being practised. */
export function suits(stroke: string, aim: Plan["aim"]): boolean {
  const shot = (aim.on === "court" ? `${aim.stroke} ${aim.shot}` : aim.shot).toLowerCase().replace(/one[- ]hand\w*/, "one-handed").replace(/two[- ]hand\w*/, "two-handed");
  const for_ = stroke.toLowerCase();
  if (SIDES.some(([a, b]) => (for_.includes(a) && shot.includes(b) && !shot.includes(a)) || (for_.includes(b) && shot.includes(a) && !shot.includes(b)))) return false;
  if (for_ === "general") return true;
  if (KINDS.some((k) => for_.includes(k) && !shot.includes(k))) return false;
  // A volley, a drop or a serve is its own thing too: a drive's drill says nothing about it.
  return !KINDS.some((k) => shot.includes(k) && !for_.includes(k));
}

/** The one the player has now, when it is from the list. */
export const drillNow = (all: readonly Drill[], plan: Pick<Plan, "drill">) => (plan.drill ? all.find((d) => d.drill === plan.drill) : undefined);

/** Others for the same fix, the closest first, without the one they have. Empty when the coach's words aren't on a card. */
export function others(all: readonly Drill[], plan: Pick<Plan, "aim" | "cue" | "drill" | "fix">, cards: readonly Card[]): Drill[] {
  const card = cards.find((c) => c.cue === plan.cue);
  const ids = new Set([...(plan.fix ? [plan.fix] : []), ...(card ? [card.id] : [])]);
  // The cue is in their own words, but the drill came with a card.
  if (!ids.size) for (const c of cards) if (plan.drill && c.drill === plan.drill) ids.add(c.id);
  const general = (d: Drill) => Number(d.stroke === "general");
  return all
    .filter((d) => d.drill !== plan.drill && d.goes.some((id) => ids.has(id)) && suits(d.stroke, plan.aim))
    .sort((a, b) => general(a) - general(b) || a.goes.length - b.goes.length)
    .slice(0, FEW_DRILLS);
}
