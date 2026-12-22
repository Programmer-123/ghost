// What the sums in costs.ts say, in a tennis coach's words. A match is what somebody tapped in, so the words say what
// happened and never why, and where luck could have done it they say that. No React, so cost-words.test.ts can run it.

import { capital } from "../coach/words";
import { mostly, type Cost, type Lead, type Part, type Since, type Spend, type Split, type Tally } from "./costs";
import type { Where } from "./match";

/** A part as a heading. */
export const PART_WORDS: Record<Part, string> = {
  serve: "Double faults", return: "Return", forehand: "Forehand", backhand: "Backhand", net: "At the net", movement: "Out of position", depth: "Balls left short",
};
/** What a point lost there was, one and many. */
const LOST: Record<Part, [string, string]> = {
  serve: ["was a double fault", "were double faults"],
  return: ["was a return that didn't come back in", "were returns that didn't come back in"],
  forehand: ["was a missed forehand", "were missed forehands"],
  backhand: ["was a missed backhand", "were missed backhands"],
  net: ["was a missed volley or smash", "were missed volleys and smashes"],
  movement: ["was a winner past them, out of position", "were winners past them, out of position"],
  depth: ["was a winner off a ball left short", "were winners off a ball left short"],
};
/** The same as a thing a coach counts: "missed backhands in every 100 points". */
export const EACH: Record<Part, string> = {
  serve: "double faults", return: "returns missed", forehand: "missed forehands", backhand: "missed backhands", net: "volleys and smashes missed", movement: "points lost out of position", depth: "points lost off a short ball",
};
/** The part inside a sentence: "ahead of the return". */
export const THE: Record<Part, string> = {
  serve: "double faults", return: "the return", forehand: "the forehand", backhand: "the backhand", net: "the net", movement: "being out of position", depth: "balls left short",
};
export const WENT: Record<Where, string> = { net: "in the net", long: "long", wide: "wide" };
/** The same of one ball: "for a ball that goes long". */
export const DOES: Record<Where, string> = { net: "goes in the net", long: "goes long", wide: "goes wide" };

export const points = (n: number) => (n === 1 ? "1 point" : `${n} points`);
export const matchesWords = (n: number) => (n === 1 ? "1 match" : `${n} matches`);
export const whose = (name: string) => (/s$/i.test(name) ? `${name}'` : `${name}'s`);
export const percent = (t: Tally) => (t.of ? Math.round((100 * t.won) / t.of) : 0);

/** "14 of the 42 points Alex lost were missed backhands." */
export function lostWords(c: Cost, s: Spend, name: string): string {
  if (s.lost === 1) return `The one point ${name} lost ${LOST[c.part][0]}.`;
  return `${c.lost} of the ${s.lost} points ${name} lost ${LOST[c.part][c.lost === 1 ? 0 : 1]}.`;
}
/** Where they went, or which side, when most of them did the same thing. */
export function mostWords(c: Cost): string | null {
  const m = mostly(c);
  if (m) return `${m.n === m.of ? `All ${m.n}` : `${m.n} of ${m.of}`} went ${WENT[m.where]}.`;
  const { forehand, backhand, ace } = c.sides;
  if (c.part !== "return" || forehand + backhand + ace < 4) return null;
  const said = ([["on the backhand", backhand], ["on the forehand", forehand], [ace === 1 ? "a clean ace" : "clean aces", ace]] as const).filter(([, n]) => n > 0).sort((a, b) => b[1] - a[1]);
  return `${said.map(([w, n]) => `${n} ${w}`).join(", ")}.`;
}
/** How sure it is that this part costs the most. */
export function sureWords(l: Lead, told: number): string {
  const next = l.second && `${THE[l.second.part]} (${l.second.lost})`;
  if (l.is === "early") return `Only ${told === 1 ? "1 lost point" : `${told} lost points`} with a reason so far. About a match says more.`;
  if (l.is === "level") return `Level with ${THE[l.second!.part]}. Another match may split them.`;
  if (l.is === "close") return `Ahead of ${next}, but that could be luck. Another match will tell.`;
  return next ? `Well clear of ${next}, by more than luck usually gives.` : "Nothing else comes close.";
}
/** The label over the part: what it is to them. */
export function rankWords(l: Lead, c: Cost, name: string): string {
  if (c.part !== l.top.part) return `Also costs ${name}`;
  return l.is === "early" ? "So far" : l.is === "level" ? `Costs ${name} most, with another` : `Costs ${name} most`;
}

/** How many a part takes out of every 100 points played. */
export const inHundred = (t: Tally) => (t.of ? Math.round((100 * t.won) / t.of) : 0);
export const SINCE_WORDS: Record<Since["is"], string> = {
  less: "It costs less than before, by more than luck usually gives.",
  more: "It costs more than before, by more than luck usually gives.",
  level: "Not a change you could tell from luck yet.",
  early: "Too few points since to say. About a set tells you something.",
};

export const SPLIT_WORDS: Record<Split["id"], { title: string; a: string; b: string }> = {
  serves: { title: "Serving and returning", a: "On their serve", b: "Returning" },
  second: { title: "First serve and second", a: "First serve in", b: "Second serve" },
  length: { title: "Short points and long", a: "The shorter half", b: "The longer half" },
  court: { title: "Which side they serve from", a: "Deuce side", b: "Ad side" },
};
/** What a split that luck doesn't usually give says. */
export function splitWords(s: Split, name: string): string | null {
  if (!s.real) return null;
  const [better, worse] = percent(s.a) > percent(s.b) ? (["a", "b"] as const) : (["b", "a"] as const);
  if (s.id === "length") return better === "a" ? `${name} wins the short ones. The long ones get away.` : `${capital(name)} wins the long ones. The short ones get away.`;
  return s.id === "court" ? `More points won serving from the ${better === "a" ? "deuce" : "ad"} side than the ${worse === "a" ? "deuce" : "ad"} side.` : null;
}
