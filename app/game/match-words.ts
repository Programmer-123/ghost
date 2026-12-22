// Every sentence of a match somebody taps in: the questions beside the court, each point as it would be told, the score as
// it's called, and the messages that are sent. The other player often has no name here, and sometimes neither has. No
// React, so match-words.test.ts can run it.

import { sameName, yourName, type Store } from "../coach/plan";
import { capital, day } from "../coach/words";
import { called, play, scoreOf, setsLine, type End, type Format, type Match, type Played, type Point, type Score, type Side, type Stroke, type Where, type Why } from "./match";
import type { Ask, More } from "./match-tap";

/** The two of them, as they go in the middle of a sentence. */
export type Names = { us: string; them: string };
export const namesIn = (m: Pick<Match, "player" | "against">): Names => ({ us: m.player || "the player", them: m.against || "the other player" });
/** "Alex v Jo", or "Alex's match" when nobody said who against. */
export const matchName = (m: Pick<Match, "player" | "against">) => (m.player && m.against ? `${m.player} v ${m.against}` : m.player ? `${m.player}'s match` : m.against ? `The match against ${m.against}` : "The match");

// ---- the questions ------------------------------------------------------------------------------------------------

/** What is asked at each step. `who` = who won it, when that is all anybody saw. */
export function question(ask: Ask | "who", names: Names, by: Side): string {
  if (ask === "serve") return `${capital(names[by])} serves`;
  if (ask === "end") return "How did it end?";
  if (ask === "miss") return "Which shot, and where?";
  if (ask === "winner") return "Which shot was it?";
  if (ask === "return") return "Which side was the return?";
  if (ask === "why") return "How did it get through?";
  if (ask === "who") return "Who won it?";
  return "That's the match";
}
/** Where the server should be standing: a point that was missed shows up here first. Not when there are no games, because
 *  then nobody has said where a game starts. */
export const standsAt = (s: Score, f: Format) => (!f.games || s.over ? "" : `from the ${s.court === "deuce" ? "right" : "left"}`);

/** A way a point can end, as its button says it: who, and what they did. */
export type Ending = { won: boolean; end: Extract<End, "serve" | "winner" | "miss">; who: string; did: string; note?: string };
/** The ways this point can end, a pair to a row: the ones the player won on the left and the ones they lost on the right. A
 *  row is always the same kind of ending, so nothing moves from one point to the next. */
export function endings(names: Names, by: Side): [won: Ending | null, lost: Ending | null][] {
  const us = capital(names.us), them = capital(names.them);
  return [
    by === "us" ? [{ won: true, end: "serve", who: `${us}'s serve`, did: "won it", note: "Ace, or missed return" }, null] : [null, { won: false, end: "serve", who: us, did: "missed the return", note: "Or it was an ace" }],
    [{ won: true, end: "winner", who: us, did: "hit a winner" }, { won: false, end: "winner", who: them, did: "hit a winner" }],
    [{ won: true, end: "miss", who: them, did: "missed" }, { won: false, end: "miss", who: us, did: "missed" }],
  ];
}

export const STROKE_WORDS: Record<Stroke, string> = { forehand: "Forehand", backhand: "Backhand", net: "Volley or smash" };
export const WHERE_WORDS: Record<Where, string> = { net: "Into the net", long: "Long", wide: "Wide" };
const whys = (us: string): Record<Why, string> => ({ position: `${us} was out of position`, short: `${us} left it short`, good: "Just a good shot" });
/** The answers to the last question, one to a row. Which shot missed, and where, is a grid of its own. */
export function answers(ask: "winner" | "return" | "why", names: Names): { says: string; more: More }[] {
  if (ask === "why") return (["position", "short", "good"] as const).map((why) => ({ says: whys(capital(names.us))[why], more: { why } }));
  const sides = (["forehand", "backhand"] as const).map((stroke) => ({ says: STROKE_WORDS[stroke], more: { stroke } as More }));
  return [...sides, ask === "winner" ? { says: STROKE_WORDS.net, more: { stroke: "net" } } : { says: "It was an ace", more: {} }];
}

// ---- a point, told ------------------------------------------------------------------------------------------------

const SHOTS: Record<Stroke, string> = { forehand: "a forehand", backhand: "a backhand", net: "a volley or smash" };
const WENT: Record<Where, string> = { net: "into the net", long: "long", wide: "wide" };
/** One point in words, only as far as it was tapped. "Jo's serve won it" is said of an ace and of a return nobody saw. */
export function pointWords(p: Point, names: Names): string {
  const us = capital(names.us), them = capital(names.them), won = capital(names[p.won ? "us" : "them"]);
  if (p.end === "double") return `${capital(names[p.by])} double faulted.`;
  if (p.end === "unseen") return `${won} won it. Nobody saw how.`;
  if (p.end === "serve") return p.stroke ? `${us} missed a ${p.stroke} return.` : `${won}'s serve won it.`;
  if (p.end === "miss") return p.won ? `${them} missed.` : `${us} missed${p.stroke ? ` ${SHOTS[p.stroke]}` : ""}${p.where ? `${p.stroke ? "," : ""} ${WENT[p.where]}` : ""}.`;
  if (p.won) return p.stroke === "net" ? `${us} hit a winner with a volley or smash.` : `${us} hit a ${p.stroke ? `${p.stroke} ` : ""}winner.`;
  return `${them} hit a winner.${p.why ? ` ${whys(us)[p.why]}.` : ""}`;
}

// ---- the score ----------------------------------------------------------------------------------------------------

/** The points of the game the way an umpire calls them, the server's first: "30-15", "15-all", "Deuce", "Advantage Jo". */
export function call(s: Score, f: Format, names: Names): string {
  const [a, b] = called(s, f);
  const lead = capital(names[s.points[0] > s.points[1] ? "us" : "them"]);
  if (!f.games || s.breaker) return a === b ? (a === "0" ? "0-0" : `${a}-all`) : `${Math.max(...s.points)}-${Math.min(...s.points)} to ${lead}`;
  if (a === "Ad" || b === "Ad") return `Advantage ${lead}`;
  if (a === b) return a === "40" ? "Deuce" : a === "0" ? "0-0" : `${a}-all`;
  return s.server === "us" ? `${a}-${b}` : `${b}-${a}`;
}
/** The whole score in one breath, for somebody who can't see it. */
export function scoreLine(m: Match): string {
  const s = scoreOf(m), names = namesIn(m), sets = setsLine(m);
  if (s.over) return `${sets}. ${capital(names[s.over])} won the match.`;
  return `${sets ? `${sets}. ` : ""}${call(s, m.format, names)}, ${names[s.server]} serving.`;
}
/** The one thing about the score worth a word of its own just now, or "". */
export function news(m: Match): string {
  const { score: s, points } = play(m), names = namesIn(m), last = points.at(-1);
  if (s.over) return `${capital(names[s.over])} won the match`;
  if (s.breakPoint) return "Break point";
  if (!last || !m.format.games || s.points[0] + s.points[1] > 0) return "";
  const won = names[last.won ? "us" : "them"], next = s.breaker ? `. Tie-break to ${s.breaker}` : "";
  return `${s.sets.length > last.at.sets.length ? "Set" : "Game"} to ${won}${next}`;
}

/** The score at the end, big: the sets, or the points when there were no games. The player's comes first. */
export function finalScore(m: Match): string {
  const s = scoreOf(m);
  if (m.format.games) return setsLine(m) || `${called(s, m.format).join("-")}`;
  return s.points.join("-");
}
/** What the score at the end means. */
export function finalWords(m: Match): string {
  const s = scoreOf(m), names = namesIn(m), n = m.points.length;
  const count = `${n} ${n === 1 ? "point" : "points"}`;
  if (s.over) return `${capital(names[s.over])} won, in ${count}.`;
  if (!m.format.games) return `${capital(names.us)} won ${s.points[0]} of ${count}.`;
  return m.done ? `Stopped there, after ${count}.` : `So far, after ${count}.`;
}

// ---- every point --------------------------------------------------------------------------------------------------

export type GameTold = { title: string; /** Who won it. Missing while it's being played. */ to?: string; points: { i: number; call: string; words: string; second: boolean }[] };
/** Every point, under the game it was in, in the order they were played. */
export function gamesTold(m: Match): GameTold[] {
  const { score, points } = play(m), names = namesIn(m), all: GameTold[] = [];
  const mark = (s: Score) => (m.format.games ? `${s.sets.length}/${s.games.join("-")}/${s.over ?? ""}` : "");
  points.forEach((p: Played, i) => {
    const s = p.at, last = i > 0 ? points[i - 1].at : null;
    if (!last || mark(last) !== mark(s)) all.push({ title: gameTitle(s, m.format, names), points: [] });
    all.at(-1)!.points.push({ i, call: s.over ? "" : call(s, m.format, names), words: pointWords(p, names), second: p.second === true && p.end !== "double" });
    if (m.format.games && !s.over && mark(points[i + 1]?.at ?? score) !== mark(s)) all.at(-1)!.to = names[p.won ? "us" : "them"];
  });
  return all;
}
function gameTitle(s: Score, f: Format, names: Names): string {
  if (!f.games) return "Points";
  if (s.over) return "After the match";
  if (s.breaker === 10) return "Tie-break to 10";
  return `Set ${s.sets.length + 1}, ${s.breaker ? "tie-break" : `${s.games.join("-")}. ${capital(names[s.server])} serving`}`;
}

// ---- how it's played ----------------------------------------------------------------------------------------------

export const GAMES_WORDS: Record<Format["games"], string> = { 6: "Sets to 6", 4: "Short sets, to 4", 0: "Just points" };
export const formatWords = (f: Format) => [GAMES_WORDS[f.games], ...(f.games && f.noAd ? ["sudden death at deuce"] : []), ...(f.games && f.decider ? ["a tie-break to 10 for a third set"] : [])].join(", ");

// ---- whose it is --------------------------------------------------------------------------------------------------

/** Does this phone belong to the coach this match is for? They may have changed what they're called since. */
export const isTheirs = (s: Store, m: Pick<Match, "coach">) => Boolean(m.coach && [yourName(s), ...(s.was ?? [])].some((n) => n !== "" && sameName(n, m.coach!)));
/** Does this phone keep a coach's players? */
export const coaches = (s: Store) => s.coach !== "" || s.plans.length > 0 || (s.teams ?? []).length > 0;
/**
 * Whether a match in a link goes in by itself: on the phone it was asked from, which has kept it since, or one with a
 * player of that name. A match for another coach is never put with a namesake here.
 */
export const goesIn = (s: Store, here: Match | undefined, m: Match) => Boolean(here) || (coaches(s) && (!m.coach || isTheirs(s, m)) && m.player !== "" && s.plans.some((p) => !p.sample && sameName(p.player, m.player)));

// ---- messages -----------------------------------------------------------------------------------------------------

const against = (m: Match) => (m.against ? ` against ${m.against}` : "");
/** To whoever will be watching. */
export const askToTap = (m: Match, url: string) => `Will you tap ${m.player ? `${m.player}'s` : "the"} match${against(m)} in for me while you watch? It's up to three taps a point, and the page keeps the score. No app, no login. ${url}`;
/** Back to the coach who asked, or to anybody. */
export function matchSent(m: Match, url: string): string {
  const s = scoreOf(m), names = namesIn(m);
  const how = s.over ? `${capital(names[s.over])} won ${s.over === "us" ? setsLine(m) : turned(setsLine(m))}` : m.format.games ? (setsLine(m) ? (m.done ? `Stopped at ${setsLine(m)}` : `${setsLine(m)} so far`) : "") : `${capital(names.us)} won ${s.points[0]} of ${m.points.length} points`;
  return `${matchName(m)}, ${day(m.at)}.${how ? ` ${how}.` : ""} See where the points went: ${url}`;
}
/** A score with the winner's games first, as anybody would say it. */
const turned = (sets: string) => sets.split(" ").map((x) => x.split("-").reverse().join("-")).join(" ");
