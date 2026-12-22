// The sports a player can be set up in, and what each one calls things: a badminton player hits shuttles, a cricketer
// bowls in the nets. Every sentence that names a ball or a place asks here, so none is written for squash and shown to
// a golfer. No React, so sport.test.ts can run it.

import type { Plan } from "./plan";

export const SPORTS = ["squash", "tennis", "golf", "padel", "badminton", "cricket", "table tennis", "pickleball", "other"] as const;
export type Sport = (typeof SPORTS)[number];
/** A sport whose target is in words, not a box on a squash court. */
export type WordSport = Exclude<Sport, "squash">;
export const WORD_SPORTS: readonly WordSport[] = SPORTS.filter((s) => s !== "squash");

type Aimed = Pick<Plan, "aim">;

/** Shots and words only one sport has, for a plan that doesn't say which it is. The first that fits. */
const TELLS: readonly [RegExp, WordSport][] = [
  [/\b(table tennis|ping[- ]?pong)\b/, "table tennis"],
  [/\b(pickleball|dinks?|third[- ]shot)\b/, "pickleball"],
  [/\b(padel|bandeja|v[ií]bora|bajada|chiquita|back glass)\b/, "padel"],
  [/\b(badminton|shuttle|shuttlecock|net (shot|kill|brush)|(backhand|forehand|punch) clear|jump smash)\b/, "badminton"],
  [/\b(cricket|bowling|batting|forward defence|cover drive|off drive|on drive|(pull|sweep|hook|cut|flick) shot|leg spin|off spin|googly|yorker)\b/, "cricket"],
];

/** A sport the coach's own words name for certain, or that only one sport could mean. */
export function namedIn(shot: string): WordSport | null {
  const typed = shot.toLowerCase();
  // Table tennis has another sport's name in it, so what gives one away is asked before the names are.
  return TELLS.find(([shots]) => shots.test(typed))?.[1] ?? WORD_SPORTS.find((s) => s !== "other" && new RegExp(`\\b${s}\\b`).test(typed)) ?? null;
}

/** The sport a plan was set up in. One from before plans said so is told by its words, as well as they give it away. */
export function sportOf({ aim }: Aimed): Sport {
  if (aim.on === "court") return "squash";
  if (aim.sport) return aim.sport;
  const named = namedIn(aim.shot);
  if (named) return named;
  if (/\b(iron|driver|wedge|putt\w*|pitch|chip\w*|bunker|fairway|hybrid|golf|tee)\b/i.test(aim.shot)) return "golf";
  if (/\b(squash|racketball)\b/i.test(aim.shot)) return "other";
  if (/\b(serve|return|forehand|backhand|volley|cross-court|lob|smash|topspin|slice)\b/i.test(aim.shot)) return "tennis";
  return "other";
}

/** How a shot is played, which decides what can change about it: somebody feeds a rally shot, and nobody feeds a putt. */
export type Manner = "bowl" | "putt" | "golf" | "serve" | "rally";
export function mannerOf(p: Aimed): Manner {
  if (p.aim.on === "court") return "rally";
  const { shot } = p.aim;
  const sport = sportOf(p);
  if (sport === "cricket" && /\b(bowl\w*|spin|seam|swing|googly|yorker|arm ball|bouncer)\b/i.test(shot)) return "bowl";
  if (sport === "golf") return /\bputt/i.test(shot) ? "putt" : "golf";
  return /\bserv(e|ing)\b/i.test(shot) && !/\breturn/i.test(shot) ? "serve" : "rally";
}
/** Nobody else puts the ball in play. */
export const alone = (p: Aimed) => mannerOf(p) !== "rally";

/** What they hit. */
export const ballWord = (p: Aimed, n = 2) => (sportOf(p) === "badminton" ? (n === 1 ? "shuttle" : "shuttles") : n === 1 ? "ball" : "balls");

/** What they do ten of on video: "10 serves". */
export function takesWord(p: Aimed): string {
  const manner = mannerOf(p);
  if (manner === "bowl") return "balls";
  if (manner === "putt") return "putts";
  if (manner === "serve") return "serves";
  const sport = sportOf(p);
  return sport === "squash" || sport === "tennis" || sport === "golf" || sport === "other" ? "swings" : "shots";
}

/** Where the two of them are when they count together: "on court". */
export function placeWords(p: Aimed): string {
  const sport = sportOf(p);
  const manner = mannerOf(p);
  if (sport === "golf") return manner === "putt" ? "on the green" : p.aim.on === "words" && /\b(chip|pitch|bunker|wedge)/i.test(p.aim.shot) ? "by the green" : "at the range";
  if (sport === "cricket") return manner === "bowl" ? "in the nets" : "at practice";
  if (sport === "table tennis") return "at the table";
  return sport === "other" ? "at practice" : "on court";
}
