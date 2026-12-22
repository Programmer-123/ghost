// Every sentence the coach page builds from a plan: the shot and the target in plain words, what a count means, and
// the messages the coach and the player send each other. No numbers here but the counts themselves and the dates.
// No React, so plan.test.ts can run it.

import { BRAND } from "./brand";
import { shotOf } from "../ghost/target/shots";
import { floorSize } from "../ghost/target/words";
import type { Ink } from "./frame";
import { alone, ballWord, mannerOf } from "./sport";
import { spotOf } from "./spots";
import { FEWEST, RETESTS, boxOf, daysBetween, ballsFor, filmsToo, firstOf, floorFor, justCounts, lastOf, nextRetest, retestOf, retestsOf, sameAim, stateOf, rate, verdict, type Count, type Kind, type Plan, type State, type Team, type Verdict } from "./plan";

export const capital = (s: string) => (s ? s[0].toUpperCase() + s.slice(1) : s);

/** "backhand straight drive", or the coach's own words for another sport. */
export function shotWords(p: Pick<Plan, "aim">): string {
  if (p.aim.on === "words") return p.aim.shot;
  return `${p.aim.stroke} ${shotOf(p.aim.shot)?.words ?? "shot"}`;
}

export { SPORTS, sportOf, type Sport } from "./sport";

/** Where the ball has to land. */
export function targetWords(p: Pick<Plan, "aim">): string {
  if (p.aim.on === "words") return p.aim.target;
  const { deep, far } = boxOf(p.aim.shot);
  return `First bounce in the box: ${deep ? "deep, behind the service box" : "short, at the front wall"}, by the ${far ? "far " : ""}side wall`;
}

/** How to mark the target out, and what to call a ball on its edge. Null when the coach made the target up themselves. */
export function tapeWords(p: Pick<Plan, "aim">): string | null {
  if (p.aim.on === "words") return spotOf(p)?.lay ?? null;
  const { deep } = boxOf(p.aim.shot);
  // A deep box starts where the painted line ends, so the line itself is outside it.
  return `The box is ${floorSize(floorFor(p.aim))}, starting at the ${deep ? "back line of the service box" : "front wall"}. Mark its corners with tape or flat markers. A ball on the tape is in.${deep ? " One on the painted line is out." : ""}`;
}

/** What whoever is tapping is asked for each ball. */
export const askWords = (p: Pick<Plan, "aim">) => (p.aim.on === "court" ? "First bounce in the box?" : (spotOf(p)?.ask ?? "Did it hit the target?"));

/** Counted again the way it was the first time. Nobody feeds a putt or a serve, so there it's the place that stays. */
export const sameAgain = (p: Pick<Plan, "aim">) => `Same shot, same target, ${alone(p) ? "same spot" : "same feed"}`;

/** What each colour drawn on a frame means, to the coach drawing it and to the player reading it. */
export const INK_WORDS: Record<Ink, { coach: string; player: string }> = {
  did: { coach: "What they did", player: "What you did" },
  do: { coach: "Do this", player: "Do this" },
};

/** Swings a player is asked to film. */
export const FILM_SWINGS = 10;
/** How to film them, so a coach can see what they need to. */
export const FILM_WORDS: readonly [string, string][] = [
  ["Where", "Behind you or side on, far enough back to see all of you, feet included."],
  ["How", `Prop the phone up. Normal video with the sound on, not slow motion, which stretches the sound ${BRAND} listens to.`],
  ["Again", "Remember the spot. You'll film from there next time too."],
];

/** A player's name in a sentence, for a plan with no name on it. */
export const who = (p: Plan) => p.player || "Your player";
export const coachName = (p: Plan) => p.coach || "your coach";

export const day = (at: number) => new Date(at).toLocaleDateString("en-GB", { day: "numeric", month: "short" });
/** When somebody joined, to the minute: what tells two players with one name apart. */
export const joinedAt = (p: Pick<Plan, "made">) => `${day(p.made)}, ${new Date(p.made).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" })}`;
export function ago(at: number, now: number): string {
  const d = daysBetween(at, now);
  return d <= 0 ? "today" : d === 1 ? "yesterday" : `${d} days ago`;
}
function until(at: number, now: number): string {
  const d = daysBetween(now, at);
  return d <= 0 ? "today" : d === 1 ? "tomorrow" : `in ${d} days`;
}

export const KIND_WORDS: Record<Kind, string> = { first: "First count", practice: "Practice", retest: "Re-test" };
/** "Re-test", then "Second check". */
export const retestName = (p: Plan, nth = retestsOf(p).length) => (nth >= RETESTS - 1 ? "Second check" : "Re-test");

export const STATE_WORDS: Record<State, string> = { fix: "Needs your fix", retest: "Re-test due", look: "Your call", quiet: "Gone quiet", start: "Needs a first count", practising: "Practising", waiting: "Re-tested", done: "Finished" };

/** One line under a player's name: what happened last and what is next. */
export function lineFor(p: Plan, now: number): string {
  const s = stateOf(p, now);
  const last = lastOf(p);
  const due = nextRetest(p);
  if (s === "start") return p.remote ? `Waiting for their first ${ballsFor("first", p)}${filmsToo(p) ? " and a video" : ""}` : `Count the first ${ballsFor("first", p)} together`;
  if (s === "fix") return `Their first count came ${last ? ago(last.at, now) : "in"}`;
  if (s === "retest" && due !== null) return `${retestName(p)} ${daysBetween(due, now) <= 0 ? "is due today" : `was due ${day(due)}`}`;
  if (s === "look") return "Their practice needs you to pick what's next";
  if (s === "quiet") return `Last count ${last ? ago(last.at, now) : "never"}`;
  if (s === "practising") return `Last count ${last ? ago(last.at, now) : ""}, re-test ${due === null ? "" : until(due, now)}`;
  if (s === "waiting") return `Second check ${due === null ? "" : until(due, now)}, to see if it stuck`;
  return "Both checks done";
}

/** What the change means, for anyone reading the result. */
export const VERDICT_WORDS: Record<Verdict, string> = {
  up: "A clear jump. A gap this big rarely happens by chance.",
  level: "Too close to call. A gap this size often comes and goes by chance.",
  down: "Clearly lower than the first count. A gap this big rarely happens by chance.",
  short: `Too few to compare. It takes ${FEWEST} or more each time.`,
};
/** About how many more have to go in, out of this many, before luck is ruled out: worked out for a player who gets a
 *  third to a half in, where it takes the most. */
export function aboutMore(of: number): number {
  const hit = Math.round(0.4 * of);
  let more = 1;
  while (hit + more < of && verdict({ at: 0, kind: "first", hit, of }, { at: 0, kind: "retest", hit: hit + more, of }) !== "up") more++;
  return more;
}
/** What the coach might do about it. */
export function nextWords(p: Plan, means: Verdict): string {
  const n = ballsFor("retest", p);
  if (means === "up") return "Send them the report, then pick the next shot.";
  if (means === "short") return `Count a full ${n} to find out.`;
  if (justCounts(p)) return "Give them one thing to work on, then count again.";
  if (means === "level") return `Give it longer. Out of ${n}, it takes about ${aboutMore(n)} more in to rule out luck.`;
  return `Check it was the same ${alone(p) ? "spot" : "feed"} and target. If it was, change the fix.`;
}

/** The first count beside the newest re-test, with what it means. */
export function outcome(p: Plan): { before: Count; after: Count; means: Verdict } | null {
  const [before, after] = [firstOf(p), retestOf(p)];
  return before && after ? { before, after, means: verdict(before, after) } : null;
}

// ---- messages -----------------------------------------------------------------------------------------------------

const of = (c: Count) => `${c.hit} of ${c.of}`;
const hi = (p: Plan) => (p.player ? `Hi ${p.player}, ` : "Hi, ");

/** Coach to player, before the first count: what to film and count on their own. */
export const filmMessage = (p: Plan, url: string) => `${hi(p)}film yourself ${doing(p)}, then count ${ballsFor("first", p)} at the target, and send me both. This shows you how: ${url}`;
function doing(p: Plan): string {
  const manner = mannerOf(p);
  return manner === "bowl" ? `bowling ${FILM_SWINGS} balls` : manner === "putt" ? `hitting ${FILM_SWINGS} putts` : `hitting your ${shotWords(p)} ${FILM_SWINGS} times`;
}

/** Coach to player: the plan. */
export function planMessage(p: Plan, url: string): string {
  const some = `count ${ballsFor("practice", p)} ${ballWord(p)}`;
  return p.cue ? `${hi(p)}here's your one thing to work on: "${p.cue}"${/[.!?\u2026]$/.test(p.cue) ? "" : "."} ${capital(some)} twice a week and send me the number. ${url}` : `${hi(p)}next time you practise, ${some} on your ${shotWords(p)} and send me the number. ${url}`;
}

/** Coach to player: what fits where they are. */
export function nudge(p: Plan, now: number, url: string): string {
  const s = stateOf(p, now);
  const first = firstOf(p);
  if (s === "start" && filmsToo(p)) return filmMessage(p, url);
  if (s === "start" && p.remote) return `${hi(p)}count ${ballsFor("first", p)} of your ${shotWords(p)} at the target and send me the number. ${url}`;
  if (s === "retest" && first && p.remote) {
    return `${hi(p)}your first ${shotWords(p)} count was ${of(first)}. Time to count ${ballsFor("retest", p)} again${filmsToo(p) ? `. Film ${FILM_SWINGS} from the same spot first, and send me both.` : " and send me the number."} ${url}`;
  }
  if (s === "retest" && first) {
    return `${hi(p)}your first ${shotWords(p)} count was ${of(first)}. It's time to count again and see if it moved. When are you next free?`;
  }
  if (s === "quiet") return `${hi(p)}how's the ${shotWords(p)} going? Next time you practise, count ${ballsFor("practice", p)} ${ballWord(p)} and send me the number. ${url}`;
  return planMessage(p, url);
}

/** Coach to player, or to a parent: the result. */
export function resultMessage(p: Plan, url: string): string {
  const o = outcome(p);
  return `${p.player ? `${p.player}'s ${shotWords(p)}` : capital(shotWords(p))}${o ? `: ${of(o.before)}, then ${of(o.after)}.` : "."} ${url}`;
}

/** On the button that starts a count, or goes back to one left half done. */
export const countWords = (kind: Kind, tapped: number, p: Pick<Plan, "aim">) => (tapped > 0 ? `Carry on, ${tapped} of ${ballsFor(kind, p)}` : `Count ${ballsFor(kind, p)} ${ballWord(p)}`);

/** Captain to a whole team, whatever the team needs next: join, count again, or catch the others up. */
export function teamMessage(t: Team, members: readonly Plan[], now: number, url: string): string {
  const on = members.filter((p) => !p.ended && sameAim(p.aim, t.aim)); // the shot this link sets, not one from before it
  const firsts = on.flatMap((p) => firstOf(p) ?? []);
  if (firsts.length === 0) return `${t.team.name}: how many of ${ballsFor("first", t)} can you get in? Film your ${shotWords(t)} on any phone, with or without an Apple Watch, or just count it, and send me your number. ${url}`;
  if (on.some((p) => stateOf(p, now) === "retest")) return `${t.team.name}: time to count ${ballsFor("retest", t)} again and see if it moved. Open this and tap your name, or type it again if it isn't there. ${url}`;
  const [hit, all] = [firsts.reduce((n, c) => n + c.hit, 0), firsts.reduce((n, c) => n + c.of, 0)];
  return `${t.team.name}: ${firsts.length === 1 ? "the first count is" : `${firsts.length} first counts are`} in${firsts.length < 3 ? "" : `, ${rate({ hit, of: all })}% on target`}. Haven't done yours? ${url}`; // under three, the share would say whose it is
}
