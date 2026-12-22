// Every sentence the coach page builds from a plan: the shot and the target in plain words, what a count means, and
// the messages the coach and the player send each other. No numbers here but the counts themselves, the dates, and what
// settle.ts works out from them.
// No React, so plan.test.ts can run it.

import { BRAND } from "./brand";
import { shotOf } from "../ghost/target/shots";
import { floorSize } from "../ghost/target/words";
import type { Ink } from "./frame";
import { FEWEST, PRACTICE_BALLS, RETESTS, TEST_BALLS, adding, boxOf, daysBetween, ballsFor, filmsToo, firstOf, floorFor, justCounts, lastOf, nextRetest, retestOf, retestsOf, sameAim, setsToAdd, stateOf, rate, verdict, type Count, type Kind, type Plan, type State, type Team, type Verdict, type Whole } from "./plan";
import { EXTRAS, SET, canAdd, moreSets, wouldShow } from "./settle";

export const capital = (s: string) => (s ? s[0].toUpperCase() + s.slice(1) : s);

/** "backhand straight drive", or the coach's own words for another sport. */
export function shotWords(p: Pick<Plan, "aim">): string {
  if (p.aim.on === "words") return p.aim.shot;
  return `${p.aim.stroke} ${shotOf(p.aim.shot)?.words ?? "shot"}`;
}

export const SPORTS = ["squash", "tennis", "golf", "other"] as const;
export type Sport = (typeof SPORTS)[number];
/** The sport, as well as the coach's own words give it away. It only picks which drawing and examples to show, and how
 *  soon a second ball can follow a first. */
export function sportOf({ aim }: Pick<Plan, "aim">): Sport {
  if (aim.on === "court") return "squash";
  if (/\b(iron|driver|wedge|putt\w*|pitch|chip\w*|bunker|fairway|hybrid|golf|tee)\b/i.test(aim.shot)) return "golf";
  if (/\b(padel|badminton|pickleball|table|squash|racketball)\b/i.test(aim.shot)) return "other";
  if (/\b(serve|return|forehand|backhand|volley|cross-court|lob|smash|topspin|slice|tennis)\b/i.test(aim.shot)) return "tennis";
  return "other";
}

/** Where the ball has to land. */
export function targetWords(p: Pick<Plan, "aim">): string {
  if (p.aim.on === "words") return p.aim.target;
  const { deep, far } = boxOf(p.aim.shot);
  return `First bounce in the box: ${deep ? "deep, behind the service box" : "short, at the front wall"}, by the ${far ? "far " : ""}side wall`;
}

/** How to mark the box out on a squash court, and what to call a ball on its edge. */
export function tapeWords(p: Pick<Plan, "aim">): string | null {
  if (p.aim.on === "words") return null;
  const { deep } = boxOf(p.aim.shot);
  // A deep box starts where the painted line ends, so the line itself is outside it.
  return `The box is ${floorSize(floorFor(p.aim))}, starting at the ${deep ? "back line of the service box" : "front wall"}. Mark its corners with tape or flat markers. A ball on the tape is in.${deep ? " One on the painted line is out." : ""}`;
}

/** What whoever is tapping is asked for each ball. */
export const askWords = (p: Pick<Plan, "aim">) => (p.aim.on === "court" ? "First bounce in the box?" : "Did it hit the target?");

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

/** A count by its name in the list, with which set it is when it was added to the one before it. */
export function countName(p: Plan, c: Count): string {
  if (c.other || c.kind === "practice") return KIND_WORDS[c.kind];
  const wholes = c.kind === "first" ? [firstOf(p)] : retestsOf(p);
  const setIn = (w?: Whole) => w?.sets.findIndex((s) => s.at === c.at) ?? -1;
  const nth = wholes.findIndex((w) => setIn(w) >= 0);
  if (nth < 0) return c.add ? "Extra set, left out" : KIND_WORDS[c.kind]; // it came in after its re-test was settled
  const set = setIn(wholes[nth]);
  return `${c.kind === "retest" ? retestName(p, nth) : KIND_WORDS.first}${set ? `, set ${set + 1}` : ""}`;
}

const NUMBERS: Record<number, string> = { 2: "two", 3: "three" };
/** How a count was made, when it took more than one set: "over two days". "" for one set. */
export function overWords(c: Count & { sets?: readonly Count[] }): string {
  if (!c.sets || c.sets.length < 2) return "";
  const days = new Set(c.sets.map((s) => new Date(s.at).toDateString())).size;
  return days > 1 ? `over ${NUMBERS[days]} days` : `in ${NUMBERS[c.sets.length]} sets`;
}
/** The day it was made, or its first and last: "3 Jan", "3 to 5 Jan". */
export function whenMade(c: Count & { sets?: readonly Count[] }): string {
  const [from, to] = [day(c.at), day(c.sets?.at(-1)?.at ?? c.at)];
  if (from === to) return from;
  return `${from.split(" ")[1] === to.split(" ")[1] ? from.split(" ")[0] : from} to ${to}`;
}

export const STATE_WORDS: Record<State, string> = { fix: "Needs your fix", retest: "Re-test due", look: "Your call", quiet: "Gone quiet", more: "Next set to come", second: "One set in", start: "Needs a first count", practising: "Practising", waiting: "Re-tested", done: "Finished" };

/** One line under a player's name: what happened last and what is next. */
export function lineFor(p: Plan, now: number): string {
  const s = stateOf(p, now);
  const last = lastOf(p);
  const due = nextRetest(p);
  if (s === "start") return p.remote ? `Waiting for their first ${TEST_BALLS}${filmsToo(p) ? " and a video" : ""}` : `Count the first ${TEST_BALLS} together`;
  if (s === "fix") return `Their first count came ${last ? ago(last.at, now) : "in"}`;
  if (s === "retest" && due !== null) return `${retestName(p)} ${daysBetween(due, now) <= 0 ? "is due today" : `was due ${day(due)}`}`;
  if (s === "second") return p.remote ? "Waiting for their second set, on another day" : `Count the second ${TEST_BALLS} ${adding(p, now) ? "together" : "on another day"}`;
  if (s === "more") return `Too close to call. ${p.remote ? "Waiting for their next set" : `The next set ${adding(p, now) ? "can be counted now" : "is for another day"}`}`;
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
  short: `Too few balls to compare. It takes ${FEWEST} or more each time.`,
};
/** The same for one result. With sets added the bar is higher, so a gap that falls short of it isn't one that often
 *  comes and goes by chance: it is one that wasn't enough for this many looks. */
export const verdictWords = ({ means, after }: { means: Verdict; after: Whole }) =>
  means === "level" && after.sets.length > 1 ? "Too close to call. With sets added, it takes a bigger gap than this." : VERDICT_WORDS[means];
/** How many balls a re-test can come to, said before it is counted: a set added because the last one was close is only
 *  fair when it was always going to be. */
export const PLANNED_WORDS = `If it's too close to call, the plan is up to two more sets of ${SET}, on other days.`;
/** The same for one plan, or "" when its first count is a size that sets can't be added to. */
export function plannedFor(p: Plan): string {
  const first = firstOf(p);
  return first && canAdd(first) ? ` ${PLANNED_WORDS}` : "";
}
/** Beside every offer of an added set: what the stricter levels in settle.ts are for. */
export const PAID_WORDS = "That's in the plan. The total then has to clear a higher bar, to pay for the extra look.";
/** The gap between two counts, in every 40 balls: "9 more", "about 5 fewer". */
function gapWords(before: Count, after: Count): string {
  const gap = SET * (after.hit / after.of - before.hit / before.of);
  const n = Math.round(Math.abs(gap));
  return `${Math.abs(Math.abs(gap) - n) < 0.01 ? "" : "about "}${n} ${gap > 0 ? "more" : "fewer"}`;
}
/** What would settle a re-test that's too close to call, with the gap that takes for granted, or why it can't be settled
 *  now. `you` = said to the player. */
export function settleWords(p: Plan, now: number, you = false): string {
  const [first, again] = [firstOf(p), retestOf(p)];
  if (!first || !again) return "";
  const n = setsToAdd(p, now);
  if (n) return `If ${you ? "you" : "they"} keep hitting the target ${gapWords(first, again)} times in every ${SET} than at first, ${n === 1 ? `another ${SET} on a different day` : `two more sets of ${SET}, on two more days,`} would probably settle it.`;
  if (you) return "";
  const next = first.of <= SET && !p.team && !p.noVideo ? ` Next time, count two sets of ${SET} before you start, on two days.` : "";
  if (again.sets.length > EXTRAS) return `Every set in the plan is in, so leave it as too close to call.${next}`;
  if (!canAdd(first) || again.of % SET) return `Count all ${SET} each time, so that sets can be added as planned.`;
  if (moreSets(first, again)) return `It's too long ago to add another set to.${next}`;
  if (!wouldShow(first, again)) return `More balls now probably won't settle it, because the two are so alike.${next}`;
  return first.of <= SET ? `More balls now probably won't settle it, because the first count was only ${first.of}.${next}` : "More balls now probably won't settle it. If something has changed, it's by a little.";
}
/** What the coach might do about it. */
export function nextWords(p: Plan, means: Verdict, now: number): string {
  if (means === "up") return "Send them the report, then pick the next shot.";
  if (means === "short") return `Count a full ${TEST_BALLS} to find out.`;
  if (means === "level" && setsToAdd(p, now)) return `${settleWords(p, now)} ${PAID_WORDS}`;
  if (means === "level" && !justCounts(p)) return settleWords(p, now);
  if (justCounts(p)) return "Give them one thing to work on, then count again.";
  return "Check it was the same feed and target. If it was, change the fix.";
}

/** The first count beside the newest re-test, with what it means. */
export function outcome(p: Plan): { before: Whole; after: Whole; means: Verdict } | null {
  const [before, after] = [firstOf(p), retestOf(p)];
  return before && after ? { before, after, means: verdict(before, after) } : null;
}

// ---- messages -----------------------------------------------------------------------------------------------------

const of = (c: Count) => `${c.hit} of ${c.of}${overWords(c) ? ` ${overWords(c)}` : ""}`;
const hi = (p: Plan) => (p.player ? `Hi ${p.player}, ` : "Hi, ");

/** Coach to player, before the first count: what to film and count on their own. */
export const filmMessage = (p: Plan, url: string) => `${hi(p)}film yourself hitting your ${shotWords(p)} ${FILM_SWINGS} times, then count ${TEST_BALLS} at the target, and send me both.${p.twice ? ` Then count another ${TEST_BALLS} on a different day.` : ""} This shows you how: ${url}`;

/** Coach to player: the plan. */
export const planMessage = (p: Plan, url: string) =>
  p.cue ? `${hi(p)}here's your one thing to work on: "${p.cue}"${/[.!?\u2026]$/.test(p.cue) ? "" : "."} Count ${PRACTICE_BALLS} balls twice a week and send me the number. ${url}` : `${hi(p)}next time you're on, count ${PRACTICE_BALLS} balls on your ${shotWords(p)} and send me the number. ${url}`;

/** Coach to player: what fits where they are. */
export function nudge(p: Plan, now: number, url: string): string {
  const s = stateOf(p, now);
  const first = firstOf(p);
  if (s === "start" && filmsToo(p)) return filmMessage(p, url);
  if (s === "start" && p.remote) return `${hi(p)}count ${TEST_BALLS} of your ${shotWords(p)} at the target and send me the number. ${url}`;
  if (s === "second" && first) return `${hi(p)}your first set is in, ${of(first)}. Before we start on anything, ${p.remote ? `count another ${TEST_BALLS} on a different day and send me the number. ${url}` : `we'll count another ${TEST_BALLS} on a different day. When are you next free?`}`;
  const again = retestOf(p);
  if (s === "more" && first && again) {
    const ask = p.remote ? `Send me the number. ${url}` : "When are you next free?";
    return `${hi(p)}your ${shotWords(p)} went from ${of(first)} to ${of(again)}, which is too close to call. As planned, next is another ${TEST_BALLS} on a different day. ${ask}`;
  }
  if (s === "retest" && first && p.remote) {
    return `${hi(p)}your first ${shotWords(p)} count was ${of(first)}. Time to count ${TEST_BALLS} again${filmsToo(p) ? `. Film ${FILM_SWINGS} from the same spot first, and send me both.` : " and send me the number."} ${url}`;
  }
  if (s === "retest" && first) {
    return `${hi(p)}your first ${shotWords(p)} count was ${of(first)}. It's time to count again and see if it moved. When are you next free?`;
  }
  if (s === "quiet") return `${hi(p)}how's the ${shotWords(p)} going? Next time you're on, count ${PRACTICE_BALLS} balls and send me the number. ${url}`;
  return planMessage(p, url);
}

/** Coach to player, or to a parent: the result. */
export function resultMessage(p: Plan, url: string): string {
  const o = outcome(p);
  return `${p.player ? `${p.player}'s ${shotWords(p)}` : capital(shotWords(p))}${o ? `: ${of(o.before)}, then ${of(o.after)}.` : "."} ${url}`;
}

/** On the button that starts a count, or goes back to one left half done. */
export const countWords = (kind: Kind, tapped: number, add = false) => (tapped > 0 ? `Carry on, ${tapped} of ${ballsFor(kind)}` : add ? `Count another ${ballsFor(kind)}` : `Count ${ballsFor(kind)} balls`);

/** Captain to a whole team, whatever the team needs next: join, count again, or catch the others up. */
export function teamMessage(t: Team, members: readonly Plan[], now: number, url: string): string {
  const on = members.filter((p) => !p.ended && sameAim(p.aim, t.aim)); // the shot this link sets, not one from before it
  const firsts = on.flatMap((p) => firstOf(p) ?? []);
  if (firsts.length === 0) return `${t.team.name}: how many of ${TEST_BALLS} can you get in? Film your ${shotWords(t)} on any phone, with or without an Apple Watch, or just count it, and send me your number. ${url}`;
  if (on.some((p) => stateOf(p, now) === "retest")) return `${t.team.name}: time to count ${TEST_BALLS} again and see if it moved. Open this and tap your name, or type it again if it isn't there. ${url}`;
  const [hit, all] = [firsts.reduce((n, c) => n + c.hit, 0), firsts.reduce((n, c) => n + c.of, 0)];
  return `${t.team.name}: ${firsts.length === 1 ? "the first count is" : `${firsts.length} first counts are`} in${firsts.length < 3 ? "" : `, ${rate({ hit, of: all })}% on target`}. Haven't done yours? ${url}`; // under three, the share would say whose it is
}
