// Every sentence the coach page builds from a plan: the shot and the target in plain words, what a count means, and
// the messages the coach and the player send each other. No numbers here but the counts themselves and the dates.
// No React, so plan.test.ts can run it.

import { BRAND } from "./brand";
import { shotOf } from "../ghost/target/shots";
import { floorSize } from "../ghost/target/words";
import type { Ink } from "./frame";
import { FEWEST, PRACTICE_BALLS, RETESTS, TEST_BALLS, boxOf, daysBetween, ballsFor, filmsToo, firstOf, floorFor, justCounts, lastOf, nextRetest, retestOf, retestsOf, sameAim, stateOf, rate, verdict, type Count, type Kind, type Plan, type State, type Says, type SayId, type Store, type Team, type Verdict } from "./plan";
import { SAYS, fill, joinUp, type Values } from "./says";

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

export const STATE_WORDS: Record<State, string> = { fix: "Needs your fix", retest: "Re-test due", look: "Your call", quiet: "Gone quiet", start: "Needs a first count", practising: "Practising", waiting: "Re-tested", done: "Finished" };

/** One line under a player's name: what happened last and what is next. */
export function lineFor(p: Plan, now: number): string {
  const s = stateOf(p, now);
  const last = lastOf(p);
  const due = nextRetest(p);
  if (s === "start") return p.remote ? `Waiting for their first ${TEST_BALLS}${filmsToo(p) ? " and a video" : ""}` : `Count the first ${TEST_BALLS} together`;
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
  short: `Too few balls to compare. It takes ${FEWEST} or more each time.`,
};
/** What the coach might do about it. */
export function nextWords(p: Plan, means: Verdict): string {
  if (means === "up") return justCounts(p) ? "Pick what they count next." : "Pick the next fix, so there's something to come back for.";
  if (means === "short") return `Count a full ${TEST_BALLS} to find out.`;
  if (justCounts(p)) return "Give them one thing to work on, then count again.";
  if (means === "level") return "Keep the fix and count again, or change the cue.";
  return "Check it was the same feed and target. If it was, change the cue.";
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
export const filmMessage = (p: Plan, url: string) => `${hi(p)}film yourself hitting your ${shotWords(p)} ${FILM_SWINGS} times, then count ${TEST_BALLS} at the target, and send me both. This shows you how: ${url}`;

/** Coach to player: the plan. */
export const planMessage = (p: Plan, url: string) =>
  p.cue ? `${hi(p)}here's your one thing to work on: "${p.cue}"${/[.!?\u2026]$/.test(p.cue) ? "" : "."} Count ${PRACTICE_BALLS} balls twice a week and send me the number. ${url}` : `${hi(p)}next time you're on, count ${PRACTICE_BALLS} balls on your ${shotWords(p)} and send me the number. ${url}`;

/** What is the coach's own in a message: their wording, and the page a player books on, when they have given them. */
export type Own = { says?: Says; book?: string };
/** The page a player books on, from a coach's details or a plan's, wherever those are kept. */
export const bookOf = (from: { by?: { book?: string } }): string | undefined => (from.by?.book?.startsWith("https://") ? from.by.book : undefined);
export const ownOf = (s: Store): Own => ({ says: s.says, book: bookOf(s as { by?: { book?: string } }) });
/** Their wording, filled in for this player. One that comes to nothing is as good as none, so ours stands in. */
function say(p: Plan, id: SayId, own: Own, more: Values = {}): string {
  const [first, last] = [firstOf(p), lastOf(p)];
  const values: Values = { name: p.player, shot: shotWords(p), "first count": first && of(first), "last count": last && of(last), ...more };
  return fill(own.says?.[id] ?? "", values) || fill(SAYS[id].ours, values);
}
/** The end of a message that needs the two of them on court. */
export const meet = ({ book }: Own) => (book ? `Book a time here: ${book}` : "When are you next free?");

/** Coach to player: what fits where they are. */
export function nudge(p: Plan, now: number, url: string, own: Own = {}): string {
  const s = stateOf(p, now);
  if (s === "start" && filmsToo(p)) return filmMessage(p, url);
  if (s === "start" && p.remote) return `${hi(p)}count ${TEST_BALLS} of your ${shotWords(p)} at the target and send me the number. ${url}`;
  if (s === "start") return `${hi(p)}let's find a time to count your first ${TEST_BALLS} on your ${shotWords(p)}. ${meet(own)}`;
  if (s === "retest") return againMessage(p, url, own);
  if (s === "quiet") return quietMessage(p, url, own);
  return planMessage(p, url);
}
/** Coach to player: no count for a while. */
export const quietMessage = (p: Plan, url: string, own: Own = {}) => joinUp(say(p, "quiet", own), `Next time you're on, count ${PRACTICE_BALLS} balls and send me the number. ${url}`);
/** Coach to player: time for the re-test, or nearly. */
export function againMessage(p: Plan, url: string, own: Own = {}): string {
  const alone = filmsToo(p) ? `Film ${FILM_SWINGS} from the same spot first, then count ${TEST_BALLS}, and send me both. ${url}` : `Count ${TEST_BALLS} and send me the number. ${url}`;
  return joinUp(say(p, "retest", own), p.remote ? alone : meet(own));
}
/** Coach to player: what they did well. `did` is a count of theirs, in words (week.ts). */
export const praiseMessage = (p: Plan, did: string, own: Own = {}) => say(p, "praise", own, { "what went well": did });

/** Coach to player: how a re-test went, in both counts, and what happens now. */
export function resultNote(p: Plan, now: number, url: string, own: Own = {}): string {
  const o = outcome(p);
  if (!o) return planMessage(p, url);
  if (o.means === "up") return joinUp(praiseMessage(p, `your ${shotWords(p)} went from ${of(o.before)} to ${of(o.after)}`, own), p.remote ? "I'll send you the next thing to work on." : own.book ? `Let's start on the next thing. ${meet(own)}` : "When are you next free to start on the next thing?");
  const due = nextRetest(p);
  const counts = `${hi(p)}your ${shotWords(p)} re-test is in: ${of(o.before)} the first time, ${of(o.after)} this time.`;
  const again = due === null ? "" : `${p.remote ? "Count" : "We count"} again around ${day(Math.max(due, now))}. `;
  if (o.means === "level" && due !== null) return `${counts} That's too close to call, so ${p.cue ? "keep going with the same cue" : "keep going"}. ${again}${url}`;
  if (o.means === "short") return `${counts} That's too few balls to compare. ${p.remote ? `Count all ${TEST_BALLS} next time. ${again}${url}` : `Let's count a full ${TEST_BALLS}. ${meet(own)}`}`;
  return `${counts} ${o.means === "level" ? "That's too close to call. " : ""}Let's look at it together. ${p.remote ? "Send me a video when you're next on." : meet(own)}`;
}
/** Coach to player: both checks are done and nothing is set after them. */
export function whatNext(p: Plan, own: Own = {}): string {
  const o = outcome(p);
  return `${hi(p)}that's both checks done on your ${shotWords(p)}${o ? `: ${of(o.before)} at the start, ${of(o.after)} now` : ""}. What do you want to work on next?${p.remote ? "" : ` ${meet(own)}`}`;
}

/** What a player does about a re-test, on their own page. */
export function ownNext(p: Plan, means: Verdict, now: number): string {
  const coach = coachName(p);
  const due = nextRetest(p);
  if (means === "up") return `Ask ${coach} what to work on next.`;
  if (means === "short") return `Count all ${TEST_BALLS} next time, so the two can be compared.`;
  if (means === "down") return `Talk it through with ${coach} before you change anything.`;
  return due === null ? `Ask ${coach} whether to keep going or try something else.` : `Keep going. ${p.remote ? "Count" : `You and ${coach} count`} again around ${day(Math.max(due, now))}.`;
}
/** Player to coach: how their re-test went, asking for what comes next. One they counted themselves goes with it. */
export function lessonMessage(p: Plan, url: string): string {
  const o = outcome(p);
  const ask = p.remote ? "What should I work on next?" : "When are you next free for a lesson?";
  const counts = o ? ` my ${shotWords(p)} was ${of(o.before)} at first, and ${of(o.after)} in the re-test.` : "";
  return `${p.coach ? `Hi ${p.coach},` : "Hi,"}${counts} ${ask}${p.player ? ` ${p.player}` : ""}${p.remote ? ` ${url}` : ""}`;
}

/** Coach to player, or to a parent: the result. */
export function resultMessage(p: Plan, url: string): string {
  const o = outcome(p);
  return `${p.player ? `${p.player}'s ${shotWords(p)}` : capital(shotWords(p))}${o ? `: ${of(o.before)}, then ${of(o.after)}.` : "."} ${url}`;
}

/** On the button that starts a count, or goes back to one left half done. */
export const countWords = (kind: Kind, tapped: number) => (tapped > 0 ? `Carry on, ${tapped} of ${ballsFor(kind)}` : `Count ${ballsFor(kind)} balls`);

/** Captain to a whole team, whatever the team needs next: join, count again, or catch the others up. */
export function teamMessage(t: Team, members: readonly Plan[], now: number, url: string): string {
  const on = members.filter((p) => !p.ended && sameAim(p.aim, t.aim)); // the shot this link sets, not one from before it
  const firsts = on.flatMap((p) => firstOf(p) ?? []);
  if (firsts.length === 0) return `${t.team.name}: how many of ${TEST_BALLS} can you get in? Film your ${shotWords(t)} on any phone, with or without an Apple Watch, or just count it, and send me your number. ${url}`;
  if (on.some((p) => stateOf(p, now) === "retest")) return `${t.team.name}: time to count ${TEST_BALLS} again and see if it moved. Open this and tap your name, or type it again if it isn't there. ${url}`;
  const [hit, all] = [firsts.reduce((n, c) => n + c.hit, 0), firsts.reduce((n, c) => n + c.of, 0)];
  return `${t.team.name}: ${firsts.length === 1 ? "the first count is" : `${firsts.length} first counts are`} in${firsts.length < 3 ? "" : `, ${rate({ hit, of: all })}% on target`}. Haven't done yours? ${url}`; // under three, the share would say whose it is
}
