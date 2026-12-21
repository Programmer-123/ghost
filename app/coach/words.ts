// Every sentence the coach page builds from a plan: the shot and the target in plain words, what a count means, and
// the messages the coach and the player send each other. No numbers here but the counts themselves and the dates.
// No React, so plan.test.ts can run it.

import { FLOOR } from "../ghost/target/target";
import { shotOf } from "../ghost/target/shots";
import { depthWords, floorSize } from "../ghost/target/words";
import { DAY_MS, PRACTICE_BALLS, RETESTS, TEST_BALLS, daysSince, firstOf, floorFor, lastOf, nextRetest, retestOf, retestsOf, stateOf, verdict, type Count, type Kind, type Plan, type State, type Verdict } from "./plan";

export const capital = (s: string) => (s ? s[0].toUpperCase() + s.slice(1) : s);

/** "backhand straight drive", or the coach's own words for another sport. */
export function shotWords(p: Pick<Plan, "aim">): string {
  if (p.aim.on === "words") return p.aim.shot;
  return `${p.aim.stroke} ${shotOf(p.aim.shot)?.words ?? "shot"}`;
}

/** Where the ball has to land. */
export function targetWords(p: Pick<Plan, "aim">): string {
  if (p.aim.on === "words") return p.aim.target;
  const f = floorFor(p.aim);
  const side = f.x_m < 1.6 ? "by the side wall" : f.x_m > FLOOR.width_m - 1.6 ? "by the far side wall" : "in the middle";
  return `First bounce in the box: ${depthWords(f.z_m)}, ${side}`;
}

/** How to mark the box out on a squash court. */
export function tapeWords(p: Pick<Plan, "aim">): string | null {
  return p.aim.on === "court" ? `The box is ${floorSize(floorFor(p.aim))}. Mark its corners with tape, or use four bottles.` : null;
}

/** What whoever is tapping is asked for each ball. */
export const askWords = (p: Pick<Plan, "aim">) => (p.aim.on === "court" ? "First bounce in the box?" : "Did it hit the target?");

/** A player's name in a sentence, for a plan with no name on it. */
export const who = (p: Plan) => p.player || "Your player";
export const coachName = (p: Plan) => p.coach || "your coach";

export const day = (at: number) => new Date(at).toLocaleDateString("en-GB", { day: "numeric", month: "short" });
export function ago(at: number, now: number): string {
  const d = daysSince(at, now);
  return d === 0 ? "today" : d === 1 ? "yesterday" : `${d} days ago`;
}
function until(at: number, now: number): string {
  const d = Math.ceil((at - now) / DAY_MS - 0.01); // a count made this minute is due in exactly two weeks, not a day more
  return d <= 0 ? "now" : d === 1 ? "tomorrow" : `in ${d} days`;
}

export const KIND_WORDS: Record<Kind, string> = { first: "First count", practice: "Practice", retest: "Re-test" };
/** "Re-test", then "Second check". */
export const retestName = (p: Plan, nth = retestsOf(p).length) => (nth >= RETESTS - 1 ? "Second check" : "Re-test");

export const STATE_WORDS: Record<State, string> = { retest: "Re-test due", quiet: "Gone quiet", start: "Needs a first count", practising: "Practising", waiting: "Re-tested", done: "Finished" };

/** One line under a player's name: what happened last and what is next. */
export function lineFor(p: Plan, now: number): string {
  const s = stateOf(p, now);
  const last = lastOf(p);
  const due = nextRetest(p);
  if (s === "start") return `Count the first ${TEST_BALLS} together`;
  if (s === "retest") return `${retestName(p)} was due ${due !== null && now - due < DAY_MS ? "today" : due !== null ? day(due) : ""}`.trim();
  if (s === "quiet") return `Last count ${last ? ago(last.at, now) : "never"}`;
  if (s === "practising") return `Last count ${last ? ago(last.at, now) : ""}, re-test ${due === null ? "" : until(due, now)}`;
  if (s === "waiting") return `Second check ${due === null ? "" : until(due, now)}, to see if it stuck`;
  return "Both checks done";
}

/** What the change means, for anyone reading the result. */
export const VERDICT_WORDS: Record<Verdict, string> = {
  up: "Up by more than luck usually gives.",
  level: "Not a clear change yet. A gap this size is often just luck.",
  down: "Lower than the first count, by more than luck usually gives.",
};
/** What the coach might do about it. */
export const NEXT_WORDS: Record<Verdict, string> = {
  up: "Send them the result, then pick the next shot.",
  level: "Give it longer, or change the fix.",
  down: "Change the fix. This one isn't helping yet.",
};

/** The first count beside the newest re-test, with what it means. */
export function outcome(p: Plan): { before: Count; after: Count; means: Verdict } | null {
  const [before, after] = [firstOf(p), retestOf(p)];
  return before && after ? { before, after, means: verdict(before, after) } : null;
}

// ---- messages -----------------------------------------------------------------------------------------------------

const of = (c: Count) => `${c.hit} of ${c.of}`;
const hi = (p: Plan) => (p.player ? `Hi ${p.player}, ` : "Hi, ");

/** Coach to player: the plan. */
export const planMessage = (p: Plan, url: string) =>
  `${hi(p)}here's your one thing to work on${p.cue ? `: "${p.cue}"` : "."}${p.cue ? " " : ""}Count ${PRACTICE_BALLS} balls twice a week and send me the number. ${url}`;

/** Coach to player: what fits where they are. */
export function nudge(p: Plan, now: number, url: string): string {
  const s = stateOf(p, now);
  const first = firstOf(p);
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

/** Player to coach: a count. */
export const countMessage = (p: Plan, c: Count, url: string) => `${p.player ? `${p.player}: ` : ""}${of(c)} in, ${shotWords(p)}. ${url}`;
