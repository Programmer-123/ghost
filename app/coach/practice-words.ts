// What each practice step says to the player and the coach, and why it's the one they're on. A step back is never
// called failing. No React, so practice.test.ts can run it.

import { floorSize } from "../ghost/target/words";
import { SIZE_IDS, floorFor, type Plan, type Size } from "./plan";
import { AS_SET, practiceNow, type Now, type Step, type Why } from "./practice";
import { coachName, shotWords, sportOf } from "./words";

type Told = { name: string; how: string };

const resized = (size: Size, by: 1 | -1): Size | undefined => SIZE_IDS[SIZE_IDS.indexOf(size) + by];

/** The box this step aims at. Only the easiest and the hardest move it, when there is a size to move to. */
export function stepAim(p: Pick<Plan, "aim">, step: Step): Plan["aim"] {
  if (p.aim.on === "words" || (step !== 0 && step !== 4)) return p.aim;
  return { ...p.aim, size: resized(p.aim.size, step === 0 ? 1 : -1) ?? p.aim.size };
}

/** What to do on this step. */
export function stepWords(p: Pick<Plan, "aim">, step: Step): Told {
  const court = p.aim.on === "court";
  const golf = sportOf(p) === "golf";
  const serve = p.aim.on === "words" && /\bserve\b/i.test(p.aim.shot);
  const alone = golf || serve; // nobody feeds these
  if (step === 0 || step === 4) {
    const aim = stepAim(p, step);
    const moved = court && aim.on === "court" && p.aim.on === "court" && aim.size !== p.aim.size;
    if (moved && aim.on === "court") return { name: step === 0 ? "A bigger box" : "A smaller box", how: `The box is ${floorSize(floorFor(aim))} for this one, in the same corner. The same feed every time.` };
    if (step === 0) return golf ? { name: "A bigger target", how: "Make the target twice the size, and count those as in." } : { name: "An easier ball", how: serve ? "The same target, from closer in." : "The same target, with a slower, simpler feed." };
    return court ? { name: "A tougher ball", how: "The same target, with a quicker feed." } : { name: "A smaller target", how: "Aim for half the target, and only count those as in." };
  }
  if (step === 1) return { name: "The coach's target", how: alone ? "Exactly as in your first count." : "Exactly as in your first count: the same feed, from the same spot." };
  if (step === 2) return { name: "Move every ball", how: `The same target. ${golf ? "Step away after every ball, and set up again from a slightly different spot." : "Start each ball from a different spot."}` };
  return { name: "Mix in another shot", how: `The same target. Hit a different ${golf ? "club" : "shot"} in between every ball, and only count the ${shotWords(p)}.` };
}

/** The same, in the coach's own words while they're on the step those were written for. */
export function toldNow(p: Plan, now: Now): Told {
  const told = stepWords(p, now.step);
  return p.practice?.own && p.practice.step === now.step ? { ...told, how: p.practice.own } : told;
}

const share = (on: Now["on"]) => (on ? `${on.hit} of ${on.of}` : "");

/** Why, to the player, in a sentence. */
export function whyWords(p: Plan, { why, on }: Now): string {
  const coach = coachName(p);
  const got = share(on);
  const next = `Keep going on this one. ${coach[0].toUpperCase()}${coach.slice(1)} picks what comes next.`;
  const said: Record<Why, string> = {
    "first-low": `You got ${got} in your first count. This gives you more good ones to build on.`,
    "first-mid": `You got ${got} in your first count, so start with the same target.`,
    "first-high": `You got ${got} in your first count, so this one asks a bit more.`,
    coach: `${coach[0].toUpperCase()}${coach.slice(1)} picked this one for you.`,
    held: `${coach[0].toUpperCase()}${coach.slice(1)} picked this one for you.`,
    harder: `You got ${got} on the last one, so this one asks a bit more.`,
    easier: `You got ${got} on the last one. This gives you more good ones to build on.`,
    "ask-hard": `You got ${got}. ${next}`,
    "ask-done": `You got ${got} on the hardest one. ${next}`,
    "ask-steady": `You got ${got} on this one so far. ${next}`,
    "ask-swings": `You got ${got} on the last one. ${next}`,
  };
  return said[why];
}

/** The same to the coach. */
export function coachWhy(p: Plan, { why, on }: Now): string {
  const got = share(on);
  const said: Record<Why, string> = {
    "first-low": `Started easier: ${got} in the first count.`,
    "first-mid": `Started at your target: ${got} in the first count.`,
    "first-high": `Started past your target: ${got} in the first count.`,
    coach: "You put them here. Their counts move them on from now.",
    held: "You're keeping them here.",
    harder: `Moved on after ${got} on the step before.`,
    easier: `Moved back after ${got} on the step before.`,
    "ask-hard": `${got} on the easiest step. The fix or the drill may need to change.`,
    "ask-done": `${got} on the hardest step. They may be ready for the next fix.`,
    "ask-steady": `${got} on this step, with no clear move either way. Change something, or keep them here.`,
    "ask-swings": `They've moved back twice, the last time after ${got}. Pick the step you want them on.`,
  };
  return said[why];
}

/** One line for a list or a report: what they practise until the coach sees them next. Null when it never changes. */
export function practiceLine(p: Plan): string | null {
  const now = practiceNow(p);
  if (!now) return null;
  const { name, how } = toldNow(p, now);
  return `${now.step === AS_SET ? "" : `${name}. `}${how} Count 20, on two different days a week, and send ${coachName(p)} each number.`;
}

/** Coach to player: the step they've just been put on. */
export function stepMessage(p: Plan, url: string): string {
  const now = practiceNow(p);
  const told = now && toldNow(p, now);
  return `${p.player ? `Hi ${p.player}, ` : "Hi, "}here's your next ${shotWords(p)} practice${told ? `. ${told.name === "The coach's target" ? "" : `${told.name}: `}${told.how}` : "."} ${url}`;
}

/** The list the coach picks from. */
export const forCoach = (p: Plan, step: Step) => (step === AS_SET ? "Your target, same ball" : stepWords(p, step).name);

/** What a count has just changed, for the player, or null when the next practice is the same. */
export function nextUp(was: Plan, is: Plan): string | null {
  const [a, b] = [practiceNow(was), practiceNow(is)];
  if (!b || (a && a.step === b.step && a.why === b.why)) return null;
  return b.why.startsWith("ask") ? whyWords(is, b) : `Next time: ${toldNow(is, b).name.toLowerCase()}. ${whyWords(is, b)}`;
}
