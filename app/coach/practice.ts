// What a player practises between lessons. The coach's one fix is met at one of five steps, from an easier target to a
// harder one, and the player's own practice counts pick the step: easier, harder, more varied, or back to the coach.
// The coach decides what is wrong and can set, hold or reword any step. The first count and the re-tests never move:
// they are always the coach's target, so they can always be compared.
//
// The rule's numbers are OURS. No study gives a success rate that teaches best, and nobody has tested this ladder on
// players, so the page never says it works. README.md, "Practice that changes", has the evidence and the odds.
// No React and nothing imported but types, so practice.test.ts can run it and plan.ts can use it.

import type { Count, Plan } from "./plan";

/** Easier than the coach's target, the coach's target, a new spot each ball, another shot in between, harder. */
export const STEPS = [0, 1, 2, 3, 4] as const;
export type Step = (typeof STEPS)[number];
/** The coach's own target with the same ball each time: how the first count and the re-tests are always done. */
export const AS_SET: Step = 1;

export type Practice = {
  /** When the coach last set it. Only counts after this move the player on. */
  at: number;
  /** The step the coach put them on, or null to start from the first count. */
  step: Step | null;
  /** Stay on that step, whatever the counts say. */
  hold?: true;
  /** The coach's own words for that step. */
  own?: string;
};

/** This share in, or more, and the next practice is harder; this share or less, and it's easier. */
export const HIGH = 0.7;
export const LOW = 0.35;
/** Balls a move is judged on, from at least this many days: one day can be a good or a bad one. */
export const ENOUGH_BALLS = 30;
export const ENOUGH_DAYS = 2;
/** One full count this far to either side moves them on by itself: at most this many out, or in, of every 20. */
export const LOPSIDED = 2;
/** A count shorter than this says nothing. */
export const FEWEST_BALLS = 10;
/** This many counts on one step with no move, and the coach takes a look. */
export const STEADY = 4;

/** Why a player is where they are. */
export type Why =
  /** Where the first count, or the coach, put them. */
  | "first-low" | "first-mid" | "first-high" | "coach" | "held"
  /** What their counts did last. */
  | "harder" | "easier"
  /** Back to the coach: too hard at the easiest step, everything in at the hardest, no move in a while, up and down. */
  | "ask-hard" | "ask-done" | "ask-steady" | "ask-swings";

export type Now = {
  step: Step; why: Why;
  /** The balls that last moved them, or that sent them back to the coach. */
  on: { hit: number; of: number } | null;
};

const sum = (counts: readonly Count[]) => ({ hit: counts.reduce((n, c) => n + c.hit, 0), of: counts.reduce((n, c) => n + c.of, 0) });
const dayOf = (c: Count) => new Date(c.at).toDateString();

/** The newest counts that are enough to judge by, or null when there aren't enough yet. */
function judged(counts: readonly Count[]): Count[] | null {
  const last = counts.at(-1);
  if (last && last.of >= 20 && (last.hit <= LOPSIDED || last.of - last.hit <= LOPSIDED)) return [last];
  for (let i = counts.length - 1; i >= 0; i--) {
    const some = counts.slice(i);
    if (sum(some).of >= ENOUGH_BALLS && new Set(some.map(dayOf)).size >= ENOUGH_DAYS) return some;
  }
  return null;
}

/** Which way these balls point. */
const points = ({ hit, of }: { hit: number; of: number }): 1 | 0 | -1 => (hit >= HIGH * of ? 1 : hit <= LOW * of ? -1 : 0);

/** The step a player is on now, worked out afresh from their counts each time, or null when their practice is always
 *  the same. It needs a fix to practise and a first count to start from. */
export function practiceNow(p: Plan): Now | null {
  const set = p.practice;
  const counts = p.counts.filter((c) => !c.other).sort((a, b) => a.at - b.at);
  const [one, ...rest] = counts.filter((c) => c.kind === "first");
  const first = one && sum([one, ...rest.filter((c) => c.add)]); // every set of it
  if (!set || !p.cue || p.ended || !first) return null;
  if (set.hold && set.step !== null) return { step: set.step, why: "held", on: null };

  const start = points(first);
  let now: Now = set.step !== null
    ? { step: set.step, why: "coach", on: null }
    : start > 0 ? { step: 2, why: "first-high", on: first } : start < 0 ? { step: 0, why: "first-low", on: first } : { step: AS_SET, why: "first-mid", on: first };
  let here: Count[] = [];
  let backs = 0;
  for (const c of counts) {
    // Only counts made on this step say anything about it. One sent from an older link may have been made on another.
    if (c.kind !== "practice" || c.at <= set.at || c.of < FEWEST_BALLS || stepOf(c) !== now.step) continue;
    here.push(c);
    const some = judged(here);
    const way = some ? points(sum(some)) : 0;
    const on = some && sum(some);
    if (way > 0) {
      if (now.step === 4) return { step: 4, why: "ask-done", on };
      now = { step: (now.step + 1) as Step, why: "harder", on };
      here = [];
    } else if (way < 0) {
      if (now.step === 0) return { step: 0, why: "ask-hard", on };
      now = { step: (now.step - 1) as Step, why: "easier", on };
      here = [];
      if (++backs >= 2) return { ...now, why: "ask-swings" };
    } else if (here.length >= STEADY) return { step: now.step, why: "ask-steady", on: sum(here) };
  }
  return now;
}

/** The step a count was made on. One from before there were steps was made as the coach set it. */
export const stepOf = (c: Count): Step => c.step ?? AS_SET;
/** Made at the coach's own target with the same ball each time, so it can sit beside the first count. */
export const asSet = (c: Count) => stepOf(c) === AS_SET;

/** The player's counts have run out of moves, and the coach decides what's next. */
export const asksCoach = (p: Plan) => Boolean(practiceNow(p)?.why.startsWith("ask"));

/** The coach puts a player on a step. */
export const setStep = (p: Plan, at: number, step: Step, more: { hold?: boolean; own?: string } = {}): Plan => ({
  ...p, practice: { at, step, ...(more.hold ? { hold: true as const } : {}), ...(more.own ? { own: more.own } : {}) },
});

/** A plan the coach has changed: with a new cue, the counts made on the old one stop deciding. */
export function reworded(was: Plan, next: Plan, at: number): Plan {
  const step = practiceNow(was)?.step;
  if (!next.practice || !was.practice || was.cue === next.cue || step === undefined) return next;
  return { ...next, practice: { at, step, ...(next.practice.hold ? { hold: true as const } : {}) } };
}
