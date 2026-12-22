// Counting a set by hand: a partner taps In or Out for each ball, and when the set is full the page puts its hit rate
// next to the last set at the same target. Nothing here is measured by Ghost: every number is COUNTED BY HAND by
// whoever is tapping, and it stays in this browser. No React, so tally.test.ts can run it.

import { PACE_IDS, type PaceId } from "./pace";
import { SHOT_IDS, drawnBox, drawnFloor, partsOf, type ShotId, type Target } from "./target";

export const TALLY_KEY = "ghost.tally.v1";
/** Balls in a set. The luck test below needs a decent number, so the biggest is the one a new player gets. */
export const GOALS = [10, 20, 40] as const;
export type Goal = (typeof GOALS)[number];
export const START_GOAL: Goal = 40;
/** The oldest sets are dropped past this many. */
export const KEEP = 200;

export type Round = {
  /** When its first ball was tapped, ms since 1970. */
  at: number;
  /** What was aimed at: two sets are only compared when this is the same (targetKey). */
  target: string;
  shot?: ShotId;
  pace?: PaceId;
  goal: Goal;
  /** One letter a ball, in order: "i" in, "o" out. */
  marks: string;
  /** Finished: full, or the player stopped it. */
  done: boolean;
};
export type Tally = { goal: Goal; rounds: Round[] };
export const EMPTY_TALLY: Tally = { goal: START_GOAL, rounds: [] };

/** The shot, the pace and the box or boxes that count, so a moved or resized target starts its own comparison. */
export function targetKey(t: Target, hand: "right" | "left"): string {
  const parts = partsOf(t).map((p) => {
    const d = p === "wall" ? drawnBox(t) : t.floor && drawnFloor(t.floor);
    return d ? `${p}:${Object.values(d).map((v) => v.toFixed(2)).join(",")}` : p;
  });
  return [t.shot ?? "", t.pace ?? "", hand, ...parts].join("|");
}

export const inOf = (r: Pick<Round, "marks">) => r.marks.split("i").length - 1;
export const percent = (r: Pick<Round, "marks">) => Math.round((100 * inOf(r)) / Math.max(1, r.marks.length));

/** The set being counted at this target, if one was left unfinished (a locked phone or a reload loses nothing). */
export function openRound(t: Tally, target: string): Round | undefined {
  return t.rounds.find((r) => !r.done && r.target === target);
}

const put = (t: Tally, r: Round): Tally => ({ ...t, rounds: [...t.rounds.filter((o) => o !== r && o.at !== r.at), r].slice(-KEEP) });

/** One ball. It starts a set when none is open, and closes the set when it is full. */
export function mark(t: Tally, target: Target, hand: "right" | "left", hit: boolean, now: number): Tally {
  const key = targetKey(target, hand);
  const r = openRound(t, key) ?? { at: now, target: key, shot: target.shot, pace: target.pace, goal: t.goal, marks: "", done: false };
  const marks = r.marks + (hit ? "i" : "o");
  return put(t, { ...r, marks, done: marks.length >= r.goal });
}

const change = (t: Tally, at: number, by: (r: Round) => Round): Tally => ({ ...t, rounds: t.rounds.map((r) => (r.at === at ? by(r) : r)).filter((r) => r.marks) });
/** Takes the last ball back, which opens a full set again. */
export const undo = (t: Tally, at: number): Tally => change(t, at, (r) => ({ ...r, marks: r.marks.slice(0, -1), done: false }));
/** Stops a set early: its rate is over the balls that were hit. */
export const finish = (t: Tally, at: number): Tally => change(t, at, (r) => ({ ...r, done: true }));

/** The last finished set at the same target before this one. */
export function before(t: Tally, r: Round): Round | undefined {
  return t.rounds.filter((o) => o.done && o.target === r.target && o.at < r.at).sort((a, b) => b.at - a.at)[0];
}

export type Change = "first" | "up" | "down" | "luck";
/** Did the hit rate change by more than luck? A two-sided 5% test on the two rates (Fisher's exact test). */
export function changeOf(now: Round, last: Round | undefined): Change {
  if (!last) return "first";
  const [a, n, b, m] = [inOf(now), now.marks.length, inOf(last), last.marks.length];
  if (fisher(a, n, b, m) >= 0.05) return "luck";
  return a / n > b / m ? "up" : "down";
}

/** The chance of a split at least this uneven when both sets really have the same hit rate. */
export function fisher(a: number, n: number, b: number, m: number): number {
  const logC = (N: number, k: number) => {
    let s = 0;
    for (let i = 1; i <= k; i++) s += Math.log((N - k + i) / i);
    return s;
  };
  const k = a + b;
  const p = (x: number) => Math.exp(logC(n, x) + logC(m, k - x) - logC(n + m, k));
  const seen = p(a);
  let total = 0;
  for (let x = Math.max(0, k - m); x <= Math.min(n, k); x++) if (p(x) <= seen * (1 + 1e-9)) total += p(x);
  return Math.min(1, total);
}

export const CHANGE_WORDS: Record<Change, string> = {
  first: "That's your first set at this target. Do it again to see if it moves.",
  up: "Better than last time, by more than luck usually gives.",
  down: "Lower than last time, by more than luck usually gives.",
  luck: "Too close to call. A gap this size is often just luck, so do another set.",
};

/** What this browser remembers, with anything that can't be read left out. */
export function parseTally(raw: string | null): Tally {
  let v: unknown;
  try {
    v = JSON.parse(raw ?? "null");
  } catch {
    return EMPTY_TALLY;
  }
  if (!v || typeof v !== "object") return EMPTY_TALLY;
  const o = v as { goal?: unknown; rounds?: unknown };
  const goalOf = (g: unknown): Goal => GOALS.find((x) => x === g) ?? START_GOAL;
  const rounds = (Array.isArray(o.rounds) ? o.rounds : []).flatMap((x: unknown): Round[] => {
    const r = (x ?? {}) as Record<string, unknown>;
    if (typeof r.at !== "number" || !Number.isFinite(r.at) || typeof r.target !== "string") return [];
    if (typeof r.marks !== "string" || !/^[io]{1,40}$/.test(r.marks)) return [];
    const goal = goalOf(r.goal);
    return [
      {
        at: r.at,
        target: r.target,
        shot: SHOT_IDS.find((s) => s === r.shot),
        pace: PACE_IDS.find((p) => p === r.pace),
        goal,
        marks: r.marks.slice(0, goal),
        done: r.done === true || r.marks.length >= goal,
      },
    ];
  });
  return { goal: goalOf(o.goal), rounds: rounds.slice(-KEEP) };
}
