// One practice, swing by swing: what to listen to, when to speak and what to say. It never sees a picture. No React and
// no browser calls, so live.test.ts can run it.
//
// Three parts. The player's first swings are quiet, and they set the goal: nobody is held to a number from a book or
// from another player. Then the cues, seldom. Then the last swings are quiet again, because a player who can only do
// it while the phone is talking hasn't learned it. Why it speaks as seldom as it does is in the README.

import { chanceOf, CHANCE } from "../swing/compare";
import { median, metric, type Why } from "../swing/measure";
import type { Setup } from "./setup";

/** Readable swings that make a quiet part, and the most swings it takes trying to get them. `least` = the body check's FEWEST. */
export const QUIET = { want: 8, most: 16, least: 6 } as const;
/** Swings with cues. */
export const WITH_CUES = 24;
/**
 * Swings between one check and the next. It starts at the first, moves on a step each time the swing is there, and
 * back a step each time it isn't. CHOSEN, not proven: studies don't agree on a best number (README).
 */
export const GAPS = [5, 8, 12] as const;
/** This many checks missed in a row and the cue isn't working today, so it stops nagging. */
export const GIVE_UP = 4;
/** A clip-to-clip steady player is judged on the middle of 3 swings, one who varies more on 5. */
const STEADY_SD = 6;

export type Phase = "first" | "practice" | "last" | "done";
export type Reading = { value: number } | { why: Why | "lost" };
export type Say =
  | { say: "read" } // a tick: that swing was seen
  | { say: "there" }
  | { say: "cue" }
  | { say: "practice" } // the first quiet part is over
  | { say: "last"; stopped: boolean } // the cues are over; `stopped` = early, because they weren't working
  | { say: "wait" } // asked, but too few swings to answer from
  | { say: "unseen"; why: Why | "lost" }
  | { say: "done" };

export type Goal = { from: number; sd: number; step: number; line: number; of: number };
export type Result = { first: number[]; last: number[]; before: number | null; after: number | null; by: number | null; real: boolean };

const sdOf = (xs: readonly number[]) => {
  const m = xs.reduce((a, b) => a + b, 0) / xs.length;
  return Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(1, xs.length - 1));
};

/**
 * Where "there" starts. At least the smallest change the tracker can be trusted on (its floor), and further for a
 * player whose own swings vary, so that one who has changed nothing is told "there" at most about one time in ten.
 */
export function goalFrom(first: readonly number[], { what, way }: Pick<Setup, "what" | "way">): Goal {
  const from = median(first), sd = sdOf(first), of = sd <= STEADY_SD ? 3 : 5;
  // 1.25: a middle wanders that much more than an average does. 1.28: one time in ten.
  const step = Math.max(metric(what).floor, 1.28 * 1.25 * sd * Math.sqrt(1 / of + 1 / first.length));
  return { from, sd, step, line: from + (way === "more" ? step : -step), of };
}

type Kept = { way: -1 | 1; got: Reading };

export class Session {
  phase: Phase = "first";
  goal: Goal | null = null;
  /** Checks made and how many were there, for the end. */
  checks: boolean[] = [];
  private quiet: Kept[] = [];
  private firstValues: number[] = [];
  private lastValues: number[] = [];
  /** Which way across the picture this stroke goes. Settled by the first part; a ball picked up the other way isn't a swing. */
  private main: -1 | 1 | null = null;
  private since: number[] = [];
  private recent: Reading[] = [];
  private swings = 0;
  private wait = 0;
  private gap = 0;
  private missed = 0;

  constructor(readonly setup: Setup) {}

  /** How far through this part, for the screen. */
  get progress(): { done: number; of: number } {
    if (this.phase === "practice") return { done: Math.min(this.swings, WITH_CUES), of: WITH_CUES };
    return { done: this.phase === "done" ? QUIET.want : Math.min(QUIET.want, this.readable().length), of: QUIET.want };
  }

  /** One swing. Returns what to say, most important first; usually nothing but the tick. */
  swing(way: -1 | 1, got: Reading): Say[] {
    if (this.phase === "done" || (this.main !== null && way !== this.main)) return [];
    const heard: Say[] = "value" in got ? [{ say: "read" }] : [];
    if (this.phase === "practice") return [...this.practise(got), ...heard];
    this.quiet.push({ way, got });
    const values = this.readable(), tries = this.quiet.length;
    if (values.length >= QUIET.want || (tries >= QUIET.most && values.length >= QUIET.least)) return [...this.endQuiet(values), ...heard];
    const blind = this.blind(got);
    if (tries >= QUIET.most * 1.5) {
      if (this.phase === "last") return this.endQuiet(values);
      this.quiet = []; // nothing to set a goal from, so begin again once they've moved the phone
    }
    return blind ? [blind] : heard;
  }

  /** The player put their other hand up to ask how the last few were. */
  ask(): Say | null {
    if (this.phase !== "practice" || !this.goal) return null;
    if (this.since.length < this.goal.of) return { say: "wait" };
    return this.check();
  }

  /** Finish the cues now and go to the last quiet part. */
  skip(): Say | null {
    if (this.phase !== "practice") return null;
    return this.toLast(false);
  }

  /** The phone was moved: a new picture can't be held against the old one, so the first part starts over. */
  restart() {
    Object.assign(this, { phase: "first", goal: null, checks: [], quiet: [], firstValues: [], lastValues: [], main: null, since: [], recent: [], swings: 0, wait: 0, gap: 0, missed: 0 });
  }

  result(): Result {
    const a = this.firstValues, b = this.lastValues, floor = metric(this.setup.what).floor;
    const before = a.length ? median(a) : null, after = b.length ? median(b) : null, by = before !== null && after !== null ? after - before : null;
    const enough = a.length >= QUIET.least && b.length >= QUIET.least;
    return { first: a, last: b, before, after, by, real: by !== null && enough && Math.abs(by) >= floor && chanceOf(a, b) < CHANCE };
  }

  private readable(): number[] {
    const right = this.quiet.filter((q) => q.way > 0).length, way = this.main ?? (right * 2 >= this.quiet.length ? 1 : -1);
    return this.quiet.flatMap((q) => (q.way === way && "value" in q.got ? [q.got.value] : []));
  }

  private endQuiet(values: number[]): Say[] {
    if (this.phase === "last") {
      this.lastValues = values;
      this.phase = "done";
      return [{ say: "done" }];
    }
    this.main = this.quiet.filter((q) => q.way > 0).length * 2 >= this.quiet.length ? 1 : -1;
    this.firstValues = values;
    this.goal = goalFrom(values, this.setup);
    this.phase = "practice";
    this.quiet = [];
    this.recent = [];
    return [{ say: "practice" }];
  }

  private practise(got: Reading): Say[] {
    this.swings += 1;
    this.wait += 1;
    if ("value" in got) this.since.push(got.value);
    const blind = this.blind(got), ready = this.wait >= GAPS[this.gap] && this.since.length >= this.goal!.of;
    if (this.swings >= WITH_CUES) return [this.toLast(false)];
    if (ready) {
      const said = this.check();
      return this.missed >= GIVE_UP ? [this.toLast(true)] : [said];
    }
    return blind ? [blind] : [];
  }

  /** The middle of the last few swings since it last spoke, never one swing: one can be 5 to 10 degrees out. */
  private check(): Say {
    const { of, line } = this.goal!, now = median(this.since.slice(-of)), there = this.setup.way === "more" ? now >= line : now <= line;
    this.checks.push(there);
    this.gap = Math.max(0, Math.min(GAPS.length - 1, this.gap + (there ? 1 : -1)));
    this.missed = there ? 0 : this.missed + 1;
    this.since = [];
    this.wait = 0;
    return { say: there ? "there" : "cue" };
  }

  private toLast(stopped: boolean): Say {
    this.phase = "last";
    this.quiet = [];
    this.recent = [];
    return { say: "last", stopped };
  }

  /** Most of the last six swings couldn't be read: say why, once, rather than go quiet on them. */
  private blind(got: Reading): Say | null {
    this.recent = [...this.recent, got].slice(-6);
    const whys = this.recent.flatMap((r) => ("why" in r ? [r.why] : []));
    if (this.recent.length < 6 || whys.length < 5) return null;
    this.recent = [];
    const count = (w: string) => whys.filter((x) => x === w).length;
    return { say: "unseen", why: [...whys].sort((a, b) => count(b) - count(a))[0] };
  }
}
