// One session, moment by moment: get ready, a set of calls, a rest, and so on to the end. It is told how much time has
// passed and answers with where things are and what to say, so the tests can play a whole session in no time at all.
// It can't see the player. It knows what was called, and nothing about what was reached.

import { spotOf, type SpotId } from "./courts";
import { LIMITS, callWords, workOf, type Drill } from "./drill";

export type Reached = "all" | "most" | "few";
/** One set as it went: how many calls were made, at what pace, and what the player said about it. */
export type SetLog = { calls: number; of: number; pace: number; reached: Reached | null };
export type Phase = "ready" | "work" | "rest" | "done";
export type Run = {
  drill: Drill;
  /** Seconds the player has added to each call. Never less than 0: a player can ease a drill, not speed it up. */
  ease: number;
  phase: Phase;
  /** Milliseconds into this phase. */
  at: number;
  paused: boolean;
  /** From 0. In a rest it is the set just done. */
  set: number;
  /** This set's calls, how many have been made, and how many were made before a pause in the middle of it. */
  order: SpotId[];
  /** How late each call comes, from 0 to 1 of the most it may be. All 0 in a set order. */
  late: number[];
  made: number;
  from: number;
  log: SetLog[];
  /** The player stopped before the end. */
  stopped: boolean;
};
export type Sound = { tone: "tick" | "there" | "cue" | "plain"; words?: string };
export type Rng = () => number;

export const READY_MS = 10_000;
/** After a pause there's a shorter wait, long enough to walk back. */
export const AGAIN_MS = 5_000;
/** A gap this long means the phone slept or the page was hidden. The player has lost their place, so it pauses. */
export const LOST_MS = 1500;
export const MOST_EASE = 4;
/** Called at random, a call comes up to this much late, so nobody can move to the beat. The set is no longer for it. */
export const MOST_LATE_MS = 500;

export const paceOf = (r: Pick<Run, "drill" | "ease">) => Math.min(LIMITS.pace[1], r.drill.pace + r.ease);

const latesFor = (d: Drill, rng: Rng = Math.random) => Array.from({ length: d.calls }, (_, i) => (d.order === "set" || i === 0 ? 0 : rng()));
/** When a call is due, in milliseconds into the work. The first one after a wait is on time. */
const dueMs = (r: Run, i: number) => (i - r.from) * paceOf(r) * 1000 + (i === r.from ? 0 : r.late[i] * Math.min(MOST_LATE_MS, paceOf(r) * 100));

/** The calls of one set. At random, every position comes up within two of the rest, and hardly ever twice running. */
export function callsFor(d: Drill, rng: Rng = Math.random): SpotId[] {
  if (d.order === "set") return Array.from({ length: d.calls }, (_, i) => d.spots[i % d.spots.length]);
  if (d.order === "rally") return rallyFor(d, rng);
  const seen = new Map(d.spots.map((s) => [s, 0]));
  const out: SpotId[] = [];
  while (out.length < d.calls) {
    const least = Math.min(...seen.values());
    const may = d.spots.filter((s) => seen.get(s)! <= least + 1);
    // Now and then the same corner comes twice, as it does in a match, so the player can't lean the other way.
    const last = out.at(-1);
    const weight = (s: SpotId) => (s === last ? 0.25 : 1) * (seen.get(s) === least ? 2 : 1);
    let pick = rng() * may.reduce((n, s) => n + weight(s), 0);
    const next = may.find((s) => (pick -= weight(s)) < 0) ?? may[may.length - 1];
    seen.set(next, seen.get(next)! + 1);
    out.push(next);
  }
  return out;
}

/** As often as a rally goes to each, and never far past that, so a short set isn't all one corner. */
function rallyFor(d: Drill, rng: Rng): SpotId[] {
  const share = (s: SpotId) => spotOf(d.sport, s).share!;
  const sum = d.spots.reduce((n, s) => n + share(s), 0);
  const out: SpotId[] = [];
  while (out.length < d.calls) {
    const may = d.spots.filter((s) => out.filter((o) => o === s).length < (share(s) / sum) * (out.length + 1) + 1);
    let pick = rng() * may.reduce((n, s) => n + share(s), 0);
    out.push(may.find((s) => (pick -= share(s)) < 0) ?? may[may.length - 1]);
  }
  return out;
}

export function begin(drill: Drill, rng?: Rng): { run: Run; sounds: Sound[] } {
  const run: Run = { drill, ease: 0, phase: "ready", at: 0, paused: false, set: 0, order: callsFor(drill, rng), late: latesFor(drill, rng), made: 0, from: 0, log: [], stopped: false };
  return { run, sounds: [{ tone: "plain", words: `Get ready. ${drill.sets === 1 ? "One set" : `${drill.sets} sets`} of ${drill.calls}.` }] };
}

const lengthMs = (r: Run): number => (r.phase === "ready" ? (r.from ? AGAIN_MS : READY_MS) : r.phase === "rest" ? r.drill.rest * 1000 : r.phase === "work" ? (r.order.length - r.from) * paceOf(r) * 1000 : 0);
/** Milliseconds left of this phase. */
export const leftMs = (r: Run) => Math.max(0, lengthMs(r) - r.at);
/** The call on the screen: where the player should be going. */
export const nowAt = (r: Run): SpotId | null => (r.phase === "work" && r.made > r.from ? r.order[r.made - 1] : null);

const crossed = (was: number, now: number, at: number) => was < at && now >= at;
const logOf = (r: Run): SetLog => ({ calls: r.made, of: r.order.length, pace: paceOf(r), reached: null });

/** Time passing. */
export function tick(r: Run, ms: number, rng?: Rng): { run: Run; sounds: Sound[] } {
  if (r.paused || r.phase === "done" || ms <= 0) return { run: r, sounds: [] };
  if (ms > LOST_MS) return pause(r);
  const [was, now, long] = [r.at, r.at + ms, lengthMs(r)];
  const sounds: Sound[] = [];
  if (r.phase === "work") {
    let made = r.made;
    // The tick is the other player's hit, to split step on. The words follow it by about the time it takes to land.
    while (made < r.order.length && now >= dueMs(r, made)) {
      sounds.push({ tone: "tick", words: `${callWords(r.drill, r.order[made])}${made === r.order.length - 1 ? ". Last one." : ""}` });
      made += 1;
    }
    const next = { ...r, at: now, made };
    if (now < long) return { run: next, sounds };
    const done = endSet(next);
    return { run: done.run, sounds: [...sounds, ...done.sounds] };
  }
  // The last three seconds of any wait are counted in.
  for (const s of [3, 2, 1]) if (crossed(was, now, long - s * 1000)) sounds.push({ tone: "plain" });
  if (r.phase === "rest" && r.drill.rest > 20 && crossed(was, now, long - 10_000)) sounds.push({ tone: "plain", words: "Ten seconds." });
  if (now < long) return { run: { ...r, at: now }, sounds };
  if (r.phase === "rest") return { run: { ...r, phase: "work", at: 0, set: r.set + 1, order: callsFor(r.drill, rng), late: latesFor(r.drill, rng), made: 0, from: 0 }, sounds };
  return { run: { ...r, phase: "work", at: 0 }, sounds };
}

/** The set is over: a rest, or the end. */
function endSet(r: Run): { run: Run; sounds: Sound[] } {
  const log = [...r.log, logOf(r)];
  if (r.set + 1 >= r.drill.sets) return { run: { ...r, log, phase: "done", at: 0, paused: false }, sounds: [{ tone: "there", words: "That's it. Keep walking for a minute." }] };
  return { run: { ...r, log, phase: "rest", at: 0, paused: false }, sounds: [{ tone: "cue", words: `Rest. ${r.drill.rest} seconds.` }] };
}
/** The player has had enough of this set. */
export const cutSet = (r: Run) => (r.phase === "work" || (r.phase === "ready" && r.from > 0) ? endSet(r) : { run: r, sounds: [] });

export function pause(r: Run): { run: Run; sounds: Sound[] } {
  if (r.paused || r.phase === "done") return { run: r, sounds: [] };
  return { run: { ...r, paused: true }, sounds: [{ tone: "cue", words: "Paused." }] };
}
/** Carrying on in the middle of a set counts the player back in, then makes the calls still to come. */
export function resume(r: Run): { run: Run; sounds: Sound[] } {
  if (!r.paused) return { run: r, sounds: [] };
  const run = { ...r, paused: false };
  if (r.phase !== "work") return { run, sounds: [{ tone: "plain" }] };
  if (r.made >= r.order.length) return endSet(run);
  return { run: { ...run, phase: "ready", at: 0, from: r.made }, sounds: [{ tone: "plain", words: "Get ready." }] };
}
/** Stop, at any moment. What was called so far is kept. */
export function stop(r: Run): Run {
  if (r.phase === "done") return r;
  const mid = r.made > 0 && r.phase !== "rest";
  return { ...r, phase: "done", at: 0, paused: false, stopped: true, log: mid ? [...r.log, logOf(r)] : r.log };
}

/** A slower or a quicker call from here on, and never quicker than the coach set. Not in the middle of a set. */
export function easeBy(r: Run, by: number): Run {
  if (r.phase === "work" || r.phase === "done") return r;
  return { ...r, ease: Math.min(LIMITS.pace[1] - r.drill.pace, MOST_EASE, Math.max(0, r.ease + by)) };
}
export const sayReached = (r: Run, set: number, reached: Reached): Run => ({ ...r, log: r.log.map((s, i) => (i === set ? { ...s, reached } : s)) });

export const madeIn = (log: readonly SetLog[]) => log.reduce((n, s) => n + s.calls, 0);
/** Seconds of moving, from the calls made. */
export const movedFor = (log: readonly SetLog[]) => log.reduce((n, s) => n + workOf(s), 0);
