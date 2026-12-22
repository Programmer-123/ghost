// Tapping a match in, one tap at a time: what the screen asks for next, what each tap does to the match, and how one is
// taken back. A point takes up to three taps, and the match itself only hears about the second (match.ts), so what comes
// before and after it is kept here. No React, so match-tap.test.ts can run it.

import { MOST_POINTS, addPoint, detail, scoreOf, swapServer, tidy, undo, type End, type Match, type Point } from "./match";

/**
 * Part way through a point: in the match `id`, with `n` points counted.
 * - `end`: the serve is in, and the page is waiting to be told how the point ended.
 * - `more`: the point is counted, and one more tap would say which shot it was.
 */
export type Step = { id: string; n: number } & ({ on: "end"; second?: true; /** When the serve was tapped, ms since 1970. */ since?: number; /** How long the point took, when its ending has been taken back. */ secs?: number } | { on: "more" });
export type Tapping = { m: Match; step: Step | null };

/** What the screen asks. The middle four are the one more tap: which shot missed and where it went, which shot won it,
 *  which side the return was, and how the other player's winner got through. `over` = there is nothing left to tap. */
export type Ask = "serve" | "end" | "miss" | "winner" | "return" | "why" | "over";
export type More = Pick<Point, "stroke" | "where" | "why">;

/** What one more tap would add to this point, or null when it says all it can. */
export function moreFor(p: Pick<Point, "won" | "end">): Exclude<Ask, "serve" | "end" | "over"> | null {
  if (p.end === "miss" && !p.won) return "miss";
  if (p.end === "winner") return p.won ? "winner" : "why";
  if (p.end === "serve" && !p.won) return "return";
  return null;
}

/** The step, when it is this match's and nothing has been counted or taken out since. */
const live = ({ m, step }: Tapping): Step | null => (step && step.id === m.id && step.n === m.points.length ? step : null);
const at = (m: Match) => ({ id: m.id, n: m.points.length });

export function askOf(t: Tapping): Ask {
  const step = live(t), last = t.m.points.at(-1);
  if (step?.on === "more") {
    const more = last && moreFor(last);
    if (more) return more;
  }
  if (t.m.points.length >= MOST_POINTS || scoreOf(t.m).over) return "over";
  return step?.on === "end" ? "end" : "serve";
}

// ---- the taps -----------------------------------------------------------------------------------------------------

export const serveIn = ({ m }: Tapping, second: boolean, now: number): Tapping => ({ m, step: { ...at(m), on: "end", ...(second ? { second: true as const } : {}), since: now } });
export const doubleFault = ({ m }: Tapping): Tapping => ({ m: addPoint(m, { won: false, end: "double" }), step: null });

/** Longer than this between two taps and somebody was called away, so the time says nothing about the point, seconds. */
const TOO_LONG = 180;
export function endPoint(t: Tapping, won: boolean, end: Extract<End, "serve" | "winner" | "miss">, now: number): Tapping {
  const step = live(t), was = step?.on === "end" ? step : null;
  const took = was?.secs ?? (was?.since === undefined ? 0 : Math.max(1, (now - was.since) / 1000));
  const m = addPoint(t.m, { won, end, second: was?.second, ...(took && took <= TOO_LONG ? { secs: took } : {}) });
  return { m, step: moreFor(m.points.at(-1)!) ? { ...at(m), on: "more" } : null };
}
/** Which shot it was. The point is already counted, so nothing (Skip, or a clean ace) is an answer too. */
export const sayMore = ({ m }: Tapping, more: More = {}): Tapping => ({ m: detail(m, more), step: null });
/** A point nobody saw the end of: only who won it. */
export function unseen(t: Tapping, won: boolean): Tapping {
  const step = live(t);
  return { m: addPoint(t.m, { won, end: "unseen", second: step?.on === "end" ? step.second : undefined }), step: null };
}
/** The other one is serving. Said twice, it is as if it had never been said. */
export function otherServes({ m, step }: Tapping): Tapping {
  const next = swapServer(m), plain = unturned(m);
  return { m: scoreOf(next).server === scoreOf(plain).server ? plain : next, step };
}
function unturned(m: Match): Match {
  const next = { ...m };
  delete next.turn;
  return next;
}

/** One tap taken back, whatever it was: the serve, the ending, which shot it was, or who was serving. */
export function back(t: Tapping): Tapping {
  const { m } = t, step = live(t), last = m.points.at(-1);
  if (step?.on === "end") return { m, step: null };
  if (!step && m.turn) return { m: unturned(m), step: null };
  if (!last) return { m, step: null };
  if (!step && moreFor(last)) return { m: detail(m, { stroke: undefined, where: undefined, why: undefined }), step: { ...at(m), on: "more" } };
  // Whoever really served the point still does, when that had been put right just before it.
  const before = undo(m), next = scoreOf(before).server === last.by ? before : { ...before, turn: last.by };
  if (last.end === "double" || last.end === "unseen") return { m: next, step: null };
  return { m: next, step: { ...at(next), on: "end", ...(last.second ? { second: true as const } : {}), ...(last.secs ? { secs: last.secs } : {}) } };
}
export const canGoBack = (t: Tapping) => t.m.points.length > 0 || Boolean(live(t)) || Boolean(t.m.turn);

// ---- putting an earlier point right -------------------------------------------------------------------------------

/** One point told again. What came after it stays as it was tapped. */
export const putRight = (m: Match, i: number, p: Omit<Point, "secs">): Match => ({ ...m, points: m.points.map((was, j) => (j === i ? tidy({ ...p, secs: was.secs }) : was)) });
/** One that was never played, a let most often. */
export const takeOut = (m: Match, i: number): Match => ({ ...m, points: m.points.filter((_, j) => j !== i) });

// ---- what this browser keeps --------------------------------------------------------------------------------------

/** The point being tapped now, so a phone that locks half way through one opens where it was. One is enough: nobody taps
 *  two matches at once. */
export const STEP_KEY = "ghost.game.step.v1";
export function parseStep(raw: string | null): Step | null {
  try {
    const o = JSON.parse(raw ?? "") as Record<string, unknown> | null;
    const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : undefined);
    const n = num(o?.n);
    if (!o || typeof o.id !== "string" || n === undefined) return null;
    if (o.on === "more") return { id: o.id, n, on: "more" };
    if (o.on !== "end") return null;
    const since = num(o.since), secs = num(o.secs);
    return { id: o.id, n, on: "end", ...(o.second === true ? { second: true as const } : {}), ...(since === undefined ? {} : { since }), ...(secs === undefined ? {} : { secs }) };
  } catch {
    return null;
  }
}
