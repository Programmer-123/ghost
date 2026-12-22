// A ghosting drill: which positions the phone calls, in what order, how fast and for how long. The whole drill travels in
// a link, after the "#", so it never reaches a server. No React, so ghosting.test.ts can run it.

import { SPORTS, isSport, knowsRallies, namesOf, spotOf, type SpotId, type Sport } from "./courts";

/** At random evenly, at random as often as a rally goes there, or always the same. */
export type Order = "called" | "rally" | "set";
export type Drill = {
  sport: Sport;
  name: string;
  /** Called at random: the positions in play. In a set order: the order itself, where a position can come back. */
  spots: SpotId[];
  order: Order;
  /** Seconds from one call to the next: there and back. */
  pace: number;
  calls: number;
  sets: number;
  /** Seconds between sets. */
  rest: number;
  /** What the phone says for each side. */
  say: "sides" | "strokes";
  hand: "right" | "left";
  /** A shot to play there, said after the position. */
  shots: Partial<Record<SpotId, string>>;
  cue: string;
  from: string;
};

/** Ours, not from a study: README.md says why. */
export const LIMITS = { pace: [3, 12], calls: [4, 30], sets: [1, 10], rest: [15, 180], order: 12, name: 40, shot: 16, cue: 80, from: 32 } as const;
export const PACE_STEP = 0.5;
export const REST_STEP = 5;
/** The longest set and the most work in one go, in seconds. */
export const LONGEST_SET = 120;
export const MOST_WORK = 20 * 60;
/** Faster than this many seconds a call, a set is short and the rest at least as long as the work. */
export const FAST = 4;
const LONGEST_FAST_SET = 60;

export const workOf = (d: Pick<Drill, "pace" | "calls">) => d.pace * d.calls;
export const totalWork = (d: Drill) => workOf(d) * d.sets;
/** From the first call to the last, in seconds. */
export const lengthOf = (d: Drill) => totalWork(d) + d.rest * (d.sets - 1);
export const mostCalls = (pace: number) => Math.max(LIMITS.calls[0], Math.min(LIMITS.calls[1], Math.floor((pace < FAST ? LONGEST_FAST_SET : LONGEST_SET) / pace)));
export const leastRest = (d: Pick<Drill, "pace" | "calls">) => (d.pace < FAST ? Math.max(LIMITS.rest[0], Math.ceil(workOf(d) / REST_STEP) * REST_STEP) : LIMITS.rest[0]);
export const mostSets = (d: Pick<Drill, "pace" | "calls">) => Math.max(1, Math.min(LIMITS.sets[1], Math.floor(MOST_WORK / workOf(d))));

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const num = (v: unknown, fall: number) => (typeof v === "number" && Number.isFinite(v) ? v : fall);
const near = (v: number, step: number) => Math.round(v / step) * step;
const tidy = (v: unknown, most: number) => (typeof v === "string" ? v.replace(/[\u0000-\u001f\u007f\u2028\u2029]+/g, " ").replace(/\s+/g, " ").trimStart().slice(0, most) : "");

/** The same drill inside every limit. Whatever is typed, stored or sent goes through here. */
export function fit(d: Drill): Drill {
  const known = SPORTS[d.sport].spots.map((s) => s.id);
  let spots = d.spots.filter((s) => known.includes(s));
  const order: Order = d.order === "set" ? "set" : d.order === "rally" && knowsRallies(d.sport) ? "rally" : "called";
  if (order !== "set") spots = known.filter((s) => spots.includes(s));
  const pace = clamp(near(num(d.pace, 6), PACE_STEP), ...LIMITS.pace);
  const calls = clamp(Math.round(num(d.calls, 8)), LIMITS.calls[0], mostCalls(pace));
  return {
    sport: d.sport, name: tidy(d.name, LIMITS.name), spots: spots.slice(0, LIMITS.order), order, pace, calls,
    sets: clamp(Math.round(num(d.sets, 4)), LIMITS.sets[0], mostSets({ pace, calls })),
    rest: clamp(near(num(d.rest, 45), REST_STEP), leastRest({ pace, calls }), LIMITS.rest[1]),
    say: d.say === "strokes" ? "strokes" : "sides", hand: d.hand === "left" ? "left" : "right",
    shots: Object.fromEntries(known.flatMap((s) => (spots.includes(s) && tidy(d.shots[s], LIMITS.shot) ? [[s, tidy(d.shots[s], LIMITS.shot)]] : []))),
    cue: tidy(d.cue, LIMITS.cue), from: tidy(d.from, LIMITS.from),
  };
}
/** Enough positions to be a drill: one alone is only a run there and back. */
export const ready = (d: Drill) => new Set(d.spots).size >= 2;

/** Metres a second, there and back, on average: the straight line to where the foot lands. */
export function speedOf(d: Drill): number {
  const { base } = SPORTS[d.sport];
  const trips = d.spots.map((id) => {
    const s = spotOf(d.sport, id);
    return { m: 2 * Math.hypot(s.x - base.x, s.z - base.z), n: d.order === "rally" ? s.share! : 1 };
  });
  const n = trips.reduce((a, t) => a + t.n, 0);
  return n ? trips.reduce((a, t) => a + t.m * t.n, 0) / n / d.pace : 0;
}

/** What the phone says for one call. */
export function callWords(d: Drill, spot: SpotId): string {
  const shot = d.shots[spot]?.trim();
  return `${namesOf(d, spot).join(" ")}${shot ? `, ${shot}` : ""}`;
}

// ---- the link -----------------------------------------------------------------------------------------------------

const VERSION = 1;
const SPORT_IDS = ["squash", "tennis"] as const satisfies readonly Sport[]; // links hold a place in this list: only ever add to its end
const b64 = (s: string) => btoa(String.fromCharCode(...new TextEncoder().encode(s))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
const unb64 = (s: string) => new TextDecoder("utf-8", { fatal: true }).decode(Uint8Array.from(atob(s.replace(/-/g, "+").replace(/_/g, "/")), (c) => c.charCodeAt(0)));

export function encodeDrill(drill: Drill): string {
  const d = fit(drill);
  const flags = (d.order === "set" ? 1 : 0) + (d.say === "strokes" ? 2 : 0) + (d.hand === "left" ? 4 : 0) + (d.order === "rally" ? 8 : 0);
  return b64(JSON.stringify([VERSION, SPORT_IDS.indexOf(d.sport), flags, d.spots.join(""), d.pace, d.calls, d.sets, d.rest, d.name.trim(), d.cue.trim(), d.from.trim(), d.shots]));
}

/** A drill from a link, or null when it isn't one. A link can come from anyone, so it's brought inside the limits. */
export function decodeDrill(code: string): Drill | null {
  if (code.length > 2400) return null;
  try {
    const v: unknown = JSON.parse(unb64(code));
    if (!Array.isArray(v) || v[0] !== VERSION) return null;
    const [, s, f, spots, pace, calls, sets, rest, name, cue, from, shots] = v as unknown[];
    const sport = Number.isInteger(s) ? SPORT_IDS[s as number] : undefined;
    const flags = num(f, 0);
    if (!sport || typeof spots !== "string") return null;
    const d = readDrill({
      sport, name, spots: spots.match(/../g) ?? [], pace, calls, sets, rest, cue, from, shots,
      order: flags & 1 ? "set" : flags & 8 ? "rally" : "called", say: flags & 2 ? "strokes" : "sides", hand: flags & 4 ? "left" : "right",
    });
    return d && ready(d) ? d : null;
  } catch {
    return null;
  }
}

/** Anything at all, as a drill inside the limits, or null when it doesn't even name a sport. */
export function readDrill(v: unknown): Drill | null {
  const d = v as Partial<Record<keyof Drill, unknown>> | null;
  if (!d || typeof d !== "object" || !isSport(d.sport)) return null;
  return fit({
    ...(d as unknown as Drill),
    spots: Array.isArray(d.spots) ? (d.spots as SpotId[]) : [],
    shots: d.shots && typeof d.shots === "object" ? (d.shots as Drill["shots"]) : {},
  });
}
