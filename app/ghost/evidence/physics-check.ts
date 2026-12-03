// "Assumed against measured" on /ghost/evidence: the `physics_check` entry of results.json, read safely.
// scripts/physics_check.py writes it (the shape is services/coach/physics_check.py check()): two numbers the
// hackathon assumed, a forehand's launch angle and the launch lost per degree of forearm roll, each beside
// what the hit table measured, then the switch rule's verdict and the lock.
//
// Like results.ts this never makes a number: it checks the shape and keeps every value as the file holds it.
// A missing key reads "not measured yet"; an entry in another shape reads "can't be read", with the reason,
// and nothing from it is shown. Pure (no fs, no React), so physics-check.test.ts runs it under node:test.

import { isObject, type Entry, type Json, type JsonObject, type Slot } from "./results";

export const PHYSICS_KEY = "physics_check";
/** The files behind the numbers and the lock, for the "Written by" line. */
export const PHYSICS_FILES = ["scripts/physics_check.py", "services/coach/physics_check.py", "services/coach/height_lock.py"];
/** What to run, from inside services/, after a data day. */
export const PHYSICS_COMMAND = "python ../scripts/physics_check.py 2026-12-05-data1";
/** The same at Sunday's lock. */
export const PHYSICS_LOCK_COMMAND = "python ../scripts/physics_check.py 2026-12-05-data1 2026-12-06-data2 --lock";

export type Interval = [number, number];

export type NormalBlocks = { n_hits: number; n_blocks: number; median_deg: number; p10_deg: number; p90_deg: number };

/** (a) the launch angle. The measured fields are null until the script had enough drives to report them. */
export type PhysicsLaunch = {
  /** MEASURED, MOCK or DRY RUN: what the measured numbers are. */
  label: string;
  assumed_deg: number;
  assumed_source: string | null;
  /** Where the assumed angle is still used, in the script's words. */
  assumed_used_by: string | null;
  n_hits: number;
  n_blocks: number;
  reported: boolean;
  /** Why it is not reported yet. */
  why: string | null;
  median_deg: number | null;
  p10_deg: number | null;
  p90_deg: number | null;
  median_interval80_deg: Interval | null;
  assumed_inside_interval: boolean | null;
  normal_blocks: NormalBlocks | null;
  /** One measured launch angle per drive. */
  values_deg: number[];
};

/** (b) the slope of launch angle on forearm roll, within blocks. */
export type PhysicsSlope = {
  label: string;
  assumed: number;
  /** The assumed slope's own range (half either way). */
  assumed_range: Interval | null;
  assumed_source: string | null;
  unit: string | null;
  n_hits: number;
  n_blocks: number;
  /** [block, why it was left out]. */
  blocks_left_out: Array<[string, string]>;
  reported: boolean;
  why: string | null;
  slope: number | null;
  interval80: Interval | null;
  excludes_assumed: boolean | null;
  interval_includes_zero: boolean | null;
  /** [forearm roll, launch angle] per drive, each with its block's mean taken off. */
  points: Array<[number, number]>;
};

/** `case` is the script's own name for where the interval sits: "steeper" (the only one that switches),
 *  "includes", "shallower" or "no_slope". An entry written before the rule named its case has none. */
export type PhysicsVerdict = { switch: boolean; case: string | null; words: string; applies: string | null };

export type PhysicsLock = {
  locked: boolean;
  locked_at: string | null;
  deadline: string | null;
  switched: boolean | null;
  why: string | null;
  sessions: string[];
  slope: number | null;
  interval80: Interval | null;
  n_hits: number | null;
  n_blocks: number | null;
  /** What the coach's RULES height model uses now, in the script's words. */
  in_use: string | null;
  file: string | null;
};

export type PhysicsCheck = {
  entry: Entry;
  about: string | null;
  sessions: string[];
  player: string | null;
  clean_drives: number | null;
  code_sha12: string | null;
  draws: number | null;
  seed: number | null;
  launch: PhysicsLaunch;
  slope: PhysicsSlope;
  verdict: PhysicsVerdict;
  lock: PhysicsLock;
};

class Shape extends Error {}

function need<T>(ok: boolean, value: T, where: string, what: string): T {
  if (!ok) throw new Shape(`${where} should be ${what}`);
  return value;
}

function isNum(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

function num(o: JsonObject, key: string, where: string): number {
  return need(isNum(o[key]), o[key] as number, `${where}.${key}`, "a number");
}

function numOrNull(o: JsonObject, key: string, where: string): number | null {
  const v = o[key];
  return v === null || v === undefined ? null : need(isNum(v), v as number, `${where}.${key}`, "a number or null");
}

function count(o: JsonObject, key: string, where: string): number {
  const v = num(o, key, where);
  return need(Number.isInteger(v) && v >= 0, v, `${where}.${key}`, "a whole number, 0 or more");
}

function bool(o: JsonObject, key: string, where: string): boolean {
  return need(typeof o[key] === "boolean", o[key] as boolean, `${where}.${key}`, "true or false");
}

function boolOrNull(o: JsonObject, key: string, where: string): boolean | null {
  const v = o[key];
  return v === null || v === undefined ? null : need(typeof v === "boolean", v as boolean, `${where}.${key}`, "true, false or null");
}

function text(o: JsonObject, key: string): string | null {
  const v = o[key];
  return typeof v === "string" && v.trim() ? v : null;
}

function isPair(v: unknown): v is Interval {
  return Array.isArray(v) && v.length === 2 && isNum(v[0]) && isNum(v[1]);
}

function interval(o: JsonObject, key: string, where: string): Interval | null {
  const v = o[key];
  if (v === null || v === undefined) return null;
  return need(isPair(v) && v[0] <= v[1], v as Interval, `${where}.${key}`, "[low, high] with low at most high, or null");
}

function obj(o: JsonObject, key: string, where: string): JsonObject {
  return need(isObject(o[key]), o[key] as JsonObject, `${where}.${key}`, "an object");
}

function strings(v: Json | undefined, where: string): string[] {
  if (v === null || v === undefined) return [];
  return need(Array.isArray(v) && v.every((s) => typeof s === "string"), v as string[], where, "a list of names");
}

/** A field a reported result must have. */
function reportedNum(o: JsonObject, key: string, where: string): number {
  return need(isNum(o[key]), o[key] as number, `${where}.${key}`, "a number, because the result is reported");
}

function parseLaunch(o: JsonObject, where: string): PhysicsLaunch {
  const reported = bool(o, "reported", where);
  const raw = o.values_deg;
  const values = raw === null || raw === undefined ? [] : need(Array.isArray(raw) && raw.every(isNum), raw as number[], `${where}.values_deg`, "a list of numbers");
  let normal: NormalBlocks | null = null;
  if (isObject(o.normal_blocks)) {
    const n = o.normal_blocks;
    const at = `${where}.normal_blocks`;
    normal = { n_hits: count(n, "n_hits", at), n_blocks: count(n, "n_blocks", at), median_deg: num(n, "median_deg", at), p10_deg: num(n, "p10_deg", at), p90_deg: num(n, "p90_deg", at) };
  }
  const iv = interval(o, "median_interval80_deg", where);
  if (reported) {
    need(iv !== null, iv, `${where}.median_interval80_deg`, "[low, high], because the result is reported");
    need(values.length > 0, values, `${where}.values_deg`, "the measured launch angles, because the result is reported");
  }
  return {
    label: text(o, "label") ?? "MEASURED",
    assumed_deg: num(o, "assumed_deg", where),
    assumed_source: text(o, "assumed_source"),
    assumed_used_by: text(o, "assumed_used_by"),
    n_hits: count(o, "n_hits", where),
    n_blocks: count(o, "n_blocks", where),
    reported,
    why: text(o, "why"),
    median_deg: reported ? reportedNum(o, "median_deg", where) : null,
    p10_deg: reported ? reportedNum(o, "p10_deg", where) : null,
    p90_deg: reported ? reportedNum(o, "p90_deg", where) : null,
    median_interval80_deg: reported ? iv : null,
    assumed_inside_interval: reported ? boolOrNull(o, "assumed_inside_interval", where) : null,
    normal_blocks: reported ? normal : null,
    values_deg: reported ? values : [],
  };
}

function parseSlope(o: JsonObject, where: string): PhysicsSlope {
  const reported = bool(o, "reported", where);
  const raw = o.points;
  const points = raw === null || raw === undefined ? [] : need(Array.isArray(raw) && raw.every(isPair), raw as Array<[number, number]>, `${where}.points`, "a list of [roll, launch] pairs");
  const left = o.blocks_left_out;
  const leftOut: Array<[string, string]> =
    left === null || left === undefined
      ? []
      : Object.entries(need(isObject(left), left as JsonObject, `${where}.blocks_left_out`, "an object")).map(([k, v]): [string, string] => [k, typeof v === "string" ? v : JSON.stringify(v)]);
  const iv = interval(o, "interval80", where);
  if (reported) {
    need(iv !== null, iv, `${where}.interval80`, "[low, high], because the result is reported");
    need(points.length > 0, points, `${where}.points`, "the drives behind the slope, because the result is reported");
  }
  return {
    label: text(o, "label") ?? "MEASURED",
    assumed: num(o, "assumed", where),
    assumed_range: interval(o, "assumed_range", where),
    assumed_source: text(o, "assumed_source"),
    unit: text(o, "unit"),
    n_hits: count(o, "n_hits", where),
    n_blocks: count(o, "n_blocks", where),
    blocks_left_out: leftOut,
    reported,
    why: text(o, "why"),
    slope: reported ? reportedNum(o, "slope", where) : null,
    interval80: reported ? iv : null,
    excludes_assumed: reported ? boolOrNull(o, "excludes_assumed", where) : null,
    interval_includes_zero: reported ? boolOrNull(o, "interval_includes_zero", where) : null,
    points: reported ? points : [],
  };
}

function parseLock(v: Json | undefined, where: string): PhysicsLock {
  const none: PhysicsLock = { locked: false, locked_at: null, deadline: null, switched: null, why: null, sessions: [], slope: null, interval80: null, n_hits: null, n_blocks: null, in_use: null, file: null };
  if (v === null || v === undefined) return none;
  const o = need(isObject(v), v as JsonObject, where, "an object");
  const locked = bool(o, "locked", where);
  if (!locked) return { ...none, deadline: text(o, "deadline"), in_use: text(o, "in_use") };
  const switched = bool(o, "switched", where);
  const slope = numOrNull(o, "slope", where);
  const iv = interval(o, "interval80", where);
  if (switched) need(slope !== null && iv !== null, slope, `${where}.slope`, "the fitted slope with its interval80, because the lock switched");
  return {
    locked,
    locked_at: text(o, "locked_at"),
    deadline: text(o, "deadline"),
    switched,
    why: text(o, "why"),
    sessions: strings(o.sessions, `${where}.sessions`),
    slope,
    interval80: iv,
    n_hits: numOrNull(o, "n_hits", where),
    n_blocks: numOrNull(o, "n_blocks", where),
    in_use: text(o, "in_use"),
    file: text(o, "file"),
  };
}

/** The entry from results.entries.get("physics_check"), checked. Never throws. */
export function parsePhysicsCheck(slot: Slot<Entry> | undefined): Slot<PhysicsCheck> {
  if (!slot || slot.state === "missing") return { state: "missing" };
  if (slot.state === "invalid") return slot;
  const entry = slot.value;
  const o = entry.raw;
  const where = entry.path;
  try {
    const inputs = isObject(o.inputs) ? o.inputs : {};
    const method = isObject(o.method) ? o.method : {};
    const verdict = obj(o, "verdict", where);
    return {
      state: "ok",
      value: {
        entry,
        about: text(o, "about"),
        sessions: strings(inputs.sessions, `${where}.inputs.sessions`),
        player: text(inputs, "player"),
        clean_drives: numOrNull(inputs, "clean_drives", `${where}.inputs`),
        code_sha12: text(inputs, "code_sha12"),
        draws: numOrNull(method, "draws", `${where}.method`),
        seed: numOrNull(method, "seed", `${where}.method`),
        launch: parseLaunch(obj(o, "launch", where), `${where}.launch`),
        slope: parseSlope(obj(o, "slope", where), `${where}.slope`),
        verdict: {
          switch: bool(verdict, "switch", `${where}.verdict`),
          case: text(verdict, "case"),
          words: need(text(verdict, "words") !== null, text(verdict, "words") as string, `${where}.verdict.words`, "the verdict in words"),
          applies: text(verdict, "applies"),
        },
        lock: parseLock(o.lock, `${where}.lock`),
      },
    };
  } catch (e) {
    if (e instanceof Shape) return { state: "invalid", reason: e.message, raw: o };
    throw e;
  }
}

/** True when the measured numbers are made up: the file says MOCK, or the entry does. */
export function physicsMock(check: PhysicsCheck | null, fileMock: boolean): boolean {
  return fileMock || Boolean(check?.entry.mock) || check?.launch.label === "MOCK" || check?.slope.label === "MOCK";
}

/** Where the slope's 80% interval sits against the assumed slope, in one sentence. It follows the case the
 *  script named. An entry with no case, or one this page does not know, says only what `excludes_assumed`
 *  says; nothing here compares the numbers itself. */
export function intervalAgainstAssumed(verdictCase: string | null, excludesAssumed: boolean | null): string | null {
  if (verdictCase === "steeper") return "The whole interval is steeper than the assumed slope.";
  if (verdictCase === "shallower") return "The whole interval is shallower than the assumed slope.";
  if (verdictCase === "includes") return "It includes the assumed slope.";
  if (excludesAssumed === null) return null;
  return excludesAssumed ? "It excludes the assumed slope." : "It includes the assumed slope.";
}

/** A number as the file holds it, with a real minus sign: -0.259 -> "−0.259". */
export function plain(value: number): string {
  return String(value).replace("-", "−");
}

/** "8.57 to 9.43", as written. */
export function span(iv: Interval): string {
  return `${plain(iv[0])} to ${plain(iv[1])}`;
}
