// "Assumed against measured" on /ghost/evidence: the `physics_check` entry of results.json, read safely.
// scripts/physics_check.py writes it (the shape is services/coach/physics_check.py check()): two numbers the
// hackathon assumed, a forehand's launch angle and the launch lost per degree of forearm roll, each beside
// what the hit table measured, then where the fitted slope's 80% interval lies against the assumed slope.
//
// Reported only: the coach keeps the assumed slope whatever the fit says, so nothing here reads or shows a
// lock. An entry an older run of the script wrote, under the switch rule dropped on 3 Dec 2026, still reads:
// its numbers are kept, and its rule, verdict and lock are left out (`older`).
//
// Like results.ts this never makes a number: it checks the shape and keeps every value as the file holds it.
// A missing key reads "not measured yet"; an entry in another shape reads "can't be read", with the reason,
// and nothing from it is shown. Pure (no fs, no React), so physics-check.test.ts runs it under node:test.

import { isObject, type Entry, type Json, type JsonObject, type Slot } from "./results";

export const PHYSICS_KEY = "physics_check";
/** The files behind the numbers, for the "Written by" line. */
export const PHYSICS_FILES = ["scripts/physics_check.py", "services/coach/physics_check.py"];
/** What to run, from inside services/, after a data day. */
export const PHYSICS_COMMAND = "python ../scripts/physics_check.py 2026-12-05-data1";
/** The same after the second data day. Each run only reports. */
export const PHYSICS_COMMAND_BOTH = "python ../scripts/physics_check.py 2026-12-05-data1 2026-12-06-data2";

/** What the coach does with the fit, as the section's rule card says it. */
export const REPORTED_ONLY = "Reported only: the coach keeps the assumed slope";
/** What the rule card says in place of an older entry's rule, verdict and lock. */
export const OLDER_ENTRY =
  "An older run of the script wrote this entry, under a rule that let the fitted slope replace the assumed one. " +
  "That rule was dropped on 3 Dec 2026, before any counted data. The entry's rule, verdict and lock are not shown, " +
  "because none of them holds any more. The numbers above are as that run wrote them. Run the script again to replace the entry.";

/** Where the fitted slope's 80% interval lies against the assumed slope, as services/coach/physics_check.py names it (CASES). */
export const PHYSICS_CASES = ["steeper", "includes", "shallower", "reaches_zero", "other_sign", "no_slope"] as const;
export type PhysicsCase = (typeof PHYSICS_CASES)[number];

/**
 * The page's own words for each case: a headline, what it means in plain words, and a sentence to go under the
 * interval. They hold no number from the data, and each is true for every interval its case covers.
 */
export const CASE_WORDS: Record<PhysicsCase, { headline: string; means: string | null; interval: string | null }> = {
  steeper: {
    headline: "The whole 80% interval is steeper than the assumed slope",
    means: "Each degree of forearm roll went with a bigger drop in launch than the assumed slope says.",
    interval: "All of it is steeper than the assumed slope.",
  },
  includes: {
    headline: "The 80% interval includes the assumed slope",
    means: "These drives can't tell the fitted slope from the assumed one.",
    interval: "It includes the assumed slope.",
  },
  shallower: {
    headline: "The whole 80% interval is shallower than the assumed slope",
    means: "Each degree of forearm roll went with a smaller drop in launch than the assumed slope says.",
    interval: "All of it is shallower than the assumed slope, and below zero.",
  },
  reaches_zero: {
    headline: "The 80% interval reaches zero",
    means: "These drives can't rule out that forearm roll does nothing to the launch.",
    interval: "It lies above the assumed slope and reaches zero.",
  },
  other_sign: {
    headline: "The whole 80% interval has the other sign",
    means: "More forearm roll went with a higher launch, not a lower one.",
    interval: "All of it is above zero, the other sign to the assumed slope.",
  },
  no_slope: { headline: "No fitted slope yet", means: null, interval: null },
};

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

export type PhysicsVerdict = {
  /** False in every entry today's script writes: nothing can switch. True only in an older entry. */
  switch: boolean;
  /** Null in an older entry, and when the entry names a case this page does not know. */
  case: PhysicsCase | null;
  /** The script's own words. Not shown for an older entry. */
  words: string;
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
  /**
   * An older run of the script wrote this entry, under the switch rule dropped on 3 Dec 2026: it carries a lock,
   * a verdict that says switch or when it applies, or no case. Its numbers stand; its rule and verdict do not.
   */
  older: boolean;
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

/**
 * Where [low, high] lies against an assumed slope below zero: the same five cases, by the same tests, as
 * interval_case() in services/coach/physics_check.py. Null when the assumed slope is not below zero, which
 * the case names take for granted. This checks the entry's own case; it is never shown in its place.
 */
export function intervalCase([low, high]: Interval, assumed: number): PhysicsCase | null {
  if (!(assumed < 0)) return null;
  if (low <= assumed && assumed <= high) return "includes";
  if (high < assumed) return "steeper";
  if (high < 0) return "shallower";
  return low > 0 ? "other_sign" : "reaches_zero";
}

/**
 * The entry's verdict. An older entry (see PhysicsCheck.older) keeps no case. A case the page knows must be the
 * one the entry's own interval gives, so the page never words a case its numbers contradict.
 */
function parseVerdict(o: JsonObject, slope: PhysicsSlope, older: boolean, where: string): PhysicsVerdict {
  const words = need(text(o, "words") !== null, text(o, "words") as string, `${where}.words`, "the verdict in words");
  const named = text(o, "case");
  let found = older ? null : (PHYSICS_CASES.find((c) => c === named) ?? null);
  if (found !== null && slope.reported && slope.interval80) {
    const lies = intervalCase(slope.interval80, slope.assumed);
    if (lies === null) found = null;
    else need(found === lies, found, `${where}.case`, `"${lies}", which is where slope.interval80 lies against slope.assumed`);
  } else if (found !== null) {
    need(found === "no_slope", found, `${where}.case`, '"no_slope", because no slope is reported');
  }
  return { switch: bool(o, "switch", where), case: found, words };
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
    const slope = parseSlope(obj(o, "slope", where), `${where}.slope`);
    // What only an entry written under the dropped switch rule has. Today's script writes none of it.
    const older = o.lock !== undefined || verdict.switch === true || text(verdict, "applies") !== null || text(verdict, "case") === null;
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
        slope,
        verdict: parseVerdict(verdict, slope, older, `${where}.verdict`),
        older,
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

/** One sentence on where the slope's interval lies against the assumed slope, or null when the entry does not say. */
export function intervalSentence(check: PhysicsCheck): string | null {
  if (check.verdict.case !== null) return CASE_WORDS[check.verdict.case].interval;
  const excludes = check.slope.excludes_assumed;
  return excludes === null ? null : excludes ? "It excludes the assumed slope." : "It includes the assumed slope.";
}

/** A number as the file holds it, with a real minus sign: -0.259 -> "−0.259". */
export function plain(value: number): string {
  return String(value).replace("-", "−");
}

/** "8.57 to 9.43", as written. */
export function span(iv: Interval): string {
  return `${plain(iv[0])} to ${plain(iv[1])}`;
}
