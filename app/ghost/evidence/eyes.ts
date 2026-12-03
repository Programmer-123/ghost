// Eyes against instruments on /ghost/evidence: the `eyes_vs_instruments` entry of docs/showcase/results.json,
// which scripts/vision_eval.py writes beside C1 (rules: services/coach/eyes_score.py). The same fault trials
// scored twice: the coach from measured numbers (C1's own count) and Claude from contact sheets alone.
// Like results.ts this never makes a number: it checks the entry's shape, keeps every value as the file holds
// it, and says why when the entry can't be read. Pure: no fs, no React, so eyes.test.ts runs it under node:test.
//
// What the writer puts there (each count is in the shape of trial_score's own):
//   instruments  {right, of, chance, p_value, bar, met, wilson_95, declines, no_answer, label}
//   eyes         {right, of, chance, p_value, bar, met, wilson_95, said_play_normally, no_answer,
//                 even_guess: {chance, p_value, bar}}  (the bar is C1's, at 1 in 4; even_guess is 1 in 5)
//   paired       {of, both_right, only_instruments_right, only_eyes_right, both_wrong, discordant, mcnemar_p,
//                 alpha, differ}
//   by_condition {late|early|open|closed: {of, instruments_right, eyes_right}}
//   trials[i]    {trial, condition, instruments_answer, instruments_fix, instruments_right, eyes_said,
//                 eyes_status, eyes_right}
//   reading, rule, session, model, order_commitment {status, verified, committed, committed_at}, scored_at

import { CONDITIONS, isObject, type C1, type Condition, type Count, type Entry, type Json, type JsonObject, type Slot } from "./results";

export const EYES_KEY = "eyes_vs_instruments";

export const INSTRUMENT_ANSWERS = ["fix", "decline", "no answer"] as const;
export type InstrumentAnswer = (typeof INSTRUMENT_ANSWERS)[number];

export type EyesTrial = {
  trial: string;
  condition: Condition;
  instruments_answer: InstrumentAnswer;
  instruments_fix: string | null;
  instruments_right: boolean;
  /** The instruction the eyes named, or null for no answer (a refusal, a cut-off or unreadable reply, no sheet). */
  eyes_said: Condition | null;
  eyes_status: string | null;
  eyes_right: boolean;
};

export type EvenGuess = { chance: number; p_value: number | null; bar: number | null };

export type Paired = {
  of: number;
  both_right: number;
  only_instruments_right: number;
  only_eyes_right: number;
  both_wrong: number;
  discordant: number;
  mcnemar_p: number;
  /** The p below which the script says the two differ, and whether it did. */
  alpha: number | null;
  differ: boolean | null;
};

export type Commitment = { status: string; verified: boolean | null; committed: string | null; committed_at: string | null };

export type Eyes = {
  entry: Entry;
  /** The script's own reading of the counts, by the rule written before the trials. */
  reading: string | null;
  session: string | null;
  model: string | null;
  fault_trials: number;
  trials_played: number | null;
  instruments: Count & { declines: number | null; no_answer: number | null; label: string | null };
  eyes: Count & { said_play_normally: number | null; no_answer: number | null; even_guess: EvenGuess | null };
  paired: Paired;
  by_condition: Array<[string, { of: number; instruments_right: number; eyes_right: number }]>;
  trials: EyesTrial[];
  commitment: Commitment | null;
  /** Optional parts present in the file but not in the shape the page reads: named, and left out. */
  warnings: string[];
};

class EyesShapeError extends Error {}

// ---- small readers (the same checks results.ts makes; its own are not exported) ----------------------

function need<T>(ok: boolean, value: T, where: string, what: string): T {
  if (!ok) throw new EyesShapeError(`${where} should be ${what}`);
  return value;
}

function isNum(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function strOrNull(value: unknown): string | null {
  return typeof value === "string" && value.trim() ? value : null;
}

function num(o: JsonObject, key: string, where: string): number {
  return need(isNum(o[key]), o[key] as number, `${where}.${key}`, "a number");
}

function numOrNull(o: JsonObject, key: string, where: string): number | null {
  const v = o[key];
  if (v === null || v === undefined) return null;
  return need(isNum(v), v as number, `${where}.${key}`, "a number or null");
}

function count(o: JsonObject, key: string, where: string): number {
  const v = num(o, key, where);
  return need(Number.isInteger(v) && v >= 0, v, `${where}.${key}`, "a whole number, 0 or more");
}

function boolOrNull(o: JsonObject, key: string, where: string): boolean | null {
  const v = o[key];
  if (v === null || v === undefined) return null;
  return need(typeof v === "boolean", v as boolean, `${where}.${key}`, "true, false or null");
}

function bool(o: JsonObject, key: string, where: string): boolean {
  return need(typeof o[key] === "boolean", o[key] as boolean, `${where}.${key}`, "true or false");
}

function obj(o: JsonObject, key: string, where: string): JsonObject {
  return need(isObject(o[key]), o[key] as JsonObject, `${where}.${key}`, "an object");
}

function share(o: JsonObject, key: string, where: string): number {
  const v = num(o, key, where);
  return need(v >= 0 && v <= 1, v, `${where}.${key}`, "between 0 and 1");
}

function parseCount(o: JsonObject, where: string): Count {
  const right = count(o, "right", where);
  const of = count(o, "of", where);
  need(right <= of, right, `${where}.right`, `at most ${where}.of`);
  const w = o.wilson_95;
  const pair = w === null || w === undefined ? null : (w as [number, number]);
  need(pair === null || (Array.isArray(w) && w.length === 2 && isNum(w[0]) && isNum(w[1]) && w[0] <= w[1]), w, `${where}.wilson_95`, "[low, high] with low at most high, or null");
  const p = numOrNull(o, "p_value", where);
  need(p === null || (p >= 0 && p <= 1), p, `${where}.p_value`, "between 0 and 1, or null");
  return { right, of, chance: share(o, "chance", where), p_value: p, bar: numOrNull(o, "bar", where), met: boolOrNull(o, "met", where), wilson_95: pair };
}

const TRIAL_ID = /^T\d{2}$/;
const FAULTS: readonly Condition[] = CONDITIONS.filter((c) => c !== "normal");

function parseTrial(o: Json, where: string): EyesTrial {
  if (!isObject(o)) throw new EyesShapeError(`${where} should be an object`);
  const said = o.eyes_said;
  return {
    trial: need(typeof o.trial === "string" && TRIAL_ID.test(o.trial), o.trial as string, `${where}.trial`, "a trial id like T01"),
    condition: need(FAULTS.includes(o.condition as Condition), o.condition as Condition, `${where}.condition`, `one of ${FAULTS.join(", ")}`),
    instruments_answer: need(INSTRUMENT_ANSWERS.includes(o.instruments_answer as InstrumentAnswer), o.instruments_answer as InstrumentAnswer, `${where}.instruments_answer`, `one of ${INSTRUMENT_ANSWERS.join(", ")}`),
    instruments_fix: strOrNull(o.instruments_fix),
    instruments_right: bool(o, "instruments_right", where),
    eyes_said: need(said === null || said === undefined || CONDITIONS.includes(said as Condition), (said ?? null) as Condition | null, `${where}.eyes_said`, `one of ${CONDITIONS.join(", ")}, or null`),
    eyes_status: strOrNull(o.eyes_status),
    eyes_right: bool(o, "eyes_right", where),
  };
}

/** The entry, checked against what coach/eyes_score.py compare() and scripts/vision_eval.py write. A missing key
 * stays missing ("not measured yet"); one in another shape is refused with the reason, and nothing of it is shown. */
export function parseEyes(slot: Slot<Entry> | undefined): Slot<Eyes> {
  if (slot === undefined || slot.state === "missing") return { state: "missing" };
  if (slot.state === "invalid") return slot;
  const entry = slot.value;
  const o = entry.raw;
  const where = EYES_KEY;
  const warnings: string[] = [];
  /** An optional part: left out with a warning when it isn't the shape the page reads. */
  const optional = <T>(key: string, fallback: T, read: (v: Json) => T): T => {
    const v = o[key];
    if (v === undefined || v === null) return fallback;
    try {
      return read(v);
    } catch (e) {
      if (!(e instanceof EyesShapeError)) throw e;
      warnings.push(`${e.message}, so ${where}.${key} is left out`);
      return fallback;
    }
  };
  try {
    if (entry.result === null) throw new EyesShapeError(`${where}.result should be text`);
    const fault_trials = count(o, "fault_trials", where);
    const i = obj(o, "instruments", where);
    const e = obj(o, "eyes", where);
    const p = obj(o, "paired", where);
    const instruments = { ...parseCount(i, `${where}.instruments`), declines: numOrNull(i, "declines", `${where}.instruments`), no_answer: numOrNull(i, "no_answer", `${where}.instruments`), label: strOrNull(i.label) };
    const even = e.even_guess;
    const eyes = {
      ...parseCount(e, `${where}.eyes`),
      said_play_normally: numOrNull(e, "said_play_normally", `${where}.eyes`),
      no_answer: numOrNull(e, "no_answer", `${where}.eyes`),
      even_guess: isObject(even) ? { chance: share(even, "chance", `${where}.eyes.even_guess`), p_value: numOrNull(even, "p_value", `${where}.eyes.even_guess`), bar: numOrNull(even, "bar", `${where}.eyes.even_guess`) } : null,
    };
    const pw = `${where}.paired`;
    const paired: Paired = {
      of: count(p, "of", pw),
      both_right: count(p, "both_right", pw),
      only_instruments_right: count(p, "only_instruments_right", pw),
      only_eyes_right: count(p, "only_eyes_right", pw),
      both_wrong: count(p, "both_wrong", pw),
      discordant: count(p, "discordant", pw),
      mcnemar_p: share(p, "mcnemar_p", pw),
      alpha: numOrNull(p, "alpha", pw),
      differ: boolOrNull(p, "differ", pw),
    };
    // The two counts and the table are about the same trials, so they have to add up. A file where they don't
    // was not written by the script in one piece, and none of it is shown.
    need(instruments.of === fault_trials && eyes.of === fault_trials && paired.of === fault_trials, fault_trials, `${where}.fault_trials`, "the same number of trials as instruments.of, eyes.of and paired.of");
    need(paired.both_right + paired.only_instruments_right + paired.only_eyes_right + paired.both_wrong === paired.of, paired, pw, "four counts that add up to paired.of");
    need(paired.both_right + paired.only_instruments_right === instruments.right, paired, pw, "both_right plus only_instruments_right equal to instruments.right");
    need(paired.both_right + paired.only_eyes_right === eyes.right, paired, pw, "both_right plus only_eyes_right equal to eyes.right");
    need(paired.only_instruments_right + paired.only_eyes_right === paired.discordant, paired, `${pw}.discordant`, "only_instruments_right plus only_eyes_right");
    const trials = optional("trials", [] as EyesTrial[], (v) => {
      const rows = need(Array.isArray(v), v as Json[], `${where}.trials`, "a list").map((t, n) => parseTrial(t, `${where}.trials[${n}]`));
      need(rows.length === fault_trials, rows, `${where}.trials`, `one row per fault trial (${fault_trials}), not ${rows.length}`);
      need(new Set(rows.map((t) => t.trial)).size === rows.length, rows, `${where}.trials`, "one row per trial id, with no trial twice");
      need(rows.filter((t) => t.instruments_right).length === instruments.right && rows.filter((t) => t.eyes_right).length === eyes.right, rows, `${where}.trials`, "rows that add up to the two counts");
      return rows;
    });
    const by_condition = optional("by_condition", [] as Eyes["by_condition"], (v) => {
      if (!isObject(v)) throw new EyesShapeError(`${where}.by_condition should be an object`);
      return Object.entries(v).map(([c, row]): Eyes["by_condition"][number] => {
        const w = `${where}.by_condition.${c}`;
        if (!isObject(row)) throw new EyesShapeError(`${w} should be an object`);
        return [c, { of: count(row, "of", w), instruments_right: count(row, "instruments_right", w), eyes_right: count(row, "eyes_right", w) }];
      });
    });
    const commitment = optional("order_commitment", null as Commitment | null, (v) => {
      if (!isObject(v)) throw new EyesShapeError(`${where}.order_commitment should be an object`);
      const status = need(typeof v.status === "string" && v.status.trim() !== "", v.status as string, `${where}.order_commitment.status`, "text");
      return { status, verified: boolOrNull(v, "verified", `${where}.order_commitment`), committed: strOrNull(v.committed), committed_at: strOrNull(v.committed_at) };
    });
    return {
      state: "ok",
      value: {
        entry,
        reading: strOrNull(o.reading),
        session: strOrNull(o.session),
        model: strOrNull(o.model),
        fault_trials,
        trials_played: numOrNull(o, "trials_played", where),
        instruments,
        eyes,
        paired,
        by_condition,
        trials,
        commitment,
        warnings,
      },
    };
  } catch (e) {
    if (!(e instanceof EyesShapeError)) throw e;
    return { state: "invalid", reason: e.message, raw: o };
  }
}

/** Does the instruments' count here still equal C1's own in the same file? scripts/vision_eval.py writes this entry
 * only when it does, so a difference means `c1` was written again since. Compares the file's numbers; makes none. */
export function agreesWithC1(eyes: Eyes, c1: Slot<C1>): { agrees: true } | { agrees: false; why: string } {
  const named = c1.state === "ok" ? c1.value.named_fault : null;
  if (named === null) return { agrees: false, why: "c1 in this file has no scored trials" };
  if (named.right !== eyes.instruments.right || named.of !== eyes.instruments.of) {
    return {
      agrees: false,
      why: `c1.named_fault now says ${named.right} of ${named.of}, and this entry was written beside ${eyes.instruments.right} of ${eyes.instruments.of}`,
    };
  }
  return { agrees: true };
}
