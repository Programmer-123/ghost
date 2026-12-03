// /ghost/evidence reads docs/showcase/results.json, the only source of the numbers it shows. Only scripts
// write that file (CLAUDE.md), so this module never makes a number: it checks the file's shape, keeps every
// value as the file holds it, and derives only wording (a status from the script's own result line).
// Pure: no fs, no React, so app/ghost/evidence/results.test.ts runs it under node:test.
//
// Keys and their writers (each writer keeps every other key as it is):
//   c1            scripts/trial_report.py (rules: services/coach/trial_score.py). "not measured yet" with the
//                 targets until trials are scored; then the summary and one row per trial played.
//   c3            scripts/sync_report.py (bench) and scripts/rehearsal_report.py (home rehearsal);
//   c3.virtual_watch  scripts/virtual_watch_check.py
//   c5            scripts/agent_eval.py;  c5.vision  python -m coach.watch_both tally --write
//   vision_eval   scripts/vision_eval.py (Prompt 14 stretch: the instruction told from contact sheets alone)
//   vision_qa     python -m coach.vision_check score (the tracking check by eye; claim "C6 (tracking check by eye)")
//   reference.speed_split  python -m reference.speed_split --write
//   c2, c4, c6    no writer yet (Prompts 7/8, 10 and 11). Until one exists the page says "not measured yet".
// Any other key is shown as a plain card, so a new writer's entry is never hidden.
//
// The fields of c1 this page reads beyond what scripts/trial_report.py writes today (Prompt 12 adds them on
// the Python side). Each is optional: when it is missing the page says so instead of working it out.
//   c1.predicted_direction   {right, of, chance, p_value, bar, met, wilson_95}, the shape of named_fault
//                            (c1.direction_correct is read the same way if that is the name used)
//   c1.error.agent_mae_bootstrap_95   [low, high] in cm (or c1.error.bootstrap_95)
//   c1.chain                 {verified: bool, lines: int, last_hash: str, checked_at: str, log: str}
//   c1.trials[i] adds        predicted_gain_low_cm, predicted_gain_high_cm  (the model's range, gain_cm low/high)
//                            retest_gain_low_cm, retest_gain_high_cm  (the 80% range the retest should measure)
//                            measured_gain_se_cm, direction_correct (bool), decision_hash, retest_hash,
//                            decision_time
// A results file made for testing says "mock": true (or "label": "MOCK") at the top, and the page shows
// MOCK everywhere. Entries carry their own "label" (MEASURED or MOCK) and a result line starting "MOCK:".

export const RESULTS_PATH = "docs/showcase/results.json";
export const CLAIMS_PATH = "docs/showcase/CLAIMS.md";

export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
export type JsonObject = { [key: string]: Json };

/** What a card's chip says. Worded from the script's own result line, never from the numbers. */
export type Status = "not-measured" | "met" | "missed" | "result";

/** Any results.json entry: the fields every writer shares, plus the raw object for figures and the raw view. */
export type Entry = {
  /** Where it sits in results.json, e.g. "c3" or "c3.virtual_watch". */
  path: string;
  raw: JsonObject;
  claim: string | null;
  target: string | null;
  result: string | null;
  why: string | null;
  label: string | null;
  rule: string | null;
  script: string | null;
  scoredAt: string | null;
  mock: boolean;
  status: Status;
};

/** A parsed piece of the file: absent, present but not the shape its writer makes, or fine. */
export type Slot<T> = { state: "missing" } | { state: "invalid"; reason: string; raw: Json } | { state: "ok"; value: T };

/** A count against chance, as trial_score._count writes it. */
export type Count = {
  right: number;
  of: number;
  chance: number;
  p_value: number | null;
  bar: number | null;
  met: boolean | null;
  wilson_95: [number, number] | null;
};

export type TargetBar = { bar: number | null; of: number; chance: number; p_value_at_bar: number | null };

export type C1Target = {
  named_fault: TargetBar;
  miss_shrank: TargetBar;
  /** [fault trials played, bar or null] in order, from bars_by_fault_trials_played. */
  bars_named_fault: Array<[number, number | null]>;
  bars_miss_shrank: Array<[number, number | null]>;
  rule: string | null;
};

export const CONDITIONS = ["late", "early", "open", "closed", "normal"] as const;
export type Condition = (typeof CONDITIONS)[number];
export const ANSWERS = ["fix", "decline", "no answer", "not played"] as const;
export type Answer = (typeof ANSWERS)[number];

export type C1Trial = {
  trial: string;
  condition: Condition;
  answer: Answer;
  fix: string | null;
  named_fault: boolean | null;
  decision_id: string | null;
  basis: string | null;
  predicted_gain_cm: number | null;
  naive_gain_cm: number | null;
  measured_gain_cm: number | null;
  miss_shrank: boolean | null;
  change_made_share: number | null;
  compliant: boolean | null;
  // Prompt 12 (optional)
  predicted_gain_low_cm: number | null;
  predicted_gain_high_cm: number | null;
  retest_gain_low_cm: number | null;
  retest_gain_high_cm: number | null;
  measured_gain_se_cm: number | null;
  direction_correct: boolean | null;
  decision_hash: string | null;
  retest_hash: string | null;
  decision_time: string | null;
};

export type C1Error = {
  trials: number;
  agent_mae: number | null;
  paired_trials: number;
  agent_mae_paired: number | null;
  naive_mae_paired: number | null;
  agent_closer_in: number | null;
  beats_naive: boolean | null;
  claimed: boolean;
  naive: string | null;
  bootstrap_95: [number, number] | null;
  /** The key the interval came from, for its path label. */
  bootstrap_key: string | null;
};

export type C1Chain = { verified: boolean; lines: number | null; last_hash: string | null; checked_at: string | null; log: string | null };

export type C1 = {
  entry: Entry;
  trials_planned: number;
  trials_played: number;
  target: C1Target | null;
  session: string | null;
  played_from: string | null;
  named_fault: (Count & { by_condition: Array<[string, { right: number; of: number }]>; declines: number | null; no_answer: number | null }) | null;
  miss_shrank: (Count & { no_retest: number | null }) | null;
  predicted_direction: Count | null;
  /** The key predicted_direction came from. */
  direction_key: string | null;
  error: C1Error | null;
  play_normally: { of: number; declined: number; false_alarms: string[]; no_answer: number | null } | null;
  speed: { scored: boolean; why: string | null } | null;
  compliant_only: { trials: number; miss_shrank: Count | null; error: C1Error | null } | null;
  chain: C1Chain | null;
  trials: C1Trial[];
  /** Optional parts present in the file but not in the shape the page reads: named, and left out. */
  warnings: string[];
};

export type Results = {
  /** The whole file says it is MOCK: every card shows MOCK. */
  mock: boolean;
  c1: Slot<C1>;
  /** Every other top-level key, in file order, with nested entries (c3.virtual_watch, reference.*) split out. */
  entries: Map<string, Slot<Entry>>;
};

export type ParseOutcome = { ok: true; results: Results } | { ok: false; reason: string };

export class ResultsShapeError extends Error {}

// ---- small readers ----------------------------------------------------------------------------------

export function isObject(value: unknown): value is JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isNum(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function strOrNull(value: unknown): string | null {
  return typeof value === "string" && value.trim() ? value : null;
}

function need<T>(ok: boolean, value: T, where: string, what: string): T {
  if (!ok) throw new ResultsShapeError(`${where} should be ${what}`);
  return value;
}

function num(o: JsonObject, key: string, where: string): number {
  const v = o[key];
  return need(isNum(v), v as number, `${where}.${key}`, "a number");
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

function pair(value: unknown, where: string): [number, number] | null {
  if (value === null || value === undefined) return null;
  const ok = Array.isArray(value) && value.length === 2 && isNum(value[0]) && isNum(value[1]) && value[0] <= value[1];
  return need(ok, value as [number, number], where, "[low, high] with low at most high, or null");
}

function obj(o: JsonObject, key: string, where: string): JsonObject {
  const v = o[key];
  return need(isObject(v), v as JsonObject, `${where}.${key}`, "an object");
}

/** The value at a dotted path inside an object ("first_draft.catch_rate"), or undefined. */
export function at(o: Json | undefined, path: string): Json | undefined {
  let cur: Json | undefined = o;
  for (const part of path.split(".")) {
    if (!isObject(cur)) return undefined;
    cur = cur[part];
  }
  return cur;
}

// ---- status wording ---------------------------------------------------------------------------------

/** The result line without a leading "MOCK: ", the way vision_eval.py marks a MOCK result. */
export function stripMock(result: string): string {
  return result.replace(/^MOCK:\s*/i, "");
}

/** A chip from the writer's own words: its result line first, then its own `met` flag. */
export function statusOf(result: string | null, met?: Json): Status {
  const words = result === null ? "" : stripMock(result).trim().toLowerCase();
  if (!words || words.startsWith("not measured yet")) return "not-measured";
  if (words.startsWith("met")) return "met";
  if (words.startsWith("missed")) return "missed";
  if (met === true) return "met";
  if (met === false) return "missed";
  return "result";
}

/** True when an entry holds at least one number (top level or one level down), i.e. a script measured something. */
function hasNumbers(o: JsonObject): boolean {
  return Object.values(o).some((v) => isNum(v) || (isObject(v) && Object.values(v).some(isNum)));
}

// ---- one entry --------------------------------------------------------------------------------------

export function parseEntry(path: string, value: Json): Slot<Entry> {
  if (!isObject(value)) return { state: "invalid", reason: `${path} should be an object`, raw: value };
  const result = strOrNull(value.result);
  const label = strOrNull(value.label);
  const scoredAt = ["scored_at", "written_at", "bench_scored_at", "home_scored_at"].map((k) => strOrNull(value[k])).find(Boolean) ?? null;
  return {
    state: "ok",
    value: {
      path,
      raw: value,
      claim: strOrNull(value.claim),
      target: strOrNull(value.target),
      result,
      why: strOrNull(value.why),
      label,
      rule: strOrNull(value.rule),
      script: strOrNull(value.script),
      scoredAt,
      mock: value.mock === true || label?.toUpperCase() === "MOCK" || (result !== null && /^MOCK:/i.test(result)),
      // An entry with numbers but no result line (c3.virtual_watch) has a result in, worded by its own fields.
      status: result === null && typeof value.met !== "boolean" && hasNumbers(value) ? "result" : statusOf(result, value.met),
    },
  };
}

// ---- c1 ---------------------------------------------------------------------------------------------

function parseCount(o: JsonObject, where: string): Count {
  const right = count(o, "right", where);
  const of = count(o, "of", where);
  need(right <= of, right, `${where}.right`, `at most ${where}.of`);
  return {
    right,
    of,
    chance: num(o, "chance", where),
    p_value: numOrNull(o, "p_value", where),
    bar: numOrNull(o, "bar", where),
    met: boolOrNull(o, "met", where),
    wilson_95: pair(o.wilson_95, `${where}.wilson_95`),
  };
}

function parseTargetBar(o: JsonObject, where: string): TargetBar {
  return { bar: numOrNull(o, "bar", where), of: count(o, "of", where), chance: num(o, "chance", where), p_value_at_bar: numOrNull(o, "p_value_at_bar", where) };
}

function parseBars(o: JsonObject, where: string): Array<[number, number | null]> {
  return Object.entries(o)
    .map(([n, b]): [number, number | null] => {
      const played = Number(n);
      need(Number.isInteger(played) && played > 0, played, `${where} key ${JSON.stringify(n)}`, "a number of trials");
      need(b === null || isNum(b), b, `${where}.${n}`, "a number or null");
      return [played, b as number | null];
    })
    .sort((a, b) => a[0] - b[0]);
}

function parseTarget(o: JsonObject, where: string): C1Target {
  const bars = obj(o, "bars_by_fault_trials_played", where);
  return {
    named_fault: parseTargetBar(obj(o, "named_fault", where), `${where}.named_fault`),
    miss_shrank: parseTargetBar(obj(o, "miss_shrank", where), `${where}.miss_shrank`),
    bars_named_fault: parseBars(obj(bars, "named_fault", `${where}.bars_by_fault_trials_played`), `${where}.bars_by_fault_trials_played.named_fault`),
    bars_miss_shrank: parseBars(obj(bars, "miss_shrank", `${where}.bars_by_fault_trials_played`), `${where}.bars_by_fault_trials_played.miss_shrank`),
    rule: strOrNull(o.rule),
  };
}

const TRIAL_ID = /^T\d{2}$/;

function parseTrial(o: Json, where: string, warnings: string[]): C1Trial {
  if (!isObject(o)) throw new ResultsShapeError(`${where} should be an object`);
  const trial = need(typeof o.trial === "string" && TRIAL_ID.test(o.trial), o.trial as string, `${where}.trial`, "a trial id like T01");
  const condition = need(CONDITIONS.includes(o.condition as Condition), o.condition as Condition, `${where}.condition`, `one of ${CONDITIONS.join(", ")}`);
  const answer = need(ANSWERS.includes(o.answer as Answer), o.answer as Answer, `${where}.answer`, `one of ${ANSWERS.join(", ")}`);
  // Prompt 12 fields: optional, and a wrong type leaves that one field out with a warning instead of losing the trial.
  const soft = <T>(read: () => T, fallback: T): T => {
    try {
      return read();
    } catch (e) {
      warnings.push((e as Error).message);
      return fallback;
    }
  };
  const softNum = (key: string) => soft(() => numOrNull(o, key, where), null);
  const softStr = (key: string) => soft(() => need(o[key] === undefined || o[key] === null || typeof o[key] === "string", strOrNull(o[key]), `${where}.${key}`, "text or null"), null);
  return {
    trial,
    condition,
    answer,
    fix: strOrNull(o.fix),
    named_fault: boolOrNull(o, "named_fault", where),
    decision_id: strOrNull(o.decision_id),
    basis: strOrNull(o.basis),
    predicted_gain_cm: numOrNull(o, "predicted_gain_cm", where),
    naive_gain_cm: numOrNull(o, "naive_gain_cm", where),
    measured_gain_cm: numOrNull(o, "measured_gain_cm", where),
    miss_shrank: boolOrNull(o, "miss_shrank", where),
    change_made_share: numOrNull(o, "change_made_share", where),
    compliant: boolOrNull(o, "compliant", where),
    predicted_gain_low_cm: softNum("predicted_gain_low_cm"),
    predicted_gain_high_cm: softNum("predicted_gain_high_cm"),
    retest_gain_low_cm: softNum("retest_gain_low_cm"),
    retest_gain_high_cm: softNum("retest_gain_high_cm"),
    measured_gain_se_cm: softNum("measured_gain_se_cm"),
    direction_correct: soft(() => boolOrNull(o, "direction_correct", where), null),
    decision_hash: softStr("decision_hash"),
    retest_hash: softStr("retest_hash"),
    decision_time: softStr("decision_time"),
  };
}

function parseError(o: JsonObject, where: string): C1Error {
  const key = ["agent_mae_bootstrap_95", "bootstrap_95"].find((k) => o[k] !== undefined && o[k] !== null) ?? null;
  return {
    trials: count(o, "trials", where),
    agent_mae: numOrNull(o, "agent_mae", where),
    paired_trials: count(o, "paired_trials", where),
    agent_mae_paired: numOrNull(o, "agent_mae_paired", where),
    naive_mae_paired: numOrNull(o, "naive_mae_paired", where),
    agent_closer_in: numOrNull(o, "agent_closer_in", where),
    beats_naive: boolOrNull(o, "beats_naive", where),
    claimed: o.claimed === true,
    naive: strOrNull(o.naive),
    bootstrap_95: key ? pair(o[key], `${where}.${key}`) : null,
    bootstrap_key: key,
  };
}

/** c1, checked against what trial_score.summarise and not_measured write. */
export function parseC1(value: Json): Slot<C1> {
  const where = "c1";
  const base = parseEntry(where, value);
  if (base.state !== "ok") return base;
  const o = base.value.raw;
  const warnings: string[] = [];
  /** An optional block: left out with a warning when it isn't the shape the page reads. */
  const optional = <T>(key: string, read: (v: JsonObject) => T): T | null => {
    const v = o[key];
    if (v === undefined || v === null) return null;
    try {
      if (!isObject(v)) throw new ResultsShapeError(`${where}.${key} should be an object`);
      return read(v);
    } catch (e) {
      warnings.push(`${(e as Error).message}, so it is left out`);
      return null;
    }
  };
  try {
    if (base.value.result === null) throw new ResultsShapeError("c1.result should be text");
    const trials_planned = count(o, "trials_planned", where);
    const trials_played = count(o, "trials_played", where);
    const target = o.target === undefined || o.target === null ? null : parseTarget(obj(o, "target", where), "c1.target");
    let named_fault: C1["named_fault"] = null;
    let trials: C1Trial[] = [];
    if (trials_played > 0) {
      const nf = obj(o, "named_fault", where);
      const byCondition = isObject(nf.by_condition) ? nf.by_condition : {};
      named_fault = {
        ...parseCount(nf, "c1.named_fault"),
        by_condition: Object.entries(byCondition).map(([c, v]) => {
          if (!isObject(v)) throw new ResultsShapeError(`c1.named_fault.by_condition.${c} should be an object`);
          return [c, { right: count(v, "right", `c1.named_fault.by_condition.${c}`), of: count(v, "of", `c1.named_fault.by_condition.${c}`) }];
        }),
        declines: numOrNull(nf, "declines", "c1.named_fault"),
        no_answer: numOrNull(nf, "no_answer", "c1.named_fault"),
      };
      const rows = need(Array.isArray(o.trials), o.trials as Json[], "c1.trials", "a list once trials are played");
      trials = rows.map((t, i) => parseTrial(t, `c1.trials[${i}]`, warnings));
      need(trials.length === trials_played, trials, "c1.trials", `one row per trial played (${trials_played}), not ${trials.length}`);
      const ids = new Set(trials.map((t) => t.trial));
      need(ids.size === trials.length, ids, "c1.trials", "one row per trial id, with no trial twice");
    }
    const directionKey = ["predicted_direction", "direction_correct"].find((k) => isObject(o[k])) ?? null;
    return {
      state: "ok",
      value: {
        entry: base.value,
        trials_planned,
        trials_played,
        target,
        session: strOrNull(o.session),
        played_from: strOrNull(o.played_from),
        named_fault,
        miss_shrank: optional("miss_shrank", (v) => ({ ...parseCount(v, "c1.miss_shrank"), no_retest: numOrNull(v, "no_retest", "c1.miss_shrank") })),
        predicted_direction: directionKey ? optional(directionKey, (v) => parseCount(v, `c1.${directionKey}`)) : null,
        direction_key: directionKey,
        error: optional("error", (v) => parseError(v, "c1.error")),
        play_normally: optional("play_normally", (v) => ({
          of: count(v, "of", "c1.play_normally"),
          declined: count(v, "declined", "c1.play_normally"),
          false_alarms: Array.isArray(v.false_alarms) ? v.false_alarms.map((f) => String(f)) : [],
          no_answer: numOrNull(v, "no_answer", "c1.play_normally"),
        })),
        speed: optional("speed", (v) => ({ scored: v.scored === true, why: strOrNull(v.why) })),
        compliant_only: optional("compliant_only", (v) => ({
          trials: count(v, "trials", "c1.compliant_only"),
          miss_shrank: isObject(v.miss_shrank) ? parseCount(v.miss_shrank, "c1.compliant_only.miss_shrank") : null,
          error: isObject(v.error) ? parseError(v.error, "c1.compliant_only.error") : null,
        })),
        chain: optional("chain", (v) => ({
          verified: need(typeof v.verified === "boolean", v.verified as boolean, "c1.chain.verified", "true or false"),
          lines: numOrNull(v, "lines", "c1.chain"),
          last_hash: strOrNull(v.last_hash),
          checked_at: strOrNull(v.checked_at),
          log: strOrNull(v.log),
        })),
        trials,
        warnings,
      },
    };
  } catch (e) {
    if (!(e instanceof ResultsShapeError)) throw e;
    return { state: "invalid", reason: e.message, raw: value };
  }
}

// ---- the whole file ---------------------------------------------------------------------------------

/** Objects inside an entry that are entries of their own, written by another script. */
const NESTED: Record<string, string[]> = { c3: ["virtual_watch"], c5: ["vision"] };

export function parseResults(text: string): ParseOutcome {
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch (e) {
    return { ok: false, reason: `it is not valid JSON (${(e as Error).message})` };
  }
  if (!isObject(data)) return { ok: false, reason: "it should be a JSON object with one key per claim" };
  const label = strOrNull(data.label);
  const mock = data.mock === true || label?.toUpperCase() === "MOCK";
  const entries = new Map<string, Slot<Entry>>();
  let c1: Slot<C1> = { state: "missing" };
  for (const [key, value] of Object.entries(data)) {
    if (key === "mock" || key === "label") continue;
    if (key === "c1") {
      c1 = parseC1(value);
      continue;
    }
    if (key === "reference" && isObject(value)) {
      for (const [sub, v] of Object.entries(value)) entries.set(`reference.${sub}`, parseEntry(`reference.${sub}`, v));
      continue;
    }
    entries.set(key, parseEntry(key, value));
    for (const sub of NESTED[key] ?? []) {
      if (isObject(value) && value[sub] !== undefined) entries.set(`${key}.${sub}`, parseEntry(`${key}.${sub}`, value[sub]));
    }
  }
  return { ok: true, results: { mock, c1, entries } };
}

// ---- docs/showcase/CLAIMS.md ----------------------------------------------------------------------

export type ClaimBullet = { key: string | null; text: string; subs: string[] };
export type ClaimDoc = { id: string; title: string; bullets: ClaimBullet[] };

/** Each "## C<n> Title" section's top-level bullets ("- Target: ..."), split at the first colon when the part
 * before it is a short name. Sub-bullets are kept under their bullet. The page quotes them as written. */
export function parseClaimsDoc(markdown: string): ClaimDoc[] {
  const out: ClaimDoc[] = [];
  let current: ClaimDoc | null = null;
  for (const line of markdown.split(/\r?\n/)) {
    const heading = /^##\s+(C\d+)\s+(.+?)\s*$/.exec(line);
    if (heading) {
      current = { id: heading[1], title: heading[2], bullets: [] };
      out.push(current);
      continue;
    }
    if (/^#{1,2}\s/.test(line)) {
      current = null;
      continue;
    }
    if (!current) continue;
    const top = /^- (.*)$/.exec(line);
    if (top) {
      const split = /^([A-Z][\w ]{0,30}?):\s+(.*)$/.exec(top[1]);
      current.bullets.push(split ? { key: split[1], text: split[2], subs: [] } : { key: null, text: top[1], subs: [] });
      continue;
    }
    const sub = /^\s{2,}- (.*)$/.exec(line);
    const last = current.bullets.at(-1);
    if (sub && last) last.subs.push(sub[1]);
  }
  return out;
}

export function bullet(doc: ClaimDoc | undefined, key: string): ClaimBullet | null {
  return doc?.bullets.find((b) => b.key?.toLowerCase() === key.toLowerCase()) ?? null;
}

/** "Wed 9 Dec" from a sentence such as C1's "The test: 20 blind trials ... on Wed 9 Dec.", or null. */
export function dayIn(text: string | null | undefined): string | null {
  const m = /\b(Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b/.exec(text ?? "");
  return m ? `${m[1]} ${m[2]} ${m[3]}` : null;
}

// ---- wording for numbers (formatting only: the value is the file's) -----------------------------

/** A chance as "1 in 4" when it is exactly one over a whole number, else as a percentage. */
export function chanceWords(chance: number): string {
  const n = 1 / chance;
  return chance > 0 && Math.abs(n - Math.round(n)) < 1e-9 ? `1 in ${Math.round(n)}` : percent(chance);
}

/** 0.332 -> "33%", 0.0384 -> "3.8%": whole percent, one decimal below 10%. */
export function percent(share: number): string {
  const p = share * 100;
  if (p !== 0 && Math.abs(p) < 10) return `${Number(p.toFixed(1))}%`;
  return `${Math.round(p)}%`;
}

/** A number as the file holds it, except a long float (more than 4 decimals) is cut to 3 significant figures:
 * 0.14835089764666265 -> "0.148". The raw view on the page keeps every digit. */
export function shown(value: number): string {
  const text = String(value);
  const decimals = text.split(".")[1]?.length ?? 0;
  return decimals > 4 && !text.includes("e") ? String(Number(value.toPrecision(3))) : text;
}

/** A p-value as written, saying what a rounded 0 means (the writers round p to 4 places). */
export function pWords(p: number): string {
  return p === 0 ? "below 0.0001 (written as 0)" : shown(p);
}

/** A change as written, signed: 14.3 -> "+14.3", -2 -> "−2", 0 -> "0". */
export function signed(value: number): string {
  if (value > 0) return `+${value}`;
  if (value < 0) return `−${Math.abs(value)}`;
  return "0";
}

/** The first characters of a hash, enough to find the line in the log. */
export function shortHash(hash: string, n = 10): string {
  return hash.slice(0, n);
}

/** Plain words for a trial condition. */
export const CONDITION_WORDS: Record<Condition, string> = {
  late: "Late contact",
  early: "Early contact",
  open: "Open face",
  closed: "Closed face",
  normal: "Play normally",
};
