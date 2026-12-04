// Data for the "What if" slider on the front-wall panel. Pure functions, no React. Nothing here predicts
// anything: the service (services/model/whatif.py) asks the coach's own fix finder for one fix at one size
// and answers with the hits' MEASURED wall point, the PREDICTED one and its range. This file checks that
// JSON before anything is drawn, finds the coach's own pick in a transcript, and words a size.
//
//   GET  /api/whatif/options[?block=…|?hit_id=…&hit_id=…]   -> WhatIfOptions
//   POST /api/whatif {fix, share | size, block | hit_ids}   -> WhatIfResult
//
// A refusal comes back as {detail: {refused: true, kind, why}}: a blind or trial session (403), or a size
// outside the player's own range (422). The page shows the reason; it never works a number out itself.

import { isQuantity, words, type Transcript } from "./agent-events";

/** One fix as the slider can ask for it on these hits, or why it can't. */
export type WhatIfFix = {
  fix: string;
  column: string | null;
  unit: string | null;
  /** +1 when a positive size raises the column, -1 when it lowers it. */
  sign: number;
  available: boolean;
  why: string | null;
  /** The hits' median of the column now. */
  now: number | null;
  /** The player's own range of the column: its 10th and 90th percentile. */
  own_range: [number, number] | null;
  /** How far the column can change that way before it leaves the own range, in the column's unit. */
  room: number | null;
};

export type WhatIfOptions = {
  session: string;
  mock: boolean;
  /** MEASURED, or MOCK for the made-up fixture table. */
  data_label: string;
  /** "RULES, not learned", or the learned model's own line. */
  basis: string;
  learned: boolean;
  /** The block the hits came from, or null when hit ids were given. */
  block: string | null;
  hit_ids: string[];
  blocks: { block: string; hits: number }[];
  fixes: WhatIfFix[];
};

export type Percentiles = { p10: number; p50: number; p90: number };

export type WhatIfResult = {
  session: string;
  mock: boolean;
  data_label: string;
  basis: string;
  learned: boolean;
  /** What the prediction rests on, e.g. the ASSUMED ratio's sentence on RULES. */
  model: string | null;
  fix: string;
  block: string | null;
  hit_ids: string[];
  hits_used: string[];
  left_out: { hit_id: string; why: string }[];
  change: {
    column: string;
    unit: string;
    sign: number;
    /** Positive, in the column's unit. */
    size: number;
    /** The size as a share of the room, above 0 and at most 1. */
    share: number;
    room: number;
    now: number;
    after: number;
    own_range: [number, number];
    method: string | null;
    also_changes: Record<string, number>;
  };
  /** The mean of the used hits' own wall points: MEASURED, or MOCK. */
  measured: { wall_x_m: number; wall_y_m: number; miss_cm: number; label: string; hits: number };
  predicted: {
    wall_x_m: number;
    wall_y_m: number;
    miss_cm: number;
    label: "PREDICTED";
    range: { wall_x_m: Percentiles; wall_y_m: Percentiles; basis: string | null };
  };
  /**
   * How much closer to the target, cm. Negative = further away. Learned: the 10th, 50th and 90th percentile.
   * RULES: the lowest of the three mean gains, the median and the 90th percentile (coach/rules_fix.py).
   */
  gain_cm: { low: number; middle: number; high: number; hits: number };
  retest: { detectable_cm: number; balls_before: number; balls_after: number; beats_noise: boolean; noise_label: string } | null;
};

/** What the front wall draws for the slider (what-if-marks.tsx): positions from the forehand side wall, m. */
export type WhatIfMark = {
  measured: { wall_x_m: number; wall_y_m: number; label: string; hits: number };
  predicted: { wall_x_m: number; wall_y_m: number };
  /** 10th and 90th percentile of the PREDICTED point, across and up. */
  range: { x: [number, number]; y: [number, number] };
  /** True while a newer answer is on its way: the marks are drawn faded. */
  stale: boolean;
};

export type WhatIfLoad<T> =
  | { kind: "ready"; value: T }
  /** The service won't answer, and says why. `refusal` is its kind: blind, range, fix, hits or data. */
  | { kind: "refused"; why: string; refusal: string }
  | { kind: "offline" }
  | { kind: "none"; reason: string };

/** Which hits the slider works on. */
export type HitsPick = { kind: "last" } | { kind: "block"; block: string } | { kind: "ids"; hit_ids: string[] };

function isRecord(x: unknown): x is Record<string, unknown> {
  return typeof x === "object" && x !== null && !Array.isArray(x);
}

function num(x: unknown): number | null {
  return typeof x === "number" && Number.isFinite(x) ? x : null;
}

function text(x: unknown): string | null {
  return typeof x === "string" && x !== "" ? x : null;
}

function strings(x: unknown): string[] {
  return Array.isArray(x) ? x.filter((v): v is string => typeof v === "string" && v !== "") : [];
}

function pair(x: unknown): [number, number] | null {
  if (!Array.isArray(x) || x.length !== 2) return null;
  const a = num(x[0]);
  const b = num(x[1]);
  return a === null || b === null ? null : [a, b];
}

function percentiles(x: unknown): Percentiles | null {
  if (!isRecord(x)) return null;
  const p10 = num(x.p10);
  const p50 = num(x.p50);
  const p90 = num(x.p90);
  return p10 === null || p50 === null || p90 === null ? null : { p10, p50, p90 };
}

function parseFix(x: unknown): WhatIfFix | null {
  if (!isRecord(x) || typeof x.fix !== "string" || x.fix === "") return null;
  const room = num(x.room);
  const range = pair(x.own_range);
  const column = text(x.column);
  // A fix is offered only with everything the slider needs: its column, its unit's room and the own range.
  const available = x.available === true && column !== null && room !== null && room > 0 && range !== null;
  return {
    fix: x.fix,
    column,
    unit: text(x.unit),
    sign: num(x.sign) ?? 0,
    available,
    why: available ? null : (text(x.why) ?? "the service gave no room for it"),
    now: num(x.now),
    own_range: range,
    room,
  };
}

/** The /whatif/options answer, or null when it isn't one. Only answers labelled PREDICTED count. */
export function parseOptions(x: unknown): WhatIfOptions | null {
  if (!isRecord(x) || typeof x.session !== "string" || x.label !== "PREDICTED" || !Array.isArray(x.fixes)) return null;
  const basis = text(x.basis);
  // The page never makes up a label: a table that isn't MOCK must come with the service's own.
  const dataLabel = x.mock === true ? "MOCK" : text(x.data_label);
  if (basis === null || dataLabel === null) return null;
  return {
    session: x.session,
    mock: x.mock === true,
    data_label: dataLabel,
    basis,
    learned: x.learned === true,
    block: text(x.block),
    hit_ids: strings(x.hit_ids),
    blocks: Array.isArray(x.blocks)
      ? x.blocks.flatMap((b) => (isRecord(b) && typeof b.block === "string" && num(b.hits) !== null ? [{ block: b.block, hits: b.hits as number }] : []))
      : [],
    fixes: x.fixes.map(parseFix).filter((f): f is WhatIfFix => f !== null),
  };
}

/**
 * The /whatif answer, or null when it isn't one. The ball after the fix must be labelled PREDICTED by the
 * service, and every number the page shows must be there: a half answer is never drawn.
 */
export function parseResult(x: unknown): WhatIfResult | null {
  if (!isRecord(x) || x.available !== true || x.label !== "PREDICTED" || typeof x.session !== "string" || typeof x.fix !== "string") return null;
  const basis = text(x.basis);
  const change = isRecord(x.change) ? x.change : null;
  const measured = isRecord(x.measured) ? x.measured : null;
  const predicted = isRecord(x.predicted) ? x.predicted : null;
  const gain = isRecord(x.gain_cm) ? x.gain_cm : null;
  if (!basis || !change || !measured || !predicted || !gain || predicted.label !== "PREDICTED") return null;
  const range = isRecord(predicted.range) ? predicted.range : null;
  const rx = percentiles(range?.wall_x_m);
  const ry = percentiles(range?.wall_y_m);
  const own = pair(change.own_range);
  const column = text(change.column);
  const c = { size: num(change.size), share: num(change.share), room: num(change.room), now: num(change.now), after: num(change.after) };
  const m = { x: num(measured.wall_x_m), y: num(measured.wall_y_m), miss: num(measured.miss_cm), hits: num(measured.hits) };
  const p = { x: num(predicted.wall_x_m), y: num(predicted.wall_y_m), miss: num(predicted.miss_cm) };
  const g = { low: num(gain.low), middle: num(gain.middle), high: num(gain.high), hits: num(gain.hits) };
  if (!rx || !ry || !own || !column) return null;
  if (c.size === null || c.share === null || c.room === null || c.now === null || c.after === null) return null;
  if (m.x === null || m.y === null || m.miss === null || m.hits === null || p.x === null || p.y === null || p.miss === null) return null;
  if (g.low === null || g.middle === null || g.high === null) return null;
  const mock = x.mock === true;
  // Labels are the service's, never the page's guess. A MOCK table's wall points are MOCK whatever it says.
  const dataLabel = mock ? "MOCK" : text(x.data_label);
  const measuredLabel = mock ? "MOCK" : text(measured.label);
  if (dataLabel === null || measuredLabel === null) return null;
  const retest = isRecord(x.retest) ? x.retest : null;
  const r = { detectable: num(retest?.detectable_cm), before: num(retest?.balls_before), after: num(retest?.balls_after), label: text(retest?.noise_label) };
  const also: Record<string, number> = {};
  if (isRecord(change.also_changes)) {
    for (const [k, v] of Object.entries(change.also_changes)) if (num(v) !== null) also[k] = v as number;
  }
  return {
    session: x.session,
    mock,
    data_label: dataLabel,
    basis,
    learned: x.learned === true,
    model: text(x.model),
    fix: x.fix,
    block: text(x.block),
    hit_ids: strings(x.hit_ids),
    hits_used: strings(x.hits_used),
    left_out: Array.isArray(x.left_out)
      ? x.left_out.flatMap((h) => (isRecord(h) && typeof h.hit_id === "string" ? [{ hit_id: h.hit_id, why: text(h.why) ?? "left out" }] : []))
      : [],
    change: {
      column,
      unit: text(change.unit) ?? "",
      sign: num(change.sign) ?? 0,
      size: c.size,
      share: c.share,
      room: c.room,
      now: c.now,
      after: c.after,
      own_range: own,
      method: text(change.method),
      also_changes: also,
    },
    measured: { wall_x_m: m.x, wall_y_m: m.y, miss_cm: m.miss, label: measuredLabel, hits: m.hits },
    predicted: { wall_x_m: p.x, wall_y_m: p.y, miss_cm: p.miss, label: "PREDICTED", range: { wall_x_m: rx, wall_y_m: ry, basis: text(range?.basis) } },
    gain_cm: { low: g.low, middle: g.middle, high: g.high, hits: g.hits ?? m.hits },
    // The retest sentence is shown only with every number and the noise's label from the service.
    retest:
      retest && r.detectable !== null && r.before !== null && r.after !== null && r.label !== null
        ? { detectable_cm: r.detectable, balls_before: r.before, balls_after: r.after, beats_noise: retest.beats_noise === true, noise_label: r.label }
        : null,
  };
}

/** The marks the front wall draws for one answer. */
export function markOf(result: WhatIfResult, stale: boolean): WhatIfMark {
  const { wall_x_m: rx, wall_y_m: ry } = result.predicted.range;
  return {
    measured: { wall_x_m: result.measured.wall_x_m, wall_y_m: result.measured.wall_y_m, label: result.measured.label, hits: result.measured.hits },
    predicted: { wall_x_m: result.predicted.wall_x_m, wall_y_m: result.predicted.wall_y_m },
    range: { x: [rx.p10, rx.p90], y: [ry.p10, ry.p90] },
    stale,
  };
}

// ---- asking the service ---------------------------------------------------------------------------

function refusalOf(body: unknown): { why: string; refusal: string } | null {
  const detail = isRecord(body) ? body.detail : null;
  if (!isRecord(detail) || detail.refused !== true) return null;
  return { why: text(detail.why) ?? "the service refused", refusal: text(detail.kind) ?? "refused" };
}

function detailText(body: unknown): string | null {
  if (!isRecord(body)) return null;
  if (typeof body.detail === "string") return body.detail;
  if (Array.isArray(body.detail)) return "the request wasn't one the service accepts";
  return typeof body.error === "string" ? body.error : null;
}

async function ask<T>(url: string, init: RequestInit | undefined, parse: (x: unknown) => T | null, what: string): Promise<WhatIfLoad<T>> {
  let status: number;
  let body: unknown;
  try {
    const res = await fetch(url, { cache: "no-store", ...init });
    status = res.status;
    body = await res.json().catch(() => null);
  } catch {
    return { kind: "offline" };
  }
  if (status === 502 || status === 504) return { kind: "offline" };
  const refused = refusalOf(body);
  if (refused) return { kind: "refused", ...refused };
  if (status === 404 || status === 405) return { kind: "none", reason: "this copy of the service has no /whatif route yet: restart it from the latest code" };
  if (status !== 200) return { kind: "none", reason: detailText(body) ?? `the service answered ${status}` };
  const value = parse(body);
  return value ? { kind: "ready", value } : { kind: "none", reason: `the service's answer wasn't ${what}` };
}

export function pickKey(pick: HitsPick): string {
  return pick.kind === "last" ? "last" : pick.kind === "block" ? `block:${pick.block}` : `ids:${pick.hit_ids.join(",")}`;
}

export function fetchOptions(pick: HitsPick): Promise<WhatIfLoad<WhatIfOptions>> {
  const query = new URLSearchParams();
  if (pick.kind === "block") query.set("block", pick.block);
  if (pick.kind === "ids") for (const id of pick.hit_ids) query.append("hit_id", id);
  const search = query.toString();
  return ask(`/api/whatif/options${search ? `?${search}` : ""}`, undefined, parseOptions, "a list of fixes labelled PREDICTED");
}

/** One fix at one size. `amount` is a share of the room (above 0, at most 1) or the column change itself. */
export function fetchWhatIf(pick: HitsPick, fix: string, amount: { share: number } | { size: number }): Promise<WhatIfLoad<WhatIfResult>> {
  const hits = pick.kind === "block" ? { block: pick.block } : pick.kind === "ids" ? { hit_ids: pick.hit_ids } : {};
  return ask(
    "/api/whatif",
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ fix, ...amount, ...hits }) },
    parseResult,
    "a prediction labelled PREDICTED",
  );
}

// ---- the coach's own pick -------------------------------------------------------------------------

/** The fix the coach agent last chose (or, when it backed none, its top candidate), from its tools' results. */
export type FixChoice = {
  fix: string;
  /** The size the coach's tool gave, in the column's unit, or null. */
  size: number | null;
  unit: string | null;
  /** The hits the coach's finder or prediction worked on, or the one hit it showed. */
  hit_ids: string[];
  /** Which tool result it came from. "candidate": the finder's top candidate when it backed none. */
  via: "log_prediction" | "find_smallest_fix" | "candidate" | "show" | "simulate";
};

function get(x: unknown, ...path: string[]): unknown {
  let cur: unknown = x;
  for (const key of path) {
    if (!isRecord(cur)) return undefined;
    cur = cur[key];
  }
  return cur;
}

function sized(fix: unknown, size: unknown, hitIds: string[], via: FixChoice["via"]): FixChoice | null {
  if (typeof fix !== "string" || fix === "") return null;
  const q = isQuantity(size) && Number.isFinite(size.value) && size.value > 0 ? size : null;
  return { fix, size: q?.value ?? null, unit: q?.unit ?? null, hit_ids: hitIds, via };
}

/**
 * The most recent fix in a transcript: a logged prediction, the finder's recommended fix (else its top
 * candidate), or the fix on a show or simulate result. Its hits are the last finder or prediction call's
 * when there is one, since those are the hits the coach judged the fix on.
 */
export function latestFixChoice(state: Transcript): FixChoice | null {
  let choice: FixChoice | null = null;
  let finderHits: string[] | null = null;
  for (let t = state.turns.length - 1; t >= 0 && !(choice && finderHits); t -= 1) {
    const items = state.turns[t].items;
    for (let i = items.length - 1; i >= 0 && !(choice && finderHits); i -= 1) {
      const item = items[i];
      let found: FixChoice | null = null;
      if (item.kind === "show" && item.display.fix) {
        found = sized(item.display.fix.fix, item.display.fix.size, [item.display.hit_id], "show");
      } else if (item.kind === "tool" && item.status === "done") {
        const r = item.result;
        if (item.name === "log_prediction" && get(r, "logged") === true) {
          found = sized(get(r, "fix"), get(r, "size"), strings(item.input?.hit_ids), "log_prediction");
          if (found && !finderHits && found.hit_ids.length > 0) finderHits = found.hit_ids;
        } else if (item.name === "find_smallest_fix") {
          const ids = strings(get(r, "hit_ids"));
          const top = get(r, "candidates");
          found =
            sized(get(r, "recommended", "fix"), get(r, "recommended", "size"), ids, "find_smallest_fix") ??
            (Array.isArray(top) && top.length > 0 ? sized(get(top[0], "fix"), get(top[0], "size"), ids, "candidate") : null);
          if (!finderHits && ids.length > 0) finderHits = ids;
        } else if (item.name === "simulate" && get(r, "available") === true) {
          const hit = get(r, "hit_id");
          found = sized(get(r, "change", "fix"), get(r, "change", "size"), typeof hit === "string" ? [hit] : [], "simulate");
        }
      }
      if (found && !choice) choice = found;
    }
  }
  if (choice && finderHits) return { ...choice, hit_ids: finderHits };
  return choice && choice.hit_ids.length > 0 ? choice : null;
}

// ---- words --------------------------------------------------------------------------------------

const FIX_WORDS: Record<string, string> = {
  contact_forward: "Meet the ball further in front",
  contact_back: "Meet the ball further back",
  close_face: "Close the racket face",
  open_face: "Open the racket face",
  firm_wrist: "Keep the wrist firm",
  turn_shoulders_more: "Turn the shoulders more",
  turn_shoulders_less: "Turn the shoulders less",
  bend_elbow: "Bend the elbow more",
  straighten_elbow: "Straighten the elbow",
  close_stance: "Close the stance",
  hold_wrist_cock: "Hold the wrist cock",
};

/** "Meet the ball further back", or the fix id in words for a fix this page hasn't met. */
export function fixWords(fix: string): string {
  return FIX_WORDS[fix] ?? `${words(fix).charAt(0).toUpperCase()}${words(fix).slice(1)}`;
}

const SIZE_WORDS: Record<string, (amount: string) => string> = {
  contact_forward: (a) => `meet the ball ${a} further in front`,
  contact_back: (a) => `meet the ball ${a} further back`,
  close_face: (a) => `${a} more forearm roll, the face more closed`,
  open_face: (a) => `${a} less forearm roll, the face more open`,
  firm_wrist: (a) => `${a} less forearm roll, a firmer wrist`,
  turn_shoulders_more: (a) => `${a} more shoulder turn at contact`,
  turn_shoulders_less: (a) => `${a} less shoulder turn at contact`,
  bend_elbow: (a) => `the elbow ${a} more bent at contact`,
  straighten_elbow: (a) => `the elbow ${a} straighter at contact`,
  close_stance: (a) => `the stance ${a} more side-on`,
};

const one = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 1 });

/** A column amount for reading: metres as cm, degrees with the sign's symbol. Formatting only. */
export function formatAmount(value: number, unit: string): string {
  if (unit === "m") return `${one.format(value * 100)} cm`;
  if (unit === "deg") return `${one.format(value)}°`;
  return unit ? `${one.format(value)} ${unit}` : one.format(value);
}

/** The size in words: "meet the ball 4.7 cm further back". The number is the service's. */
export function sizeWords(fix: string, column: string, sign: number, size: number, unit: string): string {
  const amount = formatAmount(size, unit);
  return SIZE_WORDS[fix]?.(amount) ?? `${amount} ${sign < 0 ? "less" : "more"} ${words(column)}`;
}

/** The slider's steps: shares of the room left in the player's own range, in percent. */
export const SHARE_STEP = 5;
export const SHARE_MIN = 5;
export const SHARE_MAX = 100;

/** A share (0 to 1) as the nearest slider position, in percent. */
export function sharePosition(share: number): number {
  const pct = Math.round((share * 100) / SHARE_STEP) * SHARE_STEP;
  return Math.min(SHARE_MAX, Math.max(SHARE_MIN, pct));
}
