// Which results.json keys get a card on /ghost/evidence, the figures each card picks out, and the scripts
// that write them. Pure data, so results.test.ts can check every figure path against a filled fixture.
// A figure is shown only when its value is in the file; the card's raw view shows everything else.

import { at, chanceWords, isObject, percent, pWords, shown, type Entry, type Json } from "./results";

export type FigureKind = "number" | "percent" | "chance" | "p" | "interval" | "interval-percent" | "bool" | "text";

export type FigureSpec = {
  label: string;
  /** Path inside the entry, e.g. "blind_check.checked". */
  path: string;
  kind?: FigureKind;
  /** For "N of M": the path of M. */
  of?: string;
  unit?: string;
};

export type SubSpec = { key: string; title: string; scripts: string[]; figures: FigureSpec[] };

export type CardSpec = {
  /** The results.json key, e.g. "c3". */
  key: string;
  /** "C3", or a short tag for entries that aren't one of the six claims. */
  tag: string;
  /** Used when CLAIMS.md has no title for it. */
  title: string;
  /** For an entry that isn't one of the six claims: what it is, in place of a target. */
  about?: string;
  scripts: string[];
  figures: FigureSpec[];
  subs: SubSpec[];
};

/** The five claims after C1, then the vision eval, in the order the page shows them. */
export const CLAIM_CARDS: CardSpec[] = [
  { key: "c2", tag: "C2", title: "Measured, not assumed", scripts: [], figures: [], subs: [] },
  {
    key: "c3",
    tag: "C3",
    title: "Three sensors, one moment",
    scripts: ["scripts/sync_report.py", "scripts/rehearsal_report.py"],
    figures: [
      { label: "Watch-to-phone timing error on the bench, rms", path: "sync_rms_ms_bench", unit: "ms" },
      { label: "Worst bench error", path: "sync_worst_ms_bench", unit: "ms" },
      { label: "Claps matched on the bench", path: "bench_events" },
      { label: "Home rehearsal timing error, rms", path: "sync_rms_ms_home", unit: "ms" },
      { label: "Claps at home", path: "home_claps" },
      { label: "Prediction error with and without the watch", path: "with_without_watch_result", kind: "text" },
    ],
    subs: [
      {
        key: "c3.virtual_watch",
        title: "The skeleton's virtual watch against the real one",
        scripts: ["scripts/virtual_watch_check.py"],
        figures: [
          { label: "Median turn-rate correlation", path: "median_correlation" },
          { label: "Hits checked", path: "n_hits" },
          { label: "Median peak-time difference", path: "median_peak_dt_ms", unit: "ms" },
          { label: "Video arm angles trusted", path: "trusted", kind: "bool" },
        ],
      },
    ],
  },
  { key: "c4", tag: "C4", title: "It learned from my swings", scripts: ["scripts/model_report.py"], figures: [], subs: [] },
  {
    key: "c5",
    tag: "C5",
    title: "Claude runs the session",
    scripts: ["scripts/agent_eval.py"],
    figures: [
      { label: "Agent turns counted (real API, real hit table)", path: "turns" },
      { label: "Sentences with numbers hand-checked", path: "blind_check.checked", of: "blind_check.sentences" },
      { label: "Wrong numbers found by hand", path: "blind_check.wrong" },
      { label: "First drafts the number checker sent back", path: "first_draft.catch_rate", kind: "percent" },
      { label: "Declined when no change was backed", path: "declines.declined_when_nothing_backed", of: "declines.nothing_backed" },
      { label: "Unsourced numbers shown", path: "shown_recheck.unsourced" },
    ],
    subs: [
      {
        key: "c5.vision",
        title: "Watch both, then check",
        scripts: ["services/coach/watch_both.py"],
        figures: [
          { label: "Differences the measurement supported", path: "supported", of: "proposed" },
          { label: "Not supported", path: "not_supported" },
          { label: "Can't be measured", path: "cannot_measure" },
          { label: "Live looks", path: "looks" },
        ],
      },
    ],
  },
  {
    key: "c6",
    tag: "C6",
    title: "It works every time",
    scripts: ["scripts/reliability_count.py"],
    figures: [],
    subs: [
      {
        key: "vision_qa",
        title: "Tracking check by eye",
        scripts: ["services/coach/vision_check.py"],
        figures: [
          { label: "Hand-fixed hits it caught", path: "caught", of: "of" },
          { label: "Good hits flagged by mistake", path: "false_flags", of: "of_good" },
          { label: "Mode", path: "mode", kind: "text" },
        ],
      },
    ],
  },
  {
    key: "vision_eval",
    tag: "Vision eval",
    title: "The instruction, told from contact sheets alone",
    scripts: ["scripts/vision_eval.py"],
    figures: [
      { label: "Trials named right", path: "right", of: "of" },
      { label: "Chance", path: "chance", kind: "chance" },
      { label: "Wilson 95% interval", path: "wilson_95", kind: "interval-percent" },
      { label: "p, guessing does at least this well", path: "p_value", kind: "p" },
      { label: "Answered (the rest count as wrong)", path: "answered" },
    ],
    subs: [],
  },
];

/** Entries shown under "Also in results.json", with what they are. */
export const OTHER_CARDS: CardSpec[] = [
  {
    key: "reference.speed_split",
    tag: "Reference",
    title: "How much of the speed gap goes with the forearm's turn",
    about:
      "The ball-speed gap between your clean hits and the reference player's, as ln(mean speed, reference over you), split into the forearm's peak turn rate and the rest, each with an 80% bootstrap range. A split of a ratio, not a cause.",
    scripts: ["services/reference/speed_split.py"],
    figures: [
      { label: "Your clean hits used", path: "groups.you" },
      { label: "Reference clean hits used", path: "groups.reference" },
      { label: "Speed gap, ln(reference over you)", path: "total.value" },
      { label: "Its 80% range", path: "total.range80", kind: "interval" },
      { label: "Share that goes with the turn rate", path: "share_turn.value", kind: "percent" },
      { label: "Its 80% range", path: "share_turn.range80", kind: "interval-percent" },
    ],
    subs: [],
  },
];

/** Keys every card above already covers, so they don't get a plain card too. */
export const COVERED = new Set<string>([
  "c1",
  "eyes_vs_instruments", // its own section under C1 (eyes-section.tsx)
  ...CLAIM_CARDS.flatMap((c) => [c.key, ...c.subs.map((s) => s.key)]),
  ...OTHER_CARDS.map((c) => c.key),
  "model_card", // has its own section: model-card-section.tsx
  // "Assumed against measured" has its own section (physics-check-section.tsx), so it gets no plain card.
  "physics_check",
]);

/** One figure as text, or null when the file doesn't have it (null in the file reads "none yet"). */
export function figureText(raw: Json, spec: FigureSpec): string | null {
  const v = at(raw, spec.path);
  if (v === undefined) return null;
  if (v === null) return "none yet";
  const unit = spec.unit ? ` ${spec.unit}` : "";
  switch (spec.kind ?? "number") {
    case "text":
      return typeof v === "string" ? v : null;
    case "bool":
      return typeof v === "boolean" ? (v ? "Yes" : "No") : null;
    case "percent":
      return typeof v === "number" ? percent(v) : null;
    case "chance":
      return typeof v === "number" ? chanceWords(v) : null;
    case "p":
      return typeof v === "number" ? pWords(v) : null;
    case "interval":
    case "interval-percent": {
      if (!Array.isArray(v) || v.length !== 2 || typeof v[0] !== "number" || typeof v[1] !== "number") return null;
      const f = spec.kind === "interval" ? shown : percent;
      return `${f(v[0])} to ${f(v[1])}${unit}`;
    }
    default: {
      if (typeof v !== "number") return null;
      if (spec.of) {
        const of = at(raw, spec.of);
        return typeof of === "number" ? `${shown(v)} of ${shown(of)}${unit}` : `${shown(v)}${unit}`;
      }
      return `${shown(v)}${unit}`;
    }
  }
}

/** For an entry no card knows: its top-level numbers and yes/no fields, as the file names them. */
export function plainFigures(entry: Entry, limit = 8): FigureSpec[] {
  const skip = new Set(["alpha"]);
  return Object.entries(entry.raw)
    .filter(([k, v]) => !skip.has(k) && (typeof v === "number" || typeof v === "boolean") && !isObject(v))
    .slice(0, limit)
    .map(([k, v]) => ({ label: k.replaceAll("_", " "), path: k, kind: typeof v === "boolean" ? "bool" : "number" }));
}
