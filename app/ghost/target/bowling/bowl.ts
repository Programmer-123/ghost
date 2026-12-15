// Bowling target mode's plain logic: the pitch, the length and line presets, keeping a zone on the pitch, what the
// page remembers in this browser, and the `bowling:` snippet for session.yaml. No React, so bowl.test.ts can run it.
// The snippet's format is the one services/bowltarget/targets.py reads; its tests parse a copy of the snippet and
// check that these presets and pitch sizes are the same as its own. Every number here is a setting the bowler
// chooses (ASSUMED), never a measurement.

/** The pitch in metres (MCC Laws): stumps to stumps, half its width, the popping and return creases, the wicket. */
export const PITCH_LENGTH_M = 20.12;
export const PITCH_HALF_WIDTH_M = 1.525;
export const POPPING_M = 1.22;
export const RETURN_HALF_M = 1.32;
export const WICKET_HALF_M = 0.1143;
/** The centre of an outer stump from the middle stump (drawing only). */
export const STUMP_X_M = 0.0968;
/** The page keeps a zone this close to the batter's stumps: the diagram shows the pitch from them to here. */
export const MAX_LENGTH_M = 13;
/** A line edge at most this far either side of the middle-stump line (the pitch's edge). */
export const MAX_LINE_M = 1.5;
/** The narrowest band the page allows, along and across. */
export const MIN_LENGTH_BAND_M = 0.2;
export const MIN_LINE_BAND_M = 0.04;
/** Arrow keys move the zone this far (Shift: five times as far). */
export const STEP_LENGTH_M = 0.1;
export const STEP_LINE_M = 0.02;

export type Hand = "right" | "left";
export type Side = "over" | "round";
export type Band = { from: number; to: number };
export type Preset = { id: string; name: string; detail: string } & Band;

/** Lengths from the batter's stumps. Written down before any session from common coaching words: ASSUMED. */
export const LENGTH_PRESETS: readonly Preset[] = [
  { id: "yorker", name: "Yorker", detail: "At the batter's feet", from: 0.4, to: 2.0 },
  { id: "full", name: "Full", detail: "Driving length", from: 2.5, to: 4.5 },
  { id: "good", name: "Good length", detail: "Where the batter can't decide", from: 6.0, to: 8.0 },
  { id: "short", name: "Short", detail: "Back of a length and shorter", from: 9.0, to: 11.0 },
] as const;

/** Lines to the batter's off side of the middle-stump line (+ off, - leg): ASSUMED. */
export const LINE_PRESETS: readonly Preset[] = [
  { id: "off", name: "Off-stump channel", detail: "Just inside off stump to a foot outside it", from: 0.1, to: 0.4 },
  { id: "middle", name: "Middle", detail: "At the stumps", from: -0.11, to: 0.11 },
  { id: "leg", name: "Leg stump", detail: "On leg stump", from: -0.2, to: 0.0 },
] as const;

export type Target = {
  /** The block's name, as the label page tags each delivery with it. */
  name: string;
  /** From the batter's stumps, metres. */
  length_from_m: number;
  length_to_m: number;
  /** From the middle-stump line, metres: + to this block's batter's off side, - to the leg side. */
  line_from_m: number;
  line_to_m: number;
  batter: Hand;
};

export type Saved = { blocks: Target[]; current: number; arm: Hand; side: Side };

export const STORAGE_KEY = "ghost.bowltarget.v1";
export const NAME_MAX = 24;

const round2 = (v: number) => Math.round(v * 100) / 100;
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const fmt = (v: number) => v.toFixed(2);

/** +1 when the off side is the bowler's right (a left-hand batter), -1 when it is the bowler's left. */
export function offSign(batter: Hand): 1 | -1 {
  return batter === "right" ? -1 : 1;
}

function band(from: number, to: number, lo: number, hi: number, min: number): Band {
  let a = clamp(Math.min(from, to), lo, hi - min);
  let b = clamp(Math.max(from, to), lo + min, hi);
  if (b - a < min) {
    if (a + min <= hi) b = a + min;
    else a = b - min;
  }
  return { from: round2(a), to: round2(b) };
}

/** A zone kept on the pitch: edges in order, at least the narrowest band, rounded to the centimetre. */
export function onPitch(t: Target): Target {
  const l = band(t.length_from_m, t.length_to_m, 0, MAX_LENGTH_M, MIN_LENGTH_BAND_M);
  const n = band(t.line_from_m, t.line_to_m, -MAX_LINE_M, MAX_LINE_M, MIN_LINE_BAND_M);
  return { ...t, length_from_m: l.from, length_to_m: l.to, line_from_m: n.from, line_to_m: n.to };
}

/** The zone moved so its centre is here (length from the stumps, line to the off side), its size kept. */
export function moveTo(t: Target, length_m: number, off_m: number): Target {
  const hl = (t.length_to_m - t.length_from_m) / 2;
  const hn = (t.line_to_m - t.line_from_m) / 2;
  const cl = clamp(length_m, hl, MAX_LENGTH_M - hl);
  const cn = clamp(off_m, -MAX_LINE_M + hn, MAX_LINE_M - hn);
  return onPitch({ ...t, length_from_m: cl - hl, length_to_m: cl + hl, line_from_m: cn - hn, line_to_m: cn + hn });
}

/** One edge set by hand; the other edge moves only when it has to, to keep the band in order. */
export function setEdge(t: Target, key: "length_from_m" | "length_to_m" | "line_from_m" | "line_to_m", v: number): Target {
  if (!Number.isFinite(v)) return t;
  const next = { ...t, [key]: v };
  const length = key.startsWith("length");
  const min = length ? MIN_LENGTH_BAND_M : MIN_LINE_BAND_M;
  const [lo, hi] = length ? (["length_from_m", "length_to_m"] as const) : (["line_from_m", "line_to_m"] as const);
  if (next[hi] - next[lo] < min) {
    if (key === lo) next[hi] = next[lo] + min;
    else next[lo] = next[hi] - min;
  }
  return onPitch(next);
}

const same = (a: number, b: number) => Math.abs(a - b) < 1e-9;

/** The preset this zone's length (or line) is, if any. */
export function lengthPreset(t: Target): Preset | undefined {
  return LENGTH_PRESETS.find((p) => same(p.from, t.length_from_m) && same(p.to, t.length_to_m));
}
export function linePreset(t: Target): Preset | undefined {
  return LINE_PRESETS.find((p) => same(p.from, t.line_from_m) && same(p.to, t.line_to_m));
}

/** A line edge in words: "0.40 m off side", "0.20 m leg side" or "the middle-stump line". */
export function sideWords(v: number): string {
  if (Math.abs(v) < 0.005) return "the middle-stump line";
  return `${fmt(Math.abs(v))} m ${v > 0 ? "off" : "leg"} side`;
}

const LENGTH_WORDS: Record<string, string> = { yorker: "yorker", full: "full", good: "good length", short: "short" };
const LINE_WORDS: Record<string, string> = { off: "off-stump channel", middle: "middle (at the stumps)", leg: "leg stump" };

/** The zone in words, every number as the snippet writes it (the same words as `python -m bowltarget check`). */
export function describe(t: Target): string {
  const l = lengthPreset(t);
  const n = linePreset(t);
  const len = `${l ? LENGTH_WORDS[l.id] : "your own length"}, ${fmt(t.length_from_m)} m to ${fmt(t.length_to_m)} m from the batter's stumps`;
  const line = `${n ? LINE_WORDS[n.id] : "your own line"}, from ${sideWords(t.line_from_m)} to ${sideWords(t.line_to_m)}`;
  return `${len}; ${line} (to a ${t.batter}-hand batter)`;
}

/** The bowler in words: which side is off as they run in. */
export function bowlerWords(arm: Hand, side: Side, batter: Hand): string {
  const hand = offSign(batter) < 0 ? "left" : "right";
  return `${arm === "right" ? "Right" : "Left"}-arm ${side} the wicket to a ${batter}-hand batter: the off side is on your ${hand} as you run in`;
}

/** A block name the snippet and the label page can carry: no line breaks, quotes or slashes, at most NAME_MAX. */
export function cleanName(name: string): string {
  return name
    .replace(/[\r\n\t]+/g, " ")
    .replace(/["\\/]/g, "")
    .trim()
    .slice(0, NAME_MAX);
}

/** A YAML key for a block name: bare when it is plain words, else double-quoted. */
function yamlKey(name: string): string {
  if (/^[A-Za-z][A-Za-z0-9_-]*$/.test(name) && !/^(true|false|yes|no|on|off|null|y|n)$/i.test(name)) return name;
  return `"${name}"`;
}

/** The `bowling:` snippet for session.yaml, one entry per named block (the last one wins for a repeated name).
 * The session's batter is the first block's; a block bowled to the other batter says so under its own name. */
export function toYaml(s: Saved): string {
  const byName = new Map<string, Target>();
  for (const t of s.blocks) {
    const name = cleanName(t.name);
    if (name) byName.set(name, t);
  }
  if (byName.size === 0) return "";
  const batter = byName.values().next().value?.batter ?? "right";
  const lines = ["bowling:", `  bowler_arm: ${s.arm}`, `  bowling_side: ${s.side}`, `  batter: ${batter}`, "  targets:"];
  for (const [name, t] of byName) {
    lines.push(
      `    ${yamlKey(name)}:`,
      `      length_from_m: ${fmt(t.length_from_m)}`,
      `      length_to_m: ${fmt(t.length_to_m)}`,
      `      line_from_m: ${fmt(t.line_from_m)}`,
      `      line_to_m: ${fmt(t.line_to_m)}`,
    );
    if (t.batter !== batter) lines.push(`      batter: ${t.batter}`);
  }
  return lines.join("\n") + "\n";
}

export function fromPresets(name: string, length: Preset, line: Preset, batter: Hand): Target {
  return { name, length_from_m: length.from, length_to_m: length.to, line_from_m: line.from, line_to_m: line.to, batter };
}

export const EMPTY: Saved = {
  blocks: [fromPresets("good-length", LENGTH_PRESETS[2], LINE_PRESETS[0], "right")],
  current: 0,
  arm: "right",
  side: "over",
};

function isNum(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

/** What the page remembers, read back safely: anything unreadable gives the starting state. */
export function parseSaved(raw: string | null): Saved {
  if (!raw) return EMPTY;
  try {
    const v: unknown = JSON.parse(raw);
    if (typeof v !== "object" || v === null) return EMPTY;
    const o = v as Record<string, unknown>;
    const blocks = Array.isArray(o.blocks)
      ? o.blocks.flatMap((b): Target[] => {
          if (typeof b !== "object" || b === null) return [];
          const r = b as Record<string, unknown>;
          if (typeof r.name !== "string" || !isNum(r.length_from_m) || !isNum(r.length_to_m) || !isNum(r.line_from_m) || !isNum(r.line_to_m)) return [];
          const batter: Hand = r.batter === "left" ? "left" : "right";
          return [onPitch({ name: cleanName(r.name), length_from_m: r.length_from_m, length_to_m: r.length_to_m, line_from_m: r.line_from_m, line_to_m: r.line_to_m, batter })];
        })
      : [];
    if (blocks.length === 0) return EMPTY;
    const current = isNum(o.current) ? clamp(Math.round(o.current), 0, blocks.length - 1) : 0;
    return { blocks, current, arm: o.arm === "left" ? "left" : "right", side: o.side === "round" ? "round" : "over" };
  } catch {
    return EMPTY;
  }
}

/** The next free block name (B1, B2, ...). */
export function nextName(blocks: readonly Target[]): string {
  const taken = new Set(blocks.map((b) => b.name));
  for (let i = 1; ; i++) if (!taken.has(`B${i}`)) return `B${i}`;
}
