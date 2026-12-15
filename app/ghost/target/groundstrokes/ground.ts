// Target mode for tennis groundstrokes: the half court beyond the net, the presets, keeping a zone on the court,
// what the page remembers in this browser, and the `groundstrokes:` snippet for session.yaml. No React, so
// ground.test.ts can run it. The snippet is the one services/groundtarget/targets.py reads, the presets and words
// are its own (services/groundtarget/tests/test_targets.py reads this file and checks them), and the court numbers
// are services/serve/court.py's. The frame is the hitter's: side from the centre line (+ to your right as you face
// the net) and depth beyond the net.

/** The half court beyond the net in metres (ITF, to the lines' outer edges). */
export const COURT = { half_width_m: 4.115, doubles_half_m: 5.485, service_m: 6.4, baseline_m: 11.885 } as const;

export const STROKES = ["forehand", "backhand"] as const;
export const AIMS = ["cross", "line"] as const;
export const LENGTHS = ["deep", "back", "short"] as const;
export type Stroke = (typeof STROKES)[number];
export type Aim = (typeof AIMS)[number];
export type Length = (typeof LENGTHS)[number];
export type Hand = "right" | "left";

/** Each length's depth band beyond the net and where its side channel starts (targets.py LENGTHS, SIDE_FROM_M). */
export const LENGTH_PRESETS: Record<Length, { from_m: number; to_m: number; side_from_m: number; title: string; detail: string }> = {
  deep: { from_m: 6.4, to_m: 11.885, side_from_m: 0.5, title: "Deep", detail: "Past the service line" },
  back: { from_m: 8.885, to_m: 11.885, side_from_m: 0.5, title: "Deep band", detail: "The last 3 m before the baseline" },
  short: { from_m: 1.5, to_m: 5.0, side_from_m: 2.0, title: "Short angle", detail: "In front of the service line, out wide" },
};

export const AIM_WORDS: Record<Aim, string> = { cross: "cross-court", line: "down the line" };
export const LENGTH_WORDS: Record<Length, string> = {
  deep: "deep (past the service line)",
  back: "deep (the last 3 m)",
  short: "short angle",
};

export type Zone = { side_from_m: number; side_to_m: number; depth_from_m: number; depth_to_m: number };
export type Block = {
  /** The block's name: session.yaml's key, and by default the name of the block's clip. */
  name: string;
  stroke: Stroke;
  /** preset: aim and length; custom: the four numbers of `zone`. */
  mode: "preset" | "custom";
  aim: Aim;
  length: Length;
  /** The custom rectangle (kept while a preset is shown, so switching back finds it again). */
  zone: Zone;
};
export type Saved = { hand: Hand; blocks: Block[]; current: number };

export const STORAGE_KEY = "ghost.target.groundstrokes.v1";
export const NAME_MAX = 24;
/** Smallest zone along either axis (targets.py MIN_SIZE_M), and below which far-half shots are hard to call in. */
export const MIN_SIZE_M = 0.3;
export const WARN_SIZE_M = 0.92;
/** Arrow keys move the zone this far; with Shift, five times as far. */
export const STEP_M = 0.1;

const round2 = (v: number) => Math.round(v * 100) / 100;
const round3 = (v: number) => Math.round(v * 1000) / 1000;
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const fmt = (v: number) => v.toFixed(2);
/** A number as the snippet writes it: two decimals, three when the third is needed (11.885). */
export const yamlNum = (v: number) => (Math.abs(round3(v) - round2(v)) > 1e-9 ? round3(v).toFixed(3) : fmt(v));

/** -1 when cross-court is to the hitter's left (a right-hander's forehand, a left-hander's backhand), else +1. */
export function crossSign(stroke: Stroke, hand: Hand): 1 | -1 {
  return (stroke === "forehand") === (hand === "right") ? -1 : 1;
}

/** A preset's zone (targets.py preset_zone). */
export function presetZone(stroke: Stroke, hand: Hand, aim: Aim, length: Length): Zone {
  const s = crossSign(stroke, hand) * (aim === "cross" ? 1 : -1);
  const p = LENGTH_PRESETS[length];
  const a = s * p.side_from_m;
  const b = s * COURT.half_width_m;
  return { side_from_m: Math.min(a, b), side_to_m: Math.max(a, b), depth_from_m: p.from_m, depth_to_m: p.to_m };
}

/** The block's zone as judged. */
export function zoneOf(b: Block, hand: Hand): Zone {
  return b.mode === "preset" ? presetZone(b.stroke, hand, b.aim, b.length) : b.zone;
}

/** A custom zone kept on the court: in order, inside the singles lines, at least MIN_SIZE_M each way, to the cm
 * (the baseline stays exact). */
export function onCourt(z: Zone): Zone {
  const w = COURT.half_width_m;
  let s0 = clamp(Math.min(z.side_from_m, z.side_to_m), -w, w - MIN_SIZE_M);
  let s1 = clamp(Math.max(z.side_from_m, z.side_to_m), s0 + MIN_SIZE_M, w);
  let d0 = clamp(Math.min(z.depth_from_m, z.depth_to_m), 0, COURT.baseline_m - MIN_SIZE_M);
  let d1 = clamp(Math.max(z.depth_from_m, z.depth_to_m), d0 + MIN_SIZE_M, COURT.baseline_m);
  [s0, s1, d0] = [s0 === -w ? -w : round2(s0), s1 === w ? w : round2(s1), round2(d0)];
  d1 = d1 === COURT.baseline_m ? d1 : round2(d1);
  return { side_from_m: s0, side_to_m: s1, depth_from_m: d0, depth_to_m: d1 };
}

/** The zone moved so its middle is at (side, depth), its size kept, still on the court. */
export function moveTo(z: Zone, side_m: number, depth_m: number): Zone {
  const w = round2(z.side_to_m - z.side_from_m);
  const d = round2(z.depth_to_m - z.depth_from_m);
  const s0 = clamp(side_m - w / 2, -COURT.half_width_m, COURT.half_width_m - w);
  const d0 = clamp(depth_m - d / 2, 0, COURT.baseline_m - d);
  const s1 = s0 + w;
  const d1 = d0 + d;
  return onCourt({
    side_from_m: s0,
    side_to_m: Math.abs(s1 - COURT.half_width_m) < 0.005 ? COURT.half_width_m : s1,
    depth_from_m: d0,
    depth_to_m: Math.abs(d1 - COURT.baseline_m) < 0.005 ? COURT.baseline_m : d1,
  });
}

/** A side edge in words (targets.py side_words). */
export function sideWords(v: number): string {
  if (Math.abs(v) < 0.005) return "the centre line";
  const way = v > 0 ? "right" : "left";
  if (Math.abs(v) >= COURT.half_width_m - 0.005) return `the ${way} sideline`;
  return `${fmt(Math.abs(v))} m ${way} of the centre line`;
}

/** A depth edge in words (targets.py depth_words). */
export function depthWords(v: number): string {
  if (Math.abs(v) < 0.005) return "the net";
  if (Math.abs(v - COURT.service_m) < 0.005) return "the service line";
  if (Math.abs(v - COURT.baseline_m) < 0.005) return "the baseline";
  return `${fmt(v)} m beyond the net`;
}

/** What the block hits, in words (targets.py Zone.kind_words). */
export function kindWords(b: Block): string {
  return b.mode === "preset" ? `${b.stroke} ${AIM_WORDS[b.aim]}, ${LENGTH_WORDS[b.length]}` : `${b.stroke}, your own zone`;
}

/** Where the zone is, in words (targets.py Zone.place_words). */
export function placeWords(z: Zone): string {
  return `from ${sideWords(z.side_from_m)} to ${sideWords(z.side_to_m)}, and from ${depthWords(z.depth_from_m)} to ${depthWords(z.depth_to_m)}`;
}

/** The whole block in words, as `python -m groundtarget check` prints it (targets.py Zone.words). */
export function describe(b: Block, hand: Hand): string {
  return `${kindWords(b)}: ${placeWords(zoneOf(b, hand))}`;
}

/** A note when the zone is small enough that far-half shots are hard to call in (targets.py warnings). */
export function sizeNote(z: Zone): string {
  const w = z.side_to_m - z.side_from_m;
  const d = z.depth_to_m - z.depth_from_m;
  if (Math.min(w, d) >= WARN_SIZE_M - 1e-9) return "";
  return `This zone is only ${fmt(Math.min(w, d))} m ${w < d ? "wide" : "deep"}: below ${fmt(WARN_SIZE_M)} m few far-half shots can be called in.`;
}

/** A block name the snippet and the clip can carry: no line breaks, quotes, slashes or colons, at most NAME_MAX. */
export function cleanName(name: string): string {
  return name
    .replace(/[\r\n\t]+/g, " ")
    .replace(/["\\/:]/g, "")
    .trim()
    .slice(0, NAME_MAX);
}

/** A YAML key for a block name: bare when it is plain words, else double-quoted. */
function yamlKey(name: string): string {
  if (/^[A-Za-z][A-Za-z0-9_-]*$/.test(name) && !/^(true|false|yes|no|on|off|null|y|n)$/i.test(name)) return name;
  return `"${name}"`;
}

/** The `groundstrokes:` snippet for session.yaml, one entry per named block (the last wins for a repeated name). */
export function toYaml(s: Saved): string {
  const byName = new Map<string, Block>();
  for (const b of s.blocks) {
    const name = cleanName(b.name);
    if (name) byName.set(name, b);
  }
  if (byName.size === 0) return "";
  const lines = ["groundstrokes:", `  hand: ${s.hand}`, "  blocks:"];
  for (const [name, b] of byName) {
    lines.push(`    ${yamlKey(name)}:`, `      stroke: ${b.stroke}`);
    if (b.mode === "preset") {
      lines.push(`      aim: ${b.aim}`, `      length: ${b.length}`);
    } else {
      const z = b.zone;
      lines.push(
        `      side_from_m: ${yamlNum(z.side_from_m)}`,
        `      side_to_m: ${yamlNum(z.side_to_m)}`,
        `      depth_from_m: ${yamlNum(z.depth_from_m)}`,
        `      depth_to_m: ${yamlNum(z.depth_to_m)}`,
      );
    }
  }
  return lines.join("\n") + "\n";
}

export function newBlock(name: string, stroke: Stroke = "forehand", aim: Aim = "cross", length: Length = "deep", hand: Hand = "right"): Block {
  return { name, stroke, mode: "preset", aim, length, zone: presetZone(stroke, hand, aim, length) };
}

export const EMPTY: Saved = { hand: "right", blocks: [newBlock("fh-cross")], current: 0 };

/** The next free name, B1, B2, ... */
export function nextName(blocks: readonly Block[]): string {
  const taken = new Set(blocks.map((b) => b.name));
  for (let i = 1; ; i++) if (!taken.has(`B${i}`)) return `B${i}`;
}

function isNum(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

function oneOf<T extends string>(v: unknown, all: readonly T[], fallback: T): T {
  return typeof v === "string" && (all as readonly string[]).includes(v) ? (v as T) : fallback;
}

/** What the page remembers, read back safely: anything unreadable gives the starting state. */
export function parseSaved(raw: string | null): Saved {
  if (!raw) return EMPTY;
  try {
    const v: unknown = JSON.parse(raw);
    if (typeof v !== "object" || v === null) return EMPTY;
    const o = v as Record<string, unknown>;
    const blocks = Array.isArray(o.blocks)
      ? o.blocks.flatMap((b): Block[] => {
          if (typeof b !== "object" || b === null) return [];
          const r = b as Record<string, unknown>;
          if (typeof r.name !== "string") return [];
          const z = (typeof r.zone === "object" && r.zone !== null ? r.zone : {}) as Record<string, unknown>;
          if (!isNum(z.side_from_m) || !isNum(z.side_to_m) || !isNum(z.depth_from_m) || !isNum(z.depth_to_m)) return [];
          return [
            {
              name: cleanName(r.name),
              stroke: oneOf(r.stroke, STROKES, "forehand"),
              mode: r.mode === "custom" ? "custom" : "preset",
              aim: oneOf(r.aim, AIMS, "cross"),
              length: oneOf(r.length, LENGTHS, "deep"),
              zone: onCourt({ side_from_m: z.side_from_m, side_to_m: z.side_to_m, depth_from_m: z.depth_from_m, depth_to_m: z.depth_to_m }),
            },
          ];
        })
      : [];
    if (blocks.length === 0) return EMPTY;
    const current = isNum(o.current) ? clamp(Math.round(o.current), 0, blocks.length - 1) : 0;
    return { hand: o.hand === "left" ? "left" : "right", blocks, current };
  } catch {
    return EMPTY;
  }
}
