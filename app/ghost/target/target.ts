// Target mode's plain logic: the court's front wall, the presets, keeping a target on the wall, what the page
// remembers in this browser, and the `targets:` snippet for session.yaml. No React, so target.test.ts can run it.
// The snippet's format is the one services/targetmode/targets.py reads (its test parses a copy of it). The box's
// default size is shotq's zone (services/shotq/rule.py: 0.40 m either side across, 0.50 m above and below), and
// shotq never counts a drive within 0.15 m of the tin, so the box is drawn cut off there.

/** The front wall in metres (services/physics/ball.py; the service line from acoustic/geometry.py). */
export const WALL = { width_m: 6.4, tin_m: 0.48, service_line_m: 1.78, out_line_m: 4.57, tin_clear_m: 0.15 } as const;

/** shotq's zone: the default box. */
export const STANDARD_BOX = { half_width_m: 0.4, half_height_m: 0.5 } as const;
/** A smaller box for a player who already hits the standard one. */
export const TIGHT_BOX = { half_width_m: 0.25, half_height_m: 0.3 } as const;

export type Box = { half_width_m: number; half_height_m: number };
export type Target = {
  /** The block's name, as the hit table's `block` column will hold it (session.yaml's blocks: maps clips to it). */
  name: string;
  /** From the forehand side wall, metres. */
  x_m: number;
  /** Above the floor, metres. */
  y_m: number;
} & Box;

export type Preset = { id: string; title: string; detail: string; x_m: number; y_m: number };

/** Starting points, each said in words a player can find on court. */
export const PRESETS: readonly Preset[] = [
  { id: "deep", title: "Deep drive", detail: "0.5 m above the service line, 0.4 m from the side wall", x_m: 0.4, y_m: 2.28 },
  { id: "service", title: "Service-line drive", detail: "On the service line, 0.8 m from the side wall", x_m: 0.8, y_m: 1.78 },
  { id: "low", title: "Low and hard", detail: "0.6 m above the tin, 0.5 m from the side wall", x_m: 0.5, y_m: 1.08 },
] as const;

export const STORAGE_KEY = "ghost.target.v1";
export const NAME_MAX = 24;
/** Arrow keys move the target this far; with Shift, five times as far. */
export const STEP_M = 0.05;

const round2 = (v: number) => Math.round(v * 100) / 100;
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** The lowest a box's centre may sit and still reach above the tin's clearance line, for this box. */
export function minCentre(box: Box): number {
  return round2(Math.max(0.05, WALL.tin_m + WALL.tin_clear_m - box.half_height_m + 0.05));
}

/** A target kept on the wall: the centre on the front wall, below the out line, rounded to the centimetre. */
export function onWall(t: Target): Target {
  return {
    ...t,
    x_m: round2(clamp(t.x_m, 0, WALL.width_m)),
    y_m: round2(clamp(t.y_m, minCentre(t), WALL.out_line_m)),
  };
}

/** The box as drawn: shotq never counts a drive within 0.15 m of the tin, so the box stops there. */
export function drawnBox(t: Target): { left_m: number; right_m: number; bottom_m: number; top_m: number } {
  return {
    left_m: Math.max(0, t.x_m - t.half_width_m),
    right_m: Math.min(WALL.width_m, t.x_m + t.half_width_m),
    bottom_m: Math.max(t.y_m - t.half_height_m, WALL.tin_m + WALL.tin_clear_m),
    top_m: Math.min(WALL.out_line_m, t.y_m + t.half_height_m),
  };
}

/** A block name the snippet can carry: trimmed, no line breaks, at most NAME_MAX characters. */
export function cleanName(name: string): string {
  return name.replace(/[\r\n\t]+/g, " ").trim().slice(0, NAME_MAX);
}

/** True when the box is shotq's own (so its verdicts stand as they are). */
export function isStandard(box: Box): boolean {
  return box.half_width_m === STANDARD_BOX.half_width_m && box.half_height_m === STANDARD_BOX.half_height_m;
}

const fmt = (v: number) => v.toFixed(2);

/** A YAML key for a block name: bare when it is plain words, else double-quoted. */
function yamlKey(name: string): string {
  if (/^[A-Za-z][A-Za-z0-9_-]*$/.test(name) && !/^(true|false|yes|no|on|off|null)$/i.test(name)) return name;
  return `"${name.replace(/\\/g, "\\\\").replace(/"/g, '\\"')}"`;
}

/** The `targets:` snippet for session.yaml, one entry per named block (the last one wins for a repeated name). */
export function toYaml(targets: readonly Target[]): string {
  const byName = new Map<string, Target>();
  for (const t of targets) {
    const name = cleanName(t.name);
    if (name) byName.set(name, t);
  }
  if (byName.size === 0) return "";
  const lines = ["targets:"];
  for (const [name, t] of byName) {
    lines.push(
      `  ${yamlKey(name)}:`,
      `    from_forehand_wall_m: ${fmt(t.x_m)}`,
      `    height_m: ${fmt(t.y_m)}`,
      `    half_width_m: ${fmt(t.half_width_m)}`,
      `    half_height_m: ${fmt(t.half_height_m)}`,
    );
  }
  return lines.join("\n") + "\n";
}

/** The target in words, every number as the snippet writes it. */
export function describe(t: Target): string {
  const d = t.y_m - WALL.service_line_m;
  const line = Math.abs(d) < 0.005 ? "on the service line" : `${fmt(Math.abs(d))} m ${d > 0 ? "above" : "below"} the service line`;
  return `${fmt(t.x_m)} m from the forehand side wall, ${fmt(t.y_m)} m high (${line})`;
}

export type Saved = { blocks: Target[]; current: number; hand: "right" | "left" };

export const EMPTY: Saved = {
  blocks: [{ name: "B1", x_m: PRESETS[0].x_m, y_m: PRESETS[0].y_m, ...STANDARD_BOX }],
  current: 0,
  hand: "right",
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
          if (typeof r.name !== "string" || !isNum(r.x_m) || !isNum(r.y_m) || !isNum(r.half_width_m) || !isNum(r.half_height_m)) return [];
          const hw = clamp(r.half_width_m, 0.05, WALL.width_m / 2);
          const hh = clamp(r.half_height_m, 0.05, 2);
          return [onWall({ name: cleanName(r.name), x_m: r.x_m, y_m: r.y_m, half_width_m: hw, half_height_m: hh })];
        })
      : [];
    if (blocks.length === 0) return EMPTY;
    const current = isNum(o.current) ? clamp(Math.round(o.current), 0, blocks.length - 1) : 0;
    return { blocks, current, hand: o.hand === "left" ? "left" : "right" };
  } catch {
    return EMPTY;
  }
}

/** The next free block name (B1, B2, ...). */
export function nextName(blocks: readonly Target[]): string {
  const taken = new Set(blocks.map((b) => b.name));
  for (let i = 1; ; i++) if (!taken.has(`B${i}`)) return `B${i}`;
}
