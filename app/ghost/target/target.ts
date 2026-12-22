// Target mode's plain logic: the court's front wall, the presets, keeping a target on the wall, what the page
// remembers in this browser, and the `targets:` snippet for session.yaml. No React, so target.test.ts can run it.
// The snippet's format is the one services/targetmode/targets.py reads (its test parses a copy of it). The box's
// default size is shotq's zone (services/shotq/rule.py: 0.40 m either side across, 0.50 m above and below), and
// shotq never counts a drive within 0.15 m of the tin, so the box is drawn cut off there.
//
// Shot types (15 Dec): a block may name a squash shot (shots.ts) and set a front-wall box, a floor landing zone for
// the first bounce, or both. Such a block's snippet entry is targetmode's shot form (shot:, wall:, floor:), and the
// snippet then starts with the session's camera_spot:. A block with no shot writes exactly the old entry.
//
// Player page (21 Dec): a new set is a shot judged by where it lands (the floor zone); its wall box is a guide that
// follows the pace (pace.ts) until the player moves it.

import { PACE_IDS, type PaceId } from "./pace";

/** The front wall in metres (services/physics/ball.py; the service line from acoustic/geometry.py). */
export const WALL = { width_m: 6.4, tin_m: 0.48, service_line_m: 1.78, out_line_m: 4.57, tin_clear_m: 0.15 } as const;

/** shotq's zone: the default box. */
export const STANDARD_BOX = { half_width_m: 0.4, half_height_m: 0.5 } as const;
/** A smaller box for a player who already hits the standard one. */
export const TIGHT_BOX = { half_width_m: 0.25, half_height_m: 0.3 } as const;

export type Box = { half_width_m: number; half_height_m: number };

/** The squash shots targetmode knows (services/targetmode/shots.py), as session.yaml's shot: may write them. */
export const SHOT_IDS = ["straight-drive", "cross-court-drive", "drop", "boast", "lob", "volley-drive", "volley-drop"] as const;
export type ShotId = (typeof SHOT_IDS)[number];
/** A target's parts: the front-wall box, the floor landing zone (the first bounce). */
export type Part = "wall" | "floor";
/**
 * The floor (the short line at its middle, as bounce draws it) and the default floor zone (targetmode FLOOR_HALF_M).
 * World Squash's court: lines 50 mm wide, the short line's near edge 4.26 m from the back wall, a service box 1.6 m
 * square inside its lines. So the service box ends, line and all, 7.14 m from the front wall.
 */
export const FLOOR = { width_m: 6.4, length_m: 9.75, short_line_m: 5.465, box_m: 1.6, box_end_m: 7.14, line_m: 0.05, half_width_m: 0.5, half_length_m: 0.75 } as const;
/** A floor landing zone: its centre from the forehand side wall and from the front wall, and its half sizes. */
export type Floor = { x_m: number; z_m: number; half_width_m: number; half_length_m: number };
/** The two named camera spots (services/targetmode/coverage.py SPOTS), or none set. */
export const SPOT_IDS = ["centre-back-wall", "backhand-corner"] as const;
export type SpotId = (typeof SPOT_IDS)[number] | "none";

export type Target = {
  /** The block's name, as the hit table's `block` column will hold it (session.yaml's blocks: maps clips to it). */
  name: string;
  /** From the forehand side wall, metres. */
  x_m: number;
  /** Above the floor, metres. */
  y_m: number;
  /** The block's shot, when it has one: then `parts` says which of the box and `floor` are its target. */
  shot?: ShotId;
  parts?: Part[];
  floor?: Floor;
  /** How hard the player means to hit it (pace.ts): it moves the drives' wall box. Page only, not in the snippet. */
  pace?: PaceId;
  /** The player moved the wall box themselves, so pace and the landing zone no longer move it. */
  aimed?: boolean;
} & Box;

export type Preset = { id: string; title: string; detail: string; x_m: number; y_m: number };

/** Starting points, each said in words a player can find on court. */
export const PRESETS: readonly Preset[] = [
  { id: "deep", title: "Deep drive", detail: "0.5 m above the service line, 0.4 m from the side wall", x_m: 0.4, y_m: 2.28 },
  { id: "service", title: "Service-line drive", detail: "On the service line, 0.8 m from the side wall", x_m: 0.8, y_m: 1.78 },
  { id: "low", title: "Low and hard", detail: "0.6 m above the tin, 0.5 m from the side wall", x_m: 0.5, y_m: 1.08 },
] as const;

/** v2 since the player page (21 Dec): the page starts on a straight drive, not on what the old test page kept. */
export const STORAGE_KEY = "ghost.target.v2";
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

/** The parts a block's target sets: the box alone for a block with no shot, else its parts (at least one). */
export function partsOf(t: Target): Part[] {
  if (!t.shot) return ["wall"];
  const parts = (t.parts ?? ["wall", "floor"]).filter((p) => p === "wall" || (p === "floor" && t.floor));
  return parts.length > 0 ? parts : t.floor ? ["floor"] : ["wall"];
}

/**
 * The `targets:` snippet for session.yaml, one entry per named block (the last one wins for a repeated name). A
 * block with a shot writes targetmode's shot form, and then the snippet starts with `camera_spot:` (unless none).
 */
export function toYaml(targets: readonly Target[], spot: SpotId = "none"): string {
  const byName = new Map<string, Target>();
  for (const t of targets) {
    const name = cleanName(t.name);
    if (name) byName.set(name, t);
  }
  if (byName.size === 0) return "";
  const shots = [...byName.values()].some((t) => t.shot);
  const lines = shots && spot !== "none" ? [`camera_spot: ${spot}`, "targets:"] : ["targets:"];
  for (const [name, t] of byName) {
    lines.push(`  ${yamlKey(name)}:`);
    if (!t.shot) {
      lines.push(
        `    from_forehand_wall_m: ${fmt(t.x_m)}`,
        `    height_m: ${fmt(t.y_m)}`,
        `    half_width_m: ${fmt(t.half_width_m)}`,
        `    half_height_m: ${fmt(t.half_height_m)}`,
      );
      continue;
    }
    const parts = partsOf(t);
    lines.push(`    shot: ${t.shot}`);
    if (parts.includes("wall")) {
      lines.push(
        "    wall:",
        `      from_forehand_wall_m: ${fmt(t.x_m)}`,
        `      height_m: ${fmt(t.y_m)}`,
        `      half_width_m: ${fmt(t.half_width_m)}`,
        `      half_height_m: ${fmt(t.half_height_m)}`,
      );
    }
    if (parts.includes("floor") && t.floor) {
      const f = t.floor;
      lines.push(
        "    floor:",
        `      from_forehand_wall_m: ${fmt(f.x_m)}`,
        `      from_front_wall_m: ${fmt(f.z_m)}`,
        `      half_width_m: ${fmt(f.half_width_m)}`,
        `      half_length_m: ${fmt(f.half_length_m)}`,
      );
    }
  }
  return lines.join("\n") + "\n";
}

/** A floor zone kept on the floor: its centre on the court, rounded to the centimetre, sizes in range. */
export function onFloor(f: Floor): Floor {
  return {
    x_m: round2(clamp(f.x_m, 0, FLOOR.width_m)),
    z_m: round2(clamp(f.z_m, 0, FLOOR.length_m)),
    half_width_m: round2(clamp(f.half_width_m, 0.05, FLOOR.width_m / 2)),
    half_length_m: round2(clamp(f.half_length_m, 0.05, FLOOR.length_m / 2)),
  };
}

/** The floor zone as drawn: cut off at the walls (a bounce is always on the floor). */
export function drawnFloor(f: Floor): { near_m: number; far_m: number; lo_m: number; hi_m: number } {
  return {
    lo_m: Math.max(0, f.x_m - f.half_width_m),
    hi_m: Math.min(FLOOR.width_m, f.x_m + f.half_width_m),
    near_m: Math.max(0, f.z_m - f.half_length_m),
    far_m: Math.min(FLOOR.length_m, f.z_m + f.half_length_m),
  };
}

/** The floor zone in words, every number as the snippet writes it. */
export function describeFloor(f: Floor): string {
  const d = drawnFloor(f);
  return `first bounce ${fmt(d.lo_m)} to ${fmt(d.hi_m)} m from the forehand side wall, ${fmt(d.near_m)} to ${fmt(d.far_m)} m from the front wall`;
}

/** The target in words, every number as the snippet writes it. */
export function describe(t: Target): string {
  const d = t.y_m - WALL.service_line_m;
  const line = Math.abs(d) < 0.005 ? "on the service line" : `${fmt(Math.abs(d))} m ${d > 0 ? "above" : "below"} the service line`;
  return `${fmt(t.x_m)} m from the forehand side wall, ${fmt(t.y_m)} m high (${line})`;
}

export type Saved = { blocks: Target[]; current: number; hand: "right" | "left"; spot?: SpotId };

export const EMPTY: Saved = {
  blocks: [{ name: "B1", x_m: PRESETS[0].x_m, y_m: PRESETS[0].y_m, ...STANDARD_BOX }],
  current: 0,
  hand: "right",
};

/** The camera spot the page assumes: the saved one, else the centre of the back wall (aryan's spot, 15 Dec). */
export function spotOf(s: Saved): SpotId {
  return s.spot ?? "centre-back-wall";
}

function readShot(r: Record<string, unknown>): Pick<Target, "shot" | "parts" | "floor" | "pace" | "aimed"> {
  const shot = SHOT_IDS.find((id) => id === r.shot);
  if (!shot) return {};
  const f = typeof r.floor === "object" && r.floor !== null ? (r.floor as Record<string, unknown>) : null;
  const floor =
    f && isNum(f.x_m) && isNum(f.z_m) && isNum(f.half_width_m) && isNum(f.half_length_m)
      ? onFloor({ x_m: f.x_m, z_m: f.z_m, half_width_m: f.half_width_m, half_length_m: f.half_length_m })
      : undefined;
  const parts = Array.isArray(r.parts) ? r.parts.filter((p): p is Part => p === "wall" || (p === "floor" && Boolean(floor))) : [];
  const pace = PACE_IDS.find((id) => id === r.pace);
  return {
    shot,
    parts: parts.length > 0 ? [...new Set(parts)] : ["wall"],
    ...(floor ? { floor } : {}),
    ...(pace ? { pace } : {}),
    ...(r.aimed === true ? { aimed: true } : {}),
  };
}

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
          return [onWall({ name: cleanName(r.name), x_m: r.x_m, y_m: r.y_m, half_width_m: hw, half_height_m: hh, ...readShot(r) })];
        })
      : [];
    if (blocks.length === 0) return EMPTY;
    const current = isNum(o.current) ? clamp(Math.round(o.current), 0, blocks.length - 1) : 0;
    const spot = o.spot === "none" ? "none" : SPOT_IDS.find((id) => id === o.spot);
    return { blocks, current, hand: o.hand === "left" ? "left" : "right", ...(spot ? { spot } : {}) };
  } catch {
    return EMPTY;
  }
}

/** The next free block name (B1, B2, ...). */
export function nextName(blocks: readonly Target[]): string {
  const taken = new Set(blocks.map((b) => b.name));
  for (let i = 1; ; i++) if (!taken.has(`B${i}`)) return `B${i}`;
}
