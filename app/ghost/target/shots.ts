// Squash shot types for target practice: each shot's preset target (a front-wall box and a floor landing zone for
// the first bounce, both ASSUMED: starting points, not measurements), the squash spec's rules for it, the two named
// camera spots, and which parts of a target a spot can see. No React, so shots.test.ts can run it.
//
// Copies, kept the same by services/targetmode/tests/test_shots.py (it reads this file):
// - the presets and rules words of services/targetmode/shots.py;
// - the camera spots of services/targetmode/coverage.py, and its 3 x 3 grid over each part;
// - the placement package's pinhole camera (its camera.py: aim, focal length from the field of view, a point in view
//   when it sits at least 20 px inside every edge). The report decides what is scored by running that package
//   itself; this copy only lets the page grey out a zone before the session. Every verdict here is PREDICTED.
// The two spots' wall map and floor map can both be solved (placement's own check, copied as `maps`).

import { aimFor, type PaceId } from "./pace";
import { EMPTY, FLOOR, drawnBox, drawnFloor, onFloor, onWall, parseSaved, type Floor, type Part, type Saved, type ShotId, type SpotId, type Target } from "./target";

export type Shot = {
  id: ShotId;
  /** One shot, in words. */
  words: string;
  /** The preset front-wall box: across, height, half width, half height (metres). */
  wall: readonly [number, number, number, number];
  /** The preset floor zone: across, from the front wall, half width, half length (metres). */
  floor: readonly [number, number, number, number];
  /** The parts a new block of this shot starts with: where it lands. The wall box is then only a guide. */
  parts: readonly Part[];
  /** Where the preset aims, in words a player can find on court. */
  about: string;
  /** The squash spec's rules for the shot, or that it has none yet. */
  rules: string;
  /** The ball meets a side wall before the front wall (Ghost doesn't map side walls). */
  sideWall?: boolean;
};

const FH_DRIVE_RULES = "The squash spec's forehand drive faults apply (fh_drive). Their cues are LORE in the spec, so none is shown.";
const NO_RULES = "No shot-specific rules yet: the squash spec covers the forehand drive only.";

export const SHOTS: readonly Shot[] = [
  { id: "straight-drive", words: "straight drive", wall: [0.8, 1.78, 0.4, 0.5], floor: [0.5, 7.2, 0.5, 1.0], parts: ["floor"],
    about: "Service line, 0.8 m from the side wall; first bounce along the side wall, 6.2 to 8.2 m back", rules: FH_DRIVE_RULES },
  { id: "cross-court-drive", words: "cross-court drive", wall: [3.6, 1.9, 0.5, 0.5], floor: [5.6, 7.2, 0.8, 1.0], parts: ["floor"],
    about: "Just past the middle, 1.9 m high; first bounce on the far side, 6.2 to 8.2 m back", rules: FH_DRIVE_RULES },
  { id: "drop", words: "drop", wall: [0.6, 0.8, 0.4, 0.3], floor: [0.5, 1.0, 0.5, 0.7], parts: ["floor"],
    about: "Just above the tin near the side wall; first bounce within 1.7 m of the front wall", rules: NO_RULES },
  { id: "boast", words: "boast", wall: [5.4, 0.9, 0.5, 0.35], floor: [5.6, 1.8, 0.8, 1.0], parts: ["floor"],
    about: "Off your side wall onto the front wall 1 m from the far wall; first bounce in the far front corner", rules: NO_RULES,
    sideWall: true },
  { id: "lob", words: "lob", wall: [1.0, 3.6, 0.5, 0.5], floor: [0.6, 9.0, 0.6, 0.75], parts: ["floor"],
    about: "High on the front wall, 3.6 m up; first bounce in the back corner", rules: NO_RULES },
  { id: "volley-drive", words: "volley drive", wall: [0.8, 1.78, 0.4, 0.5], floor: [0.5, 7.2, 0.5, 1.0], parts: ["floor"],
    about: "As the straight drive, hit before the bounce", rules: NO_RULES },
  { id: "volley-drop", words: "volley drop", wall: [0.6, 0.8, 0.4, 0.3], floor: [0.5, 1.0, 0.5, 0.7], parts: ["floor"],
    about: "As the drop, hit before the bounce", rules: NO_RULES },
] as const;

export function shotOf(id: ShotId | undefined): Shot | undefined {
  return SHOTS.find((s) => s.id === id);
}

/** A block set to a shot's presets: its box (a drive's follows the block's pace), its floor zone, its starting parts. */
export function withShot(t: Target, id: ShotId): Target {
  const s = shotOf(id);
  if (!s) return t;
  const [x_m, y_m, half_width_m, half_height_m] = s.wall;
  const [fx, fz, fw, fl] = s.floor;
  const floor = { x_m: fx, z_m: fz, half_width_m: fw, half_length_m: fl };
  return follow({ ...t, shot: id, parts: [...s.parts], x_m, y_m, half_width_m, half_height_m, floor, aimed: undefined });
}

/** The wall box kept where this pace lands in the floor zone, unless the player has moved the box or it counts too. */
export function follow(t: Target): Target {
  if (t.aimed || !t.floor || !t.pace || t.parts?.includes("wall")) return t;
  const g = aimFor(t.shot, t.pace, t.floor);
  return g ? onWall({ ...t, y_m: g.y_m, half_height_m: g.half_height_m }) : t;
}

export const withPace = (t: Target, pace: PaceId): Target => follow({ ...t, pace, aimed: undefined });
/** The floor zone moved or resized; the wall box follows it. */
export const withFloor = (t: Target, patch: Partial<Floor>): Target => (t.floor ? follow({ ...t, floor: onFloor({ ...t.floor, ...patch }) }) : t);
/** The wall box moved or resized by the player: it stays there. */
export const withWall = (t: Target, patch: Partial<Pick<Target, "x_m" | "y_m" | "half_width_m" | "half_height_m">>): Target => onWall({ ...t, ...patch, aimed: true });

/** Which parts count. When the wall box becomes a guide again it goes back to following the pace. */
export const withParts = (t: Target, parts: Part[]): Target => follow({ ...t, parts });

/** What a player who has never opened the page sees: one set of straight drives, judged by where they land. */
export const START: Saved = { ...EMPTY, blocks: [withShot({ ...EMPTY.blocks[0], pace: "medium" }, "straight-drive")] };

/** The remembered sets, or START when there are none that can be read. */
export function parsePlayer(raw: string | null): Saved {
  const s = parseSaved(raw);
  return s === EMPTY ? START : s;
}

// ---- the camera spots ---------------------------------------------------------------------------------------------

export type Spot = {
  id: Exclude<SpotId, "none">;
  title: string;
  words: string;
  detail: string;
  hfov_deg: number;
  from_forehand_wall_m: number;
  from_front_wall_m: number;
  height_m: number;
  yaw_deg: number;
  pitch_deg: number;
  width: number;
  height: number;
  maps: { wall: boolean; floor: boolean };
};

export const SPOTS: readonly Spot[] = [
  { id: "centre-back-wall", title: "Centre of the back wall", words: "the centre back-wall spot", hfov_deg: 106, from_forehand_wall_m: 3.2, from_front_wall_m: 9.6, height_m: 2.3, yaw_deg: 0, pitch_deg: -35, width: 3840, height: 2160, maps: { wall: true, floor: true },
    detail: "Tripod at the back wall's middle, 2.3 m high, 0.5x in 4K, square to the front wall, tilted 35° down" },
  { id: "backhand-corner", title: "Old backhand corner", words: "the old backhand-corner spot", hfov_deg: 106, from_forehand_wall_m: 5.2, from_front_wall_m: 8.5, height_m: 2.2, yaw_deg: 38, pitch_deg: -36, width: 3840, height: 2160, maps: { wall: true, floor: true },
    detail: "1.2 m from the backhand wall, 2.2 m high, 0.5x in 4K, turned 38° to the forehand side, tilted 36° down" },
] as const;

export const MARGIN_PX = 20;
const GRID = 3;
type P3 = readonly [number, number, number];

function line(lo: number, hi: number): number[] {
  return Array.from({ length: GRID }, (_, i) => lo + ((hi - lo) * i) / (GRID - 1));
}

/** The box as drawn, a 3 x 3 grid: [from the forehand wall, up, from the front wall], bottom row first. */
export function wallPoints(t: Target): P3[] {
  const b = drawnBox(t);
  const xs = line(b.left_m, b.right_m);
  return line(b.bottom_m, b.top_m).flatMap((y) => xs.map((x): P3 => [x, y, 0]));
}

/** The floor zone, a 3 x 3 grid, the row nearest the front wall first. */
export function floorPoints(f: Floor): P3[] {
  const d = drawnFloor(f);
  const xs = line(d.lo_m, d.hi_m);
  return line(d.near_m, d.far_m).flatMap((z) => xs.map((x): P3 => [x, 0, z]));
}

/** Which points a spot sees, at least MARGIN_PX inside every edge (the placement package's pinhole model). */
export function inView(spot: Spot, hand: "right" | "left", pts: readonly P3[]): boolean[] {
  const across = (a: number) => (hand === "right" ? FLOOR.width_m - a : a); // court x, from the left wall
  const yaw = ((hand === "right" ? spot.yaw_deg : -spot.yaw_deg) * Math.PI) / 180;
  const pitch = (spot.pitch_deg * Math.PI) / 180;
  const fwd = [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), -Math.cos(yaw) * Math.cos(pitch)];
  const right = [Math.cos(yaw), 0, Math.sin(yaw)];
  const down = [fwd[1] * right[2] - fwd[2] * right[1], fwd[2] * right[0] - fwd[0] * right[2], fwd[0] * right[1] - fwd[1] * right[0]];
  const f = (0.5 * Math.max(spot.width, spot.height)) / Math.tan((spot.hfov_deg * Math.PI) / 360);
  const C = [across(spot.from_forehand_wall_m), spot.height_m, spot.from_front_wall_m];
  const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  return pts.map(([a, up, along]) => {
    const d = [across(a) - C[0], up - C[1], along - C[2]];
    const z = dot(fwd, d);
    if (z <= 0.2) return false;
    const u = (f * dot(right, d)) / z + (spot.width - 1) / 2;
    const v = (f * dot(down, d)) / z + (spot.height - 1) / 2;
    return Math.min(u, spot.width - 1 - u, v, spot.height - 1 - v) >= MARGIN_PX;
  });
}

export type Cover = { part: Part; n_in: number; n: number; scored: boolean; why: string };

const PART_WORDS: Record<Part, string> = { wall: "front-wall box", floor: "floor zone" };

/** Which edge of a part's grid is out of view, in words (coverage.py _hidden). */
function hidden(part: Part, seen: boolean[]): string {
  if (!seen.some(Boolean)) return "all of it";
  if (seen.filter(Boolean).length * 2 < seen.length) return "most of it";
  const rows = [0, 1, 2].map((i) => seen.slice(i * GRID, (i + 1) * GRID));
  const cols = [0, 1, 2].map((i) => seen.filter((_, k) => k % GRID === i));
  const [near, far] = part === "wall" ? ["bottom", "top"] : ["end nearest the front wall", "deep end"];
  const words: string[] = [];
  const full = (r: boolean[]) => r.every(Boolean);
  if (!full(rows[2])) words.push(`its ${far}`);
  if (!full(rows[0])) words.push(`its ${near}`);
  if (!full(cols[0]) && full(rows[0]) && full(rows[2])) words.push("its forehand side");
  if (!full(cols[2]) && full(rows[0]) && full(rows[2])) words.push("its backhand side");
  return words.join(" and ");
}

/** One part of a block's target from a spot: how many of its points are in view, whether it is scored, and why not. */
export function cover(spot: Spot, hand: "right" | "left", t: Target, part: Part): Cover | null {
  if (part === "floor" && !t.floor) return null;
  const seen = inView(spot, hand, part === "wall" ? wallPoints(t) : floorPoints(t.floor as Floor));
  const n_in = seen.filter(Boolean).length;
  const n = seen.length;
  const mapOk = spot.maps[part];
  const scored = mapOk && n_in === n;
  let why = "";
  if (n_in < n) {
    const h = hidden(part, seen);
    const head = h === "all of it" ? `all of the ${PART_WORDS[part]}` : h === "most of it" ? `most of the ${PART_WORDS[part]}` : `part of the ${PART_WORDS[part]}${h ? ` (${h})` : ""}`;
    why = `${head} is out of view from ${spot.words}, so a ${part === "wall" ? "front-wall point" : "first bounce"} there would never be found and the count would lean`;
  } else if (!mapOk) {
    why = `the ${part === "wall" ? "front wall" : "floor"} map can't be solved from ${spot.words}`;
  }
  return { part, n_in, n, scored, why };
}

export function spotOfId(id: SpotId): Spot | undefined {
  return SPOTS.find((s) => s.id === id);
}

/** Is every part of a shot's preset in view from a spot (for the shot picker's note)? */
export function presetSeen(spot: Spot, hand: "right" | "left", s: Shot): boolean {
  const t = withShot({ name: "", x_m: 0, y_m: 0, half_width_m: 0, half_height_m: 0 }, s.id);
  return s.parts.every((p) => cover(spot, hand, t, p)?.scored ?? true);
}

export { PART_WORDS };
