// Target mode for the tennis serve: the far service boxes, the presets, keeping a zone in its box, what the page
// remembers in this browser, and the `targets:` snippet for the serve session's config. No React, so
// serve-target.test.ts can run it. The snippet's format is the one services/serve/targets.py reads (its test
// parses a copy of it), and the court numbers are services/serve/court.py's (the same test checks them). Box
// coordinates: from the middle of the centre service line towards the singles sideline (+ = wide), and beyond the
// net. A block is the serves you call one target for, as the label page tags them (w wide, t T, y body).

/** The service box in metres (ITF, to the lines' outer edges; services/serve/court.py). */
export const BOX = { width_m: 4.115, service_from_net_m: 6.4, centre_line_half_m: 0.025 } as const;

/** Ghost's standard zone (services/serve/targets.py STANDARD_HALF_M): 1.0 m across, 1.5 m deep. */
export const STANDARD_ZONE = { half_width_m: 0.5, half_depth_m: 0.75 } as const;
/** A smaller zone for a player who already hits the standard one (targets.py TIGHT_HALF_M). */
export const TIGHT_ZONE = { half_width_m: 0.3, half_depth_m: 0.5 } as const;

export const CALLS = ["wide", "body", "T"] as const;
export type Call = (typeof CALLS)[number];
export type Side = "deuce" | "ad";
export type Zone = { half_width_m: number; half_depth_m: number };
export type ServeTarget = {
  /** The target you call for this block, as the label page tags each serve (w wide, y body, t T). */
  name: Call;
  /** The zone's middle, from the centre line towards the sideline, metres. */
  from_centre_m: number;
  /** The zone's middle, beyond the net, metres. */
  from_net_m: number;
} & Zone;

export type ServePreset = { id: Call; title: string; key: string; from_centre_m: number; from_net_m: number };

/** Starting points, all 1.0 m short of the service line: wide about half a metre inside the sideline, body the
 * middle of the box across, T half a metre from the centre line. The same for either side: the box mirrors. */
export const SERVE_PRESETS: readonly ServePreset[] = [
  { id: "wide", title: "Wide", key: "w", from_centre_m: 3.6, from_net_m: 5.4 },
  { id: "body", title: "Body", key: "y", from_centre_m: 2.06, from_net_m: 5.4 },
  { id: "T", title: "T", key: "t", from_centre_m: 0.5, from_net_m: 5.4 },
] as const;

export const SERVE_STORAGE_KEY = "ghost.target.serve.v1";
/** Arrow keys move the zone this far; with Shift, five times as far. */
export const SERVE_STEP_M = 0.05;
/** The zone's sizes the page allows (full width and depth, metres). */
export const SIZE_LIMITS = { width_min_m: 0.1, width_max_m: 4.1, depth_min_m: 0.1, depth_max_m: 6.4 } as const;

const round2 = (v: number) => Math.round(v * 100) / 100;
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** +1 when wide is to the right as seen from behind the server (the ad box), -1 for the deuce box. */
export function wideSign(side: Side): number {
  return side === "deuce" ? -1 : 1;
}

/** The furthest from the centre line a zone's middle may be, to the centimetre and still inside the box. */
export const MAX_FROM_CENTRE_M = Math.floor(BOX.width_m * 100) / 100;

/** A zone kept in its box: the middle inside the box, the sizes inside the page's limits, all to the centimetre. */
export function inBox(t: ServeTarget): ServeTarget {
  return {
    ...t,
    from_centre_m: round2(clamp(t.from_centre_m, 0, MAX_FROM_CENTRE_M)),
    from_net_m: round2(clamp(t.from_net_m, 0.05, BOX.service_from_net_m)),
    half_width_m: round2(clamp(t.half_width_m, SIZE_LIMITS.width_min_m / 2, SIZE_LIMITS.width_max_m / 2)),
    half_depth_m: round2(clamp(t.half_depth_m, SIZE_LIMITS.depth_min_m / 2, SIZE_LIMITS.depth_max_m / 2)),
  };
}

/** The zone as drawn and judged: cut off at the box's lines (lines are in), so a serve in it is always in. */
export function drawnZone(t: ServeTarget): { side_lo_m: number; side_hi_m: number; depth_lo_m: number; depth_hi_m: number } {
  return {
    side_lo_m: Math.max(t.from_centre_m - t.half_width_m, -BOX.centre_line_half_m),
    side_hi_m: Math.min(t.from_centre_m + t.half_width_m, BOX.width_m),
    depth_lo_m: Math.max(t.from_net_m - t.half_depth_m, 0),
    depth_hi_m: Math.min(t.from_net_m + t.half_depth_m, BOX.service_from_net_m),
  };
}

/** True when the zone is Ghost's standard one. */
export function isStandardZone(z: Zone): boolean {
  return z.half_width_m === STANDARD_ZONE.half_width_m && z.half_depth_m === STANDARD_ZONE.half_depth_m;
}

/** True when the zone is the tight one. */
export function isTightZone(z: Zone): boolean {
  return z.half_width_m === TIGHT_ZONE.half_width_m && z.half_depth_m === TIGHT_ZONE.half_depth_m;
}

const fmt = (v: number) => v.toFixed(2);

/** A point in the box in words, as services/serve/targets.py `place` says it. */
export function place(from_centre_m: number, from_net_m: number): string {
  const across = Math.abs(from_centre_m) < 0.005 ? "on the centre line" : `${fmt(from_centre_m)} m from the centre line`;
  const d = BOX.service_from_net_m - from_net_m;
  const line = Math.abs(d) < 0.005 ? "on the service line" : `${fmt(d)} m short of the service line`;
  return `${across}, ${fmt(from_net_m)} m beyond the net (${line})`;
}

/** The zone's middle in words, every number as the snippet writes it (targets.py Zone.place_words). */
export function describeServe(t: ServeTarget, side: Side): string {
  return `${place(t.from_centre_m, t.from_net_m)}, ${side} box`;
}

/** The box lines the zone is cut off at (targets.py Zone.cut). */
export function cutAt(t: ServeTarget): string[] {
  const out: string[] = [];
  const eps = 1e-9;
  if (t.from_centre_m + t.half_width_m > BOX.width_m + eps) out.push("the sideline");
  if (t.from_centre_m - t.half_width_m < -BOX.centre_line_half_m - eps) out.push("the centre line");
  if (t.from_net_m + t.half_depth_m > BOX.service_from_net_m + eps) out.push("the service line");
  if (t.from_net_m - t.half_depth_m < -eps) out.push("the net");
  return out;
}

/** The zone's size in words (targets.py Zone.words, after the place). */
export function sizeWords(t: ServeTarget): string {
  const cut = cutAt(t);
  return (
    `the zone reaches ${fmt(t.half_width_m)} m either side and ${fmt(t.half_depth_m)} m nearer the net and deeper` +
    (isStandardZone(t) ? " (Ghost's standard zone)" : "") +
    (cut.length ? `, cut off at ${cut.join(" and ")}` : "")
  );
}

/** The whole zone in words, as `python -m serve targets` prints it (targets.py Zone.words). */
export function serveWords(t: ServeTarget, side: Side): string {
  return `${describeServe(t, side)}; ${sizeWords(t)}`;
}

/** The `targets:` snippet for the serve session's config: one entry per block (the last wins for a repeated call). */
export function serveYaml(targets: readonly ServeTarget[], side: Side): string {
  const byName = new Map<Call, ServeTarget>();
  for (const t of targets) byName.set(t.name, t);
  if (byName.size === 0) return "";
  const lines = ["targets:"];
  for (const [name, t] of byName) {
    lines.push(
      `  ${name}:`,
      `    side: ${side}`,
      `    from_centre_m: ${fmt(t.from_centre_m)}`,
      `    from_net_m: ${fmt(t.from_net_m)}`,
      `    half_width_m: ${fmt(t.half_width_m)}`,
      `    half_depth_m: ${fmt(t.half_depth_m)}`,
    );
  }
  return lines.join("\n") + "\n";
}

export type ServeSaved = { side: Side; blocks: ServeTarget[]; current: number };

export function presetTarget(id: Call, zone: Zone = STANDARD_ZONE): ServeTarget {
  const p = SERVE_PRESETS.find((x) => x.id === id) ?? SERVE_PRESETS[0];
  return { name: p.id, from_centre_m: p.from_centre_m, from_net_m: p.from_net_m, ...zone };
}

export const SERVE_EMPTY: ServeSaved = { side: "deuce", blocks: [presetTarget("wide")], current: 0 };

function isNum(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

function isCall(v: unknown): v is Call {
  return typeof v === "string" && (CALLS as readonly string[]).includes(v);
}

/** What the page remembers, read back safely: anything unreadable gives the starting state; a repeated call keeps
 * its first block. */
export function parseServeSaved(raw: string | null): ServeSaved {
  if (!raw) return SERVE_EMPTY;
  try {
    const v: unknown = JSON.parse(raw);
    if (typeof v !== "object" || v === null) return SERVE_EMPTY;
    const o = v as Record<string, unknown>;
    const seen = new Set<Call>();
    const blocks = Array.isArray(o.blocks)
      ? o.blocks.flatMap((b): ServeTarget[] => {
          if (typeof b !== "object" || b === null) return [];
          const r = b as Record<string, unknown>;
          if (!isCall(r.name) || seen.has(r.name)) return [];
          if (!isNum(r.from_centre_m) || !isNum(r.from_net_m) || !isNum(r.half_width_m) || !isNum(r.half_depth_m)) return [];
          seen.add(r.name);
          return [inBox({ name: r.name, from_centre_m: r.from_centre_m, from_net_m: r.from_net_m, half_width_m: r.half_width_m, half_depth_m: r.half_depth_m })];
        })
      : [];
    if (blocks.length === 0) return SERVE_EMPTY;
    const current = isNum(o.current) ? clamp(Math.round(o.current), 0, blocks.length - 1) : 0;
    return { side: o.side === "ad" ? "ad" : "deuce", blocks, current };
  } catch {
    return SERVE_EMPTY;
  }
}

/** The first call no block uses yet, or null when every target has a block. */
export function nextCall(blocks: readonly ServeTarget[]): Call | null {
  const taken = new Set(blocks.map((b) => b.name));
  return CALLS.find((c) => !taken.has(c)) ?? null;
}
