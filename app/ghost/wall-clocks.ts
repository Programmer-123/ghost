// Data for the "Measured on court" section (Prompt 11 items 4 and 5): the front-wall panel and the
// three-clock strip. Pure functions, no React. Nothing here measures anything: the service
// (services/measure/wall_clocks.py) reads the hit table and the session's recordings, and the agent's
// own tools give the PREDICTED point. This file checks the JSON before anything is drawn, and holds the
// clearly labelled MOCK example the strip shows when the service has no recording for a hit.
//
//   GET /api/measure/wall               -> WallData
//   GET /api/measure/clocks/{hit_id}    -> ThreeClocks (404 with {detail} when there is no recording)

import { isQuantity, type Quantity, type Transcript } from "./agent-events";

// ---- the front wall -----------------------------------------------------------------------------

/** One hit where it struck the front wall. x is from the side wall on the player's forehand side. */
export type WallHit = {
  hit_id: string;
  block: string;
  hit_no: number | null;
  clean: boolean;
  wall_x_m: number | null;
  wall_y_m: number | null;
  /** One-sigma uncertainty of the wall point, m. */
  wall_unc_m: number | null;
  miss_m: number | null;
  /** "auto" (the measuring code), "hand" (clicked by hand on the video), "failed" or null. */
  src_wall_point: string | null;
  /** MEASURED or MOCK when the hit has a wall point, else null. */
  label: string | null;
  /** Why there is no wall point, e.g. "wall point not measured yet". */
  why_not: string | null;
};

export type WallCourt = {
  width_m: number;
  tin_m: number;
  service_line_m: number;
  out_line_m: number;
  x_from: string;
  source?: string;
};

export type WallData = {
  session: string;
  mock: boolean;
  /** MEASURED, or MOCK for the made-up fixture table. */
  label: string;
  hand: "right" | "left";
  player: string;
  court: WallCourt;
  /** From session.yaml: MEASURED (tape-measured), ASSUMED or MOCK. */
  target: { wall_x_m: number; wall_y_m: number; label: string };
  hits: WallHit[];
  measured: number;
  hand_clicked: number;
  not_measured: number;
  why_not: [string, number][];
};

/** The standard court, only to draw an empty wall while the service is offline (services/physics/ball.py). */
export const STANDARD_COURT: WallCourt = {
  width_m: 6.4,
  tin_m: 0.48,
  service_line_m: 1.78,
  out_line_m: 4.57,
  x_from: "forehand side wall",
};

function isRecord(x: unknown): x is Record<string, unknown> {
  return typeof x === "object" && x !== null && !Array.isArray(x);
}

function num(x: unknown): number | null {
  return typeof x === "number" && Number.isFinite(x) ? x : null;
}

function text(x: unknown): string | null {
  return typeof x === "string" ? x : null;
}

function parseCourt(x: unknown): WallCourt | null {
  if (!isRecord(x)) return null;
  const width = num(x.width_m);
  const tin = num(x.tin_m);
  const service = num(x.service_line_m);
  const out = num(x.out_line_m);
  if (width === null || tin === null || service === null || out === null) return null;
  if (!(width > 0 && tin > 0 && service > tin && out > service)) return null;
  return { width_m: width, tin_m: tin, service_line_m: service, out_line_m: out, x_from: text(x.x_from) ?? "forehand side wall", source: text(x.source) ?? undefined };
}

function parseHit(x: unknown): WallHit | null {
  if (!isRecord(x) || typeof x.hit_id !== "string" || x.hit_id === "") return null;
  const wx = num(x.wall_x_m);
  const wy = num(x.wall_y_m);
  const has = wx !== null && wy !== null;
  return {
    hit_id: x.hit_id,
    block: text(x.block) ?? "",
    hit_no: num(x.hit_no),
    clean: x.clean === true,
    wall_x_m: has ? wx : null,
    wall_y_m: has ? wy : null,
    wall_unc_m: has ? num(x.wall_unc_m) : null,
    miss_m: has ? num(x.miss_m) : null,
    src_wall_point: text(x.src_wall_point),
    label: has ? (text(x.label) ?? null) : null,
    why_not: has ? null : (text(x.why_not) ?? "not measured"),
  };
}

/** The /measure/wall answer, or null when it isn't one. Hits with half a point count as not measured. */
export function parseWall(x: unknown): WallData | null {
  if (!isRecord(x) || typeof x.session !== "string") return null;
  const court = parseCourt(x.court);
  const target = isRecord(x.target) ? x.target : null;
  const tx = num(target?.wall_x_m);
  const ty = num(target?.wall_y_m);
  if (!court || tx === null || ty === null || !Array.isArray(x.hits)) return null;
  const hits = x.hits.map(parseHit).filter((h): h is WallHit => h !== null);
  const measured = hits.filter((h) => h.wall_x_m !== null).length;
  const whyNot = Array.isArray(x.why_not)
    ? x.why_not.flatMap((e): [string, number][] =>
        Array.isArray(e) && typeof e[0] === "string" && num(e[1]) !== null ? [[e[0], e[1] as number]] : [],
      )
    : [];
  return {
    session: x.session,
    mock: x.mock === true,
    label: x.mock === true ? "MOCK" : (text(x.label) ?? "MEASURED"),
    hand: x.hand === "left" ? "left" : "right",
    player: text(x.player) ?? "",
    court,
    target: { wall_x_m: tx, wall_y_m: ty, label: text(target?.label) ?? "ASSUMED" },
    hits,
    measured,
    hand_clicked: hits.filter((h) => h.wall_x_m !== null && h.src_wall_point === "hand").length,
    not_measured: hits.length - measured,
    why_not: whyNot,
  };
}

// ---- the coach's PREDICTED point ------------------------------------------------------------------

/** Where the agent's tools put the ball with the fix: the ghost's ring on the wall. */
export type CoachPrediction = {
  hit_id: string;
  wall_x_m: number;
  wall_y_m: number;
  /** Low and high across the wall, from the tool, or null when it gave none. */
  range_wall_x_m: [number, number] | null;
  fix: string | null;
  size: Quantity | null;
  /** Which tool result it came from. */
  via: "show" | "simulate";
};

/** What the coach panel shares with the rest of the page: its latest prediction and where it came from. */
export type SharedPrediction = {
  prediction: CoachPrediction;
  /** The hit table's session the run worked on (null when the run didn't say). */
  session: string | null;
  mock: boolean;
  recorded: boolean;
};

function get(x: unknown, ...path: string[]): unknown {
  let cur: unknown = x;
  for (const key of path) {
    if (!isRecord(cur)) return undefined;
    cur = cur[key];
  }
  return cur;
}

function pair(x: unknown): [number, number] | null {
  if (!Array.isArray(x) || x.length !== 2) return null;
  const a = num(x[0]);
  const b = num(x[1]);
  return a === null || b === null ? null : [Math.min(a, b), Math.max(a, b)];
}

/**
 * The most recent PREDICTED wall point in a transcript: the show tool's `wall.predicted`, or a
 * simulate result's `ball_after`, whichever came last. Only points the tools labelled PREDICTED count.
 */
export function latestPrediction(state: Transcript): CoachPrediction | null {
  for (let t = state.turns.length - 1; t >= 0; t -= 1) {
    const items = state.turns[t].items;
    for (let i = items.length - 1; i >= 0; i -= 1) {
      const item = items[i];
      if (item.kind === "show") {
        const p = item.display.wall?.predicted;
        if (p && p.label === "PREDICTED" && num(p.wall_x_m) !== null && num(p.wall_y_m) !== null) {
          return {
            hit_id: item.display.hit_id,
            wall_x_m: p.wall_x_m,
            wall_y_m: p.wall_y_m,
            range_wall_x_m: pair(p.range_wall_x_m),
            fix: item.display.fix?.fix ?? null,
            size: item.display.fix?.size ?? null,
            via: "show",
          };
        }
      } else if (item.kind === "tool" && item.name === "simulate" && item.status === "done") {
        const r = item.result;
        const bx = get(r, "ball_after", "wall_x_m");
        const by = get(r, "ball_after", "wall_y_m");
        const hit = get(r, "hit_id");
        if (get(r, "available") === true && typeof hit === "string" && isQuantity(bx) && isQuantity(by)
            && bx.label === "PREDICTED" && by.label === "PREDICTED" && Number.isFinite(bx.value) && Number.isFinite(by.value)) {
          const size = get(r, "change", "size");
          const fix = get(r, "change", "fix");
          return {
            hit_id: hit,
            wall_x_m: bx.value,
            wall_y_m: by.value,
            range_wall_x_m: pair(bx.range),
            fix: typeof fix === "string" ? fix : null,
            size: isQuantity(size) ? size : null,
            via: "simulate",
          };
        }
      }
    }
  }
  return null;
}

// ---- the three clocks -----------------------------------------------------------------------------

export type SoundLane = {
  t_s: number[];
  level_db: number[];
  bin_ms: number;
  rate_hz: number;
  unit: string;
  quantity?: string;
  peak_db: number | null;
  peak_t_s: number | null;
};

export type FramesLane = {
  t_s: number[];
  /** The clip's frame number of t_s[0]. */
  first_index: number;
  fps: number;
  source: string;
  /** The hit table's contact_frame: the frame nearest the racket sound as the phone heard it. */
  contact_frame: number | null;
  contact_frame_t_s: number | null;
  /** Stretches with dropped frames, [start, end] in s on the phone's clock. */
  gaps_s: [number, number][];
};

export type WatchLane = {
  t_s: number[];
  rate_dps: number[];
  rate_hz: number;
  device: string;
  quantity?: string;
  /** Stretches where the watch wrote no samples, [start, end] in s on the phone's clock. */
  gaps_s: [number, number][];
  peak_rate_dps: number | null;
  peak_t_s: number | null;
  label: string;
};

export type ClockInfo = {
  /** How far the watch's clock mapping could be off at contact, ms (the hit table's sync_unc_ms). */
  offset_unc_ms: number | null;
  sync_unc_ms_table: number | null;
  drift_ppm: number | null;
  method: string | null;
  n_events: number | null;
  rms_ms: number | null;
  label: string | null;
  /** The racket sound's travel time to the phone, ms: it arrives this long after contact. */
  sound_delay_ms: number | null;
  sound_delay_basis: string | null;
};

/**
 * One hit on three clocks. Every time is in seconds on the phone's audio clock (the master clock);
 * the page draws them relative to t_contact_s, the racket sound's onset as the phone heard it.
 */
export type ThreeClocks = {
  /** MEASURED, or MOCK (a synthetic watch file, or the page's own example). */
  label: string;
  hit_id: string;
  session: string;
  clip: string;
  block: string;
  t_contact_s: number;
  t_wall_s: number | null;
  /** The window around contact, s, e.g. [-0.3, 0.3]. */
  window_s: [number, number];
  sound: SoundLane | null;
  frames: FramesLane | null;
  watch: WatchLane | null;
  clock: ClockInfo | null;
  /** Why a lane is empty. */
  missing: { sound?: string; frames?: string; watch?: string };
};

function numbers(x: unknown): number[] | null {
  if (!Array.isArray(x)) return null;
  const out: number[] = [];
  for (const v of x) {
    const n = num(v);
    if (n === null) return null;
    out.push(n);
  }
  return out;
}

function intervals(x: unknown): [number, number][] {
  return Array.isArray(x) ? x.flatMap((g) => (pair(g) ? [pair(g) as [number, number]] : [])) : [];
}

function parseSound(x: unknown): SoundLane | null {
  if (!isRecord(x)) return null;
  const t = numbers(x.t_s);
  const level = numbers(x.level_db);
  if (!t || !level || t.length !== level.length || t.length < 2) return null;
  return {
    t_s: t,
    level_db: level,
    bin_ms: num(x.bin_ms) ?? 0,
    rate_hz: num(x.rate_hz) ?? 0,
    unit: text(x.unit) ?? "dBFS",
    quantity: text(x.quantity) ?? undefined,
    peak_db: num(x.peak_db),
    peak_t_s: num(x.peak_t_s),
  };
}

function parseFrames(x: unknown): FramesLane | null {
  if (!isRecord(x)) return null;
  const t = numbers(x.t_s);
  const fps = num(x.fps);
  if (!t || t.length === 0 || fps === null || fps <= 0) return null;
  return {
    t_s: t,
    first_index: num(x.first_index) ?? 0,
    fps,
    source: text(x.source) ?? "",
    contact_frame: num(x.contact_frame),
    contact_frame_t_s: num(x.contact_frame_t_s),
    gaps_s: intervals(x.gaps_s),
  };
}

function parseWatch(x: unknown): WatchLane | null {
  if (!isRecord(x)) return null;
  const t = numbers(x.t_s);
  const rate = numbers(x.rate_dps);
  const gaps = intervals(x.gaps_s);
  if (!t || !rate || t.length !== rate.length || (t.length === 0 && gaps.length === 0)) return null;
  return {
    t_s: t,
    rate_dps: rate,
    rate_hz: num(x.rate_hz) ?? 0,
    device: text(x.device) ?? "watch",
    quantity: text(x.quantity) ?? undefined,
    gaps_s: gaps,
    peak_rate_dps: num(x.peak_rate_dps),
    peak_t_s: num(x.peak_t_s),
    label: text(x.label) ?? "MEASURED",
  };
}

function parseClock(x: unknown): ClockInfo | null {
  if (!isRecord(x)) return null;
  return {
    offset_unc_ms: num(x.offset_unc_ms),
    sync_unc_ms_table: num(x.sync_unc_ms_table),
    drift_ppm: num(x.drift_ppm),
    method: text(x.method),
    n_events: num(x.n_events),
    rms_ms: num(x.rms_ms),
    label: text(x.label),
    sound_delay_ms: num(x.sound_delay_ms),
    sound_delay_basis: text(x.sound_delay_basis),
  };
}

/** The /measure/clocks answer, or null when it isn't one or has no lane to draw. */
export function parseClocks(x: unknown): ThreeClocks | null {
  if (!isRecord(x) || typeof x.hit_id !== "string") return null;
  const tc = num(x.t_contact_s);
  const win = pair(x.window_s);
  if (tc === null || !win || !(win[0] < 0 && win[1] > 0)) return null;
  const missing = isRecord(x.missing) ? x.missing : {};
  const out: ThreeClocks = {
    label: text(x.label) ?? "MEASURED",
    hit_id: x.hit_id,
    session: text(x.session) ?? "",
    clip: text(x.clip) ?? "",
    block: text(x.block) ?? "",
    t_contact_s: tc,
    t_wall_s: num(x.t_wall_s),
    window_s: win,
    sound: parseSound(x.sound),
    frames: parseFrames(x.frames),
    watch: parseWatch(x.watch),
    clock: parseClock(x.clock),
    missing: {
      sound: text(missing.sound) ?? undefined,
      frames: text(missing.frames) ?? undefined,
      watch: text(missing.watch) ?? undefined,
    },
  };
  return out.sound || out.frames || out.watch ? out : null;
}

/**
 * A made-up hit, labelled MOCK everywhere it shows, so the strip's layout can be seen before a
 * recording reaches the service. Shapes follow a real drive: a sharp racket sound, the wall about
 * 130 ms later, 240 fps frames, a 100 Hz watch whose turn rate peaks at contact (the sound's travel
 * time before the racket sound), and one gap in the watch recording to show how a gap looks.
 */
export function mockClocks(hitId: string): ThreeClocks {
  const tc = 12;
  const delay = 0.0147;
  const wall = 0.128;
  // A fixed pseudo-random floor, so the example looks the same on every render.
  const noise = (k: number) => {
    const s = Math.sin(k * 12.9898) * 43758.5453;
    return s - Math.floor(s);
  };
  const soundT: number[] = [];
  const level: number[] = [];
  for (let k = 0; k < 1200; k += 1) {
    const dt = -0.3 + (k + 0.5) * 0.0005;
    const racket = dt >= 0 ? -5 - dt * 2600 : -200;
    const thump = dt >= wall ? -15 - (dt - wall) * 2200 : -200;
    const floor = -58 + noise(k) * 7;
    soundT.push(Math.round((tc + dt) * 1e5) / 1e5);
    level.push(Math.round(Math.max(floor, racket, thump) * 10) / 10);
  }
  const frameT: number[] = [];
  for (let k = 0; k < 144; k += 1) frameT.push(Math.round((tc - 0.2987 + k / 240) * 1e6) / 1e6);
  const contactIdx = frameT.reduce((best, t, i) => (Math.abs(t - tc) < Math.abs(frameT[best] - tc) ? i : best), 0);
  const watchT: number[] = [];
  const rate: number[] = [];
  const gap: [number, number] = [tc + 0.0413, tc + 0.0973];
  for (let k = 0; k < 60; k += 1) {
    const t = tc - 0.2963 + k * 0.01;
    if (t > gap[0] && t < gap[1]) continue;
    const swing = 1900 * Math.exp(-0.5 * ((t - (tc - delay)) / 0.045) ** 2);
    watchT.push(Math.round(t * 1e6) / 1e6);
    rate.push(Math.round((swing + 25 + noise(k + 7) * 30) * 10) / 10);
  }
  return {
    label: "MOCK",
    hit_id: hitId,
    session: "MOCK",
    clip: "MOCK",
    block: "MOCK",
    t_contact_s: tc,
    t_wall_s: tc + wall,
    window_s: [-0.3, 0.3],
    sound: { t_s: soundT, level_db: level, bin_ms: 0.5, rate_hz: 48000, unit: "dBFS", peak_db: null, peak_t_s: null },
    frames: { t_s: frameT, first_index: 2808, fps: 240, source: "MOCK", contact_frame: 2808 + contactIdx, contact_frame_t_s: frameT[contactIdx], gaps_s: [] },
    watch: { t_s: watchT, rate_dps: rate, rate_hz: 100, device: "watch", gaps_s: [gap], peak_rate_dps: null, peak_t_s: null, label: "MOCK" },
    clock: { offset_unc_ms: null, sync_unc_ms_table: null, drift_ppm: null, method: null, n_events: null, rms_ms: null, label: "MOCK", sound_delay_ms: delay * 1000, sound_delay_basis: "MOCK" },
    missing: {},
  };
}

/** Index of the value in a sorted array nearest x (display only: which sample a readout names). */
export function nearestIndex(sorted: number[], x: number): number {
  if (sorted.length === 0) return -1;
  let lo = 0;
  let hi = sorted.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] < x) lo = mid;
    else hi = mid;
  }
  return Math.abs(sorted[lo] - x) <= Math.abs(sorted[hi] - x) ? lo : hi;
}

/** Times in a lane split where a gap lies between two samples, so a line never bridges a gap. */
export function splitAtGaps(t: number[], gaps: [number, number][]): [number, number][] {
  const runs: [number, number][] = [];
  let start = 0;
  for (let i = 1; i <= t.length; i += 1) {
    const broken = i === t.length || gaps.some(([a, b]) => a < t[i] && b > t[i - 1]);
    if (broken) {
      runs.push([start, i]);
      start = i;
    }
  }
  return runs.filter(([a, b]) => b > a);
}
