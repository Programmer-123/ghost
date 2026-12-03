// The click-to-fix page's data: the local service's /fix routes (services/measure/fixes.py, whose docstring
// is the contract), reached through the same-origin proxy as /api/fix/... Every answer is checked here
// before the page draws it; the page never works a number out, it only shows what the service sent.

export type Source = "auto" | "hand" | "failed" | null;

export type FrameWindow = { first: number; last: number; t_s: number[] };

export type Mapping =
  | { spot: string | null; ok: true; basis: string }
  | { spot: string | null; ok: false; why: string };

/** Where the service put a clicked ball on the front wall (or why it couldn't). */
export type Mapped = {
  ok: boolean;
  wall_x_m: number | null;
  wall_y_m: number | null;
  miss_m: number | null;
  basis: string | null;
  why: string | null;
};

/** The fix in force for a hit (its latest fix in fixes.jsonl that no undo took back). */
export type HandState = {
  fix_id: string;
  at: string | null;
  contact_frame: number | null;
  wall_frame: number | null;
  ball_px: [number, number] | null;
  wall_time: "sound" | "hand" | null;
  mapped: Mapped | null;
};

export type FlaggedHit = {
  hit_id: string;
  hit_no: number | null;
  block: string | null;
  player_id: string | null;
  clip: string;
  why: string[];
  flags: string[];
  clean: boolean;
  src: { contact: Source; wall_time: Source; wall_point: Source };
  fps: number;
  frame_count: number;
  frame_times: string;
  contact: {
    start: number;
    table_frame: number | null;
    basis: string;
    travel_ms: number;
    t_heard_s: number | null;
    window: FrameWindow;
  };
  wall: {
    start: number;
    sound_frame: number | null;
    has_sound: boolean;
    basis: string;
    travel_ms: number;
    t_heard_s: number | null;
    window: FrameWindow;
  };
  table: { wall_x_m: number | null; wall_y_m: number | null; speed_launch_mps: number | null; flight_time_s: number | null };
  mapping: Mapping;
  hand: HandState | null;
};

export type HitList = {
  session: string;
  label: "MEASURED" | "MOCK";
  hits: number;
  flagged: FlaggedHit[];
  notListed: { hit_id: string | null; why: string }[];
  fixed: number;
  fixesFile: string;
  unreadableLines: number;
};

export type SaveBody = {
  hit_id: string;
  contact_frame: number | null;
  wall_frame: number | null;
  ball_px: [number, number] | null;
};

export type Saved = { id: string; at: string | null; changed: string[]; mapped: Mapped | null };

/** offline: the proxy can't reach the service (502). missing: no such session or hit (404). */
export class FixApiError extends Error {
  constructor(
    message: string,
    readonly kind: "offline" | "missing" | "refused" | "broken",
  ) {
    super(message);
  }
}

type Json = Record<string, unknown>;

function isRecord(x: unknown): x is Json {
  return typeof x === "object" && x !== null && !Array.isArray(x);
}
function isNum(x: unknown): x is number {
  return typeof x === "number" && Number.isFinite(x);
}
function isInt(x: unknown): x is number {
  return Number.isInteger(x) && (x as number) >= 0;
}
function str(x: unknown): string | null {
  return typeof x === "string" ? x : null;
}
function num(x: unknown): number | null {
  return isNum(x) ? x : null;
}
function intOrNull(x: unknown): number | null {
  return isInt(x) ? x : null;
}
function strings(x: unknown): string[] {
  return Array.isArray(x) ? x.filter((s): s is string => typeof s === "string") : [];
}
function source(x: unknown): Source {
  return x === "auto" || x === "hand" || x === "failed" ? x : null;
}
function pair(x: unknown): [number, number] | null {
  return Array.isArray(x) && x.length === 2 && isNum(x[0]) && isNum(x[1]) ? [x[0], x[1]] : null;
}

function bad(what: string): never {
  throw new FixApiError(`The service sent ${what} this page doesn't understand. Restart it from the latest code.`, "broken");
}

function frameWindow(x: unknown): FrameWindow {
  if (!isRecord(x) || !isInt(x.first) || !isInt(x.last) || !Array.isArray(x.t_s) || !x.t_s.every(isNum)) bad("a frame window");
  if (x.last < x.first || x.t_s.length !== x.last - x.first + 1) bad("a frame window");
  return { first: x.first, last: x.last, t_s: x.t_s as number[] };
}

function mapped(x: unknown): Mapped | null {
  if (!isRecord(x) || typeof x.ok !== "boolean") return null;
  return {
    ok: x.ok,
    wall_x_m: num(x.wall_x_m),
    wall_y_m: num(x.wall_y_m),
    miss_m: num(x.miss_m),
    basis: str(x.basis),
    why: str(x.why),
  };
}

function hand(x: unknown): HandState | null {
  if (!isRecord(x) || typeof x.fix_id !== "string") return null;
  return {
    fix_id: x.fix_id,
    at: str(x.at),
    contact_frame: intOrNull(x.contact_frame),
    wall_frame: intOrNull(x.wall_frame),
    ball_px: pair(x.ball_px),
    wall_time: x.wall_time === "sound" || x.wall_time === "hand" ? x.wall_time : null,
    mapped: mapped(x.mapped),
  };
}

export function parseHit(x: unknown): FlaggedHit {
  if (!isRecord(x) || typeof x.hit_id !== "string" || typeof x.clip !== "string") bad("a hit");
  const c = x.contact;
  const w = x.wall;
  const src = isRecord(x.src) ? x.src : {};
  const table = isRecord(x.table) ? x.table : {};
  const m = x.mapping;
  if (!isRecord(c) || !isInt(c.start) || !isRecord(w) || !isInt(w.start) || !isNum(x.fps) || !isInt(x.frame_count)) {
    bad("a hit");
  }
  if (!isRecord(m) || typeof m.ok !== "boolean") bad("a wall mapping");
  return {
    hit_id: x.hit_id,
    hit_no: intOrNull(x.hit_no),
    block: str(x.block),
    player_id: str(x.player_id),
    clip: x.clip,
    why: strings(x.why),
    flags: strings(x.flags),
    clean: x.clean === true,
    src: { contact: source(src.contact), wall_time: source(src.wall_time), wall_point: source(src.wall_point) },
    fps: x.fps,
    frame_count: x.frame_count,
    frame_times: str(x.frame_times) ?? "",
    contact: {
      start: c.start,
      table_frame: intOrNull(c.table_frame),
      basis: str(c.basis) ?? "",
      travel_ms: num(c.travel_ms) ?? 0,
      t_heard_s: num(c.t_heard_s),
      window: frameWindow(c.window),
    },
    wall: {
      start: w.start,
      sound_frame: intOrNull(w.sound_frame),
      has_sound: w.has_sound === true,
      basis: str(w.basis) ?? "",
      travel_ms: num(w.travel_ms) ?? 0,
      t_heard_s: num(w.t_heard_s),
      window: frameWindow(w.window),
    },
    table: {
      wall_x_m: num(table.wall_x_m),
      wall_y_m: num(table.wall_y_m),
      speed_launch_mps: num(table.speed_launch_mps),
      flight_time_s: num(table.flight_time_s),
    },
    mapping: m.ok
      ? { spot: str(m.spot), ok: true, basis: str(m.basis) ?? "" }
      : { spot: str(m.spot), ok: false, why: str(m.why) ?? "no wall mapping" },
    hand: hand(x.hand),
  };
}

export function parseHitList(x: unknown): HitList {
  if (!isRecord(x) || typeof x.session !== "string" || !Array.isArray(x.flagged) || !isInt(x.hits)) bad("a hit list");
  return {
    session: x.session,
    label: x.label === "MOCK" ? "MOCK" : "MEASURED",
    hits: x.hits,
    flagged: x.flagged.map(parseHit),
    notListed: Array.isArray(x.not_listed)
      ? x.not_listed.filter(isRecord).map((n) => ({ hit_id: str(n.hit_id), why: str(n.why) ?? "" }))
      : [],
    fixed: isInt(x.fixed) ? x.fixed : 0,
    fixesFile: str(x.fixes_file) ?? "fixes.jsonl",
    unreadableLines: isInt(x.unreadable_lines) ? x.unreadable_lines : 0,
  };
}

/** The service's own words for a failed request, else a plain line for its status. */
async function failure(res: Response): Promise<FixApiError> {
  let detail: string | null = null;
  try {
    const body: unknown = await res.json();
    if (isRecord(body)) detail = str(body.detail) ?? str(body.error);
  } catch {
    detail = null;
  }
  if (res.status === 502) {
    return new FixApiError("The local service isn't running. Start it on port 8000, then try again.", "offline");
  }
  if (res.status === 404) return new FixApiError(detail ?? "Not found.", "missing");
  if (res.status === 409 || res.status === 422) return new FixApiError(detail ?? "The service refused that.", "refused");
  return new FixApiError(detail ?? `The service answered ${res.status}.`, "broken");
}

async function call(path: string, init?: RequestInit): Promise<unknown> {
  let res: Response;
  try {
    res = await fetch(`/api/fix/${path}`, { cache: "no-store", ...init });
  } catch {
    throw new FixApiError("The page couldn't reach its own server. Is npm run dev still running?", "offline");
  }
  if (!res.ok) throw await failure(res);
  try {
    return await res.json();
  } catch {
    bad("an answer");
  }
}

export async function loadSessions(): Promise<string[]> {
  const body = await call("sessions");
  return isRecord(body) ? strings(body.sessions) : [];
}

export async function loadHits(session: string): Promise<HitList> {
  return parseHitList(await call(`${encodeURIComponent(session)}/hits`));
}

export async function saveFix(session: string, body: SaveBody): Promise<{ saved: Saved; hit: FlaggedHit }> {
  const out = await call(`${encodeURIComponent(session)}/save`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!isRecord(out) || !isRecord(out.saved) || typeof out.saved.id !== "string") bad("a save");
  return {
    saved: { id: out.saved.id, at: str(out.saved.at), changed: strings(out.saved.changed), mapped: mapped(out.saved.mapped) },
    hit: parseHit(out.hit),
  };
}

export async function undoFix(session: string, hitId: string): Promise<{ undone: string; hit: FlaggedHit }> {
  const out = await call(`${encodeURIComponent(session)}/undo`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ hit_id: hitId }),
  });
  if (!isRecord(out) || typeof out.undone !== "string") bad("an undo");
  return { undone: out.undone, hit: parseHit(out.hit) };
}

export function frameUrl(session: string, hitId: string, frame: number): string {
  const q = new URLSearchParams({ hit: hitId, frame: String(frame) });
  return `/api/fix/${encodeURIComponent(session)}/frame?${q.toString()}`;
}

/** A frame's time on the clip's audio clock, from the window the service sent (null outside it). */
export function frameTime(window: FrameWindow, frame: number): number | null {
  const i = frame - window.first;
  return i >= 0 && i < window.t_s.length ? window.t_s[i] : null;
}
