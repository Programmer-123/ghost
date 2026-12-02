// The coach agent's event stream (services/coach/session_agent.py) turned into a transcript.
// Pure functions, shared by the live panel and the RECORDED replay. Nothing here measures or
// decides anything: every number on screen is one a tool returned, with the tool's label.

export type Label = "MEASURED" | "PREDICTED" | "MOCK" | "ASSUMED";

/** A number the way the agent's tools return it. */
export type Quantity = {
  value: number;
  unit: string;
  label: string;
  unc?: number;
  note?: string;
  range?: number[];
};

export type WallPoint = { wall_x_m: number | null; wall_y_m: number | null };

export type ShowDisplay = {
  view: "ghost" | "wall" | "both";
  hit_id: string;
  caption: string;
  hand: "right" | "left";
  mock: boolean;
  fix: { fix: string; column: string; size: Quantity | null } | null;
  wall?: {
    width_m: number;
    tin_m: number;
    service_line_m: number;
    out_line_m: number;
    target: { wall_x_m: number; wall_y_m: number; label: string };
    this_hit: WallPoint & { label: string };
    same_block: (WallPoint & { hit_id: string })[];
    predicted: { wall_x_m: number; wall_y_m: number; range_wall_x_m: number[]; label: string } | null;
    /** The reference player's clean hits where they struck (violet), when the reference tools are on. */
    reference?: ReferenceWall;
  };
  ghost?: { clip: string | null; contact_frame: number | null; note: string };
};

/** The reference's measured wall points (coach/reference_tools.py annotate_show), from the forehand side wall. */
export type ReferenceWall = {
  points: { hit_id: string; wall_x_m: number; wall_y_m: number }[];
  /** MEASURED, or MOCK for the made-up reference set. */
  label: string;
  /** "REFERENCE · MEASURED" or "REFERENCE · MOCK". */
  shown_as: string;
  player_id?: string | null;
  x_from?: string;
};

/** A contact sheet the code made (get_contact_sheet, or a watch-both look): the "sheet" event. */
export type ContactSheet = {
  sheet_id: string;
  /** The service's path for its PNG (sheetSrc turns it into the page's). */
  url?: string;
  label?: string | null;
  you?: { hit_id?: string; source?: string; why_not_video?: string | null } | null;
  reference?: {
    hit_id?: string;
    player_id?: string | null;
    chosen?: string;
    mirrored?: boolean;
    source?: string;
    why_not_video?: string | null;
  } | null;
  phases?: string[] | null;
};

export type Verdict = "SUPPORTED" | "NOT SUPPORTED" | "CANNOT MEASURE";

/** One difference Claude saw, as check_difference measured it: the "difference" event. */
export type Difference = {
  verdict: Verdict;
  feature?: string;
  phase?: string;
  direction?: string;
  against?: "reference" | "pro";
  reads_as?: string;
  why?: string;
  /** The screen's words for the verdict, e.g. "looked different, measurement says no". */
  on_screen?: string;
  label?: string;
  reference_player?: string | null;
  you?: { median?: Quantity | null; hits?: number } | null;
  reference?: { median?: Quantity | null; p10?: Quantity | null; p90?: Quantity | null; hits?: number } | null;
  pros?: { median?: Quantity | null; p10?: Quantity | null; p90?: Quantity | null; swings?: number } | null;
  difference?: Quantity | null;
  group_note?: string;
  trust_note?: string;
};

export type SessionInfo = {
  run_id: string;
  session: string;
  mock: boolean;
  hit_table: string;
  player: string;
  model: string;
  fix_finder: string;
};

export type DoneInfo = {
  ok: boolean;
  seconds?: number;
  usage?: Record<string, number>;
  tool_calls?: number;
  retried?: boolean;
  declined?: boolean | null;
  cue?: string | null;
  caught_unsourced?: string[];
  prediction_ids?: string[];
};

export type AgentEvent =
  | { type: "session_id"; session_id: string }
  | ({ type: "session" } & SessionInfo)
  | { type: "turn"; turn: number; user: string }
  | { type: "tool_call"; id: string; name: string }
  | { type: "tool_result"; id: string; name: string; input: Record<string, unknown>; result: unknown }
  | { type: "tool_error"; id: string; name: string; input: Record<string, unknown>; error: string }
  | { type: "show"; display: ShowDisplay }
  | { type: "text"; text: string; msg: number }
  | { type: "retract"; scope: "turn" | "message"; msg?: number; reason: string }
  | { type: "cue"; cue: string }
  | ({ type: "sheet" } & ContactSheet)
  | { type: "difference"; difference: Difference }
  | { type: "error"; kind: string; message: string; problems?: string[] }
  | ({ type: "done"; turn?: number } & DoneInfo);

export type ToolItem = {
  kind: "tool";
  id: string;
  name: string;
  status: "running" | "done" | "error";
  input?: Record<string, unknown>;
  result?: unknown;
  error?: string;
};

export type Item =
  | { kind: "text"; msg: number; text: string }
  | ToolItem
  | { kind: "show"; display: ShowDisplay }
  | { kind: "cue"; cue: string }
  | { kind: "sheet"; sheet: ContactSheet }
  | { kind: "difference"; difference: Difference }
  | { kind: "error"; message: string; problems?: string[] }
  | { kind: "notice"; message: string };

export type Turn = { turn: number; user: string; items: Item[]; done: DoneInfo | null };

export type Transcript = {
  sessionId: string | null;
  session: SessionInfo | null;
  turns: Turn[];
};

export const EMPTY: Transcript = { sessionId: null, session: null, turns: [] };

function withLastTurn(state: Transcript, change: (turn: Turn) => Turn): Transcript {
  if (state.turns.length === 0) {
    // Events before a "turn" event (a replay that starts mid-way) get a turn of their own.
    state = { ...state, turns: [{ turn: 1, user: "", items: [], done: null }] };
  }
  const turns = state.turns.slice();
  turns[turns.length - 1] = change(turns[turns.length - 1]);
  return { ...state, turns };
}

function upsertTool(items: Item[], id: string, update: Partial<ToolItem> & { name: string }): Item[] {
  const index = items.findIndex((item) => item.kind === "tool" && item.id === id);
  if (index === -1) return [...items, { kind: "tool", id, status: "running", ...update }];
  const next = items.slice();
  next[index] = { ...(items[index] as ToolItem), ...update };
  return next;
}

/** Apply one event to the transcript. Unknown events are ignored. */
export function reduce(state: Transcript, event: AgentEvent): Transcript {
  switch (event.type) {
    case "session_id":
      return { ...state, sessionId: event.session_id };
    case "session": {
      const { type: _type, ...info } = event;
      void _type;
      return { ...state, session: info };
    }
    case "turn":
      return { ...state, turns: [...state.turns, { turn: event.turn, user: event.user, items: [], done: null }] };
    case "tool_call":
      return withLastTurn(state, (t) => ({ ...t, items: upsertTool(t.items, event.id, { name: event.name }) }));
    case "tool_result":
      return withLastTurn(state, (t) => ({
        ...t,
        items: upsertTool(t.items, event.id, { name: event.name, status: "done", input: event.input, result: event.result }),
      }));
    case "tool_error":
      return withLastTurn(state, (t) => ({
        ...t,
        items: upsertTool(t.items, event.id, { name: event.name, status: "error", input: event.input, error: event.error }),
      }));
    case "show":
      return withLastTurn(state, (t) => ({ ...t, items: [...t.items, { kind: "show", display: event.display }] }));
    case "text":
      return withLastTurn(state, (t) => {
        const last = t.items[t.items.length - 1];
        if (last?.kind === "text" && last.msg === event.msg) {
          return { ...t, items: [...t.items.slice(0, -1), { ...last, text: last.text + event.text }] };
        }
        return { ...t, items: [...t.items, { kind: "text", msg: event.msg, text: event.text }] };
      });
    case "retract":
      return withLastTurn(state, (t) => ({
        ...t,
        items: [
          ...t.items.filter((item) => item.kind !== "text" || (event.scope === "message" && item.msg !== event.msg)),
          { kind: "notice", message: event.reason },
        ],
      }));
    case "cue":
      return withLastTurn(state, (t) => ({ ...t, items: [...t.items, { kind: "cue", cue: event.cue }] }));
    case "sheet": {
      const { type: _type, ...sheet } = event;
      void _type;
      return withLastTurn(state, (t) => ({ ...t, items: [...t.items, { kind: "sheet", sheet }] }));
    }
    case "difference":
      return withLastTurn(state, (t) => ({ ...t, items: [...t.items, { kind: "difference", difference: event.difference }] }));
    case "error":
      return withLastTurn(state, (t) => ({
        ...t,
        items: [...t.items, { kind: "error", message: event.message, problems: event.problems }],
      }));
    case "done": {
      const { type: _type, turn: _turn, ...done } = event;
      void _type;
      void _turn;
      return withLastTurn(state, (t) => ({
        ...t,
        done,
        // A tool still "running" when the turn ends never finished (the reply was cut off).
        items: t.items.map((item) => (item.kind === "tool" && item.status === "running" ? { ...item, status: "error", error: "did not run" } : item)),
      }));
    }
    default:
      return state;
  }
}

/** Split a Server-Sent Events buffer into complete events and the unfinished rest. */
export function parseSse(buffer: string): { events: AgentEvent[]; rest: string } {
  const events: AgentEvent[] = [];
  const blocks = buffer.split(/\r?\n\r?\n/);
  const rest = blocks.pop() ?? "";
  for (const block of blocks) {
    const data = block
      .split(/\r?\n/)
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).replace(/^ /, ""))
      .join("\n");
    if (!data) continue;
    try {
      const parsed: unknown = JSON.parse(data);
      if (parsed && typeof parsed === "object" && typeof (parsed as { type?: unknown }).type === "string") {
        events.push(parsed as AgentEvent);
      }
    } catch {
      // A malformed event is dropped; the turn's "done" or "error" still arrives.
    }
  }
  return { events, rest };
}

export function isQuantity(x: unknown): x is Quantity {
  return (
    typeof x === "object" &&
    x !== null &&
    typeof (x as Quantity).value === "number" &&
    typeof (x as Quantity).unit === "string" &&
    typeof (x as Quantity).label === "string"
  );
}

const UNIT_WORDS: Record<string, string> = { deg: "°", "deg/s": "°/s", "%": "%" };

/** "42.2 m/s", "13.5°", "96 cm ± 17" */
export function formatQuantity(q: Quantity): string {
  const unit = UNIT_WORDS[q.unit];
  const value = q.value.toLocaleString("en-GB", { maximumFractionDigits: 3 });
  const main = unit ? `${value}${unit}` : `${value} ${q.unit}`;
  if (q.unc === undefined) return main;
  const unc = q.unc.toLocaleString("en-GB", { maximumFractionDigits: 3 });
  return `${main} ± ${unc}${unit ?? ` ${q.unit}`}`;
}

/** The most recent thing the show tool put on screen in a transcript, if any. */
export function latestShow(state: Transcript): ShowDisplay | null {
  for (let t = state.turns.length - 1; t >= 0; t -= 1) {
    const items = state.turns[t].items;
    for (let i = items.length - 1; i >= 0; i -= 1) {
      const item = items[i];
      if (item.kind === "show") return item.display;
    }
  }
  return null;
}

/** The last cue in a transcript, if any. */
export function latestCue(state: Transcript): string | null {
  for (let t = state.turns.length - 1; t >= 0; t -= 1) {
    const cue = state.turns[t].items.findLast((item) => item.kind === "cue");
    if (cue?.kind === "cue") return cue.cue;
  }
  return null;
}

/** The last contact sheet in a transcript, if any. */
export function latestSheet(state: Transcript): ContactSheet | null {
  for (let t = state.turns.length - 1; t >= 0; t -= 1) {
    const sheet = state.turns[t].items.findLast((item) => item.kind === "sheet");
    if (sheet?.kind === "sheet") return sheet.sheet;
  }
  return null;
}

/** Every difference checked in a transcript, in the order they were checked. */
export function differencesIn(state: Transcript): Difference[] {
  return state.turns.flatMap((turn) => turn.items.flatMap((item) => (item.kind === "difference" ? [item.difference] : [])));
}

const SHEET_ID = /^[0-9a-f]{16}$/;

/**
 * Where the page fetches a contact sheet's PNG: the service's route behind the same-origin /api proxy,
 * built from the sheet id alone (16 hex characters), so a recording can't point the page anywhere else.
 */
export function sheetSrc(sheet: ContactSheet): string | null {
  return SHEET_ID.test(sheet.sheet_id) ? `/api/agent/reference/sheets/${sheet.sheet_id}` : null;
}

const UNIT_SUFFIX = /_(dps|deg|mps|ms|m|s|pct|cm)$/;

/** "forearm_roll_at_contact_deg" -> "forearm roll at contact"; "more_open" -> "more open". */
export function words(name: string | undefined): string {
  return (name ?? "").replace(UNIT_SUFFIX, "").replace(/_/g, " ").trim();
}

/** A recorded run as saved under public/agent-runs/ by the service. */
export type RecordedRun = {
  label: "RECORDED";
  run_id: string;
  recorded_at: string;
  session: string;
  mock: boolean;
  /** false when the run came from an injected client (the tests' stub), not the real API. */
  live_api?: boolean;
  turns: { turn: number; user: string; events: (AgentEvent & { t?: number })[] }[];
};

export type RunIndexEntry = {
  run_id: string;
  file: string;
  recorded_at: string;
  session: string;
  mock: boolean;
  live_api?: boolean;
  turns: number;
};

/** A recorded run's events in order, each with the delay before it (ms), gaps capped so replays keep moving. */
export function replaySchedule(run: RecordedRun, maxGapMs = 1200): { event: AgentEvent; delayMs: number }[] {
  const out: { event: AgentEvent; delayMs: number }[] = [];
  for (const turn of run.turns) {
    let last = 0;
    for (const event of turn.events) {
      const t = typeof event.t === "number" ? event.t * 1000 : last;
      out.push({ event, delayMs: Math.max(0, Math.min(maxGapMs, t - last)) });
      last = t;
    }
  }
  return out;
}
