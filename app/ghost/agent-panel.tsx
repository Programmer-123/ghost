"use client";

// The coach agent panel: Claude runs the session by calling tools, and every call streams in as
// it happens. MEASURED numbers are orange, PREDICTED cyan, MOCK grey, ASSUMED outlined. The text
// arrives one sentence at a time, each already checked against the numbers the tools returned
// (services/coach/session_agent.py); the page never shows an unchecked sentence. Recorded runs
// under /agent-runs/ replay here, labelled RECORDED, with no service and no API key.

import { useEffect, useReducer, useRef, useState, type FormEvent, type ReactNode } from "react";
import { CircleAlert, CircleCheck, FastForward, History, LoaderCircle, Play, RefreshCw, Send, Square, Wrench } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import {
  EMPTY,
  formatQuantity,
  isQuantity,
  latestCue,
  latestShow,
  parseSse,
  reduce,
  replaySchedule,
  type AgentEvent,
  type Item,
  type Quantity,
  type RecordedRun,
  type RunIndexEntry,
  type ShowDisplay,
  type ToolItem,
  type Transcript,
  type Turn,
} from "./agent-events";
import { AgentWall } from "./agent-wall";
import { GHOST_COLOUR, YOU_COLOUR } from "./colours";
import { look } from "./look";
import "./swing-view.css";

type Status =
  | { state: "loading" }
  | { state: "offline" }
  | {
      state: "ready";
      available: boolean;
      model?: string;
      session?: string;
      mock?: boolean;
      hits?: number;
      blocks?: string[];
      reason?: string;
    };

type Action = { kind: "event"; event: AgentEvent } | { kind: "reset" };

function transcriptReducer(state: Transcript, action: Action): Transcript {
  return action.kind === "reset" ? EMPTY : reduce(state, action.event);
}

const SUGGESTIONS = ["Coach my last block of hits.", "Score my retest against the logged prediction."];

// ---- helpers --------------------------------------------------------------------------------

function isRecord(x: unknown): x is Record<string, unknown> {
  return typeof x === "object" && x !== null && !Array.isArray(x);
}

function get(x: unknown, ...path: (string | number)[]): unknown {
  let cur: unknown = x;
  for (const key of path) {
    if (Array.isArray(cur) && typeof key === "number") cur = cur[key];
    else if (isRecord(cur) && typeof key === "string") cur = cur[key];
    else return undefined;
  }
  return cur;
}

function q(x: unknown): Quantity | null {
  return isQuantity(x) ? x : null;
}

function str(x: unknown): string | null {
  return typeof x === "string" ? x : typeof x === "number" ? String(x) : null;
}

const LABEL_STYLE: Record<string, { color?: string; className: string }> = {
  MEASURED: { color: YOU_COLOUR, className: "" },
  PREDICTED: { color: GHOST_COLOUR, className: "" },
  MOCK: { className: "text-muted-foreground border-dashed" },
  ASSUMED: { className: "text-muted-foreground" },
};

function LabelTag({ label }: { label: string }) {
  const style = LABEL_STYLE[label] ?? LABEL_STYLE.ASSUMED;
  return (
    <span
      className={cn("rounded-full border px-1.5 py-px font-mono text-[10px] font-bold tracking-wider", style.className)}
      style={style.color ? { color: style.color, borderColor: `${style.color}66` } : undefined}
    >
      {label}
    </span>
  );
}

function Value({ value }: { value: Quantity | null }) {
  if (!value) return <span className="text-muted-foreground">not measured</span>;
  const style = LABEL_STYLE[value.label];
  return (
    <span className="inline-flex items-center gap-1.5">
      <span className={cn(look.value, "font-semibold")} style={style?.color ? { color: style.color } : undefined}>
        {formatQuantity(value)}
      </span>
      <LabelTag label={value.label} />
    </span>
  );
}

function Range({ low, high }: { low: Quantity | null; high: Quantity | null }) {
  if (!low || !high) return null;
  return (
    <span className="text-xs text-muted-foreground tabular-nums">
      range {formatQuantity(low)} to {formatQuantity(high)}
    </span>
  );
}

function YesNo({ yes, text }: { yes: unknown; text: string }) {
  if (typeof yes !== "boolean") return null;
  return (
    <span className={cn("text-xs font-semibold", yes ? "text-primary" : "text-destructive")}>
      {yes ? "yes" : "no"}
      <span className="sr-only"> {text}</span>
    </span>
  );
}

// ---- tool cards -----------------------------------------------------------------------------

type Row = { label: string; value: ReactNode };

function inputSummary(tool: ToolItem): string {
  const input = tool.input ?? {};
  const ids = Array.isArray(input.hit_ids) ? input.hit_ids : null;
  const parts: string[] = [];
  if (ids) parts.push(ids.length === 1 ? String(ids[0]) : `${ids.length} hits`);
  for (const key of ["hit_id", "change", "fix", "size", "n", "view", "prediction_id"]) {
    const v = input[key];
    if (v !== undefined && v !== null) parts.push(key === "size" ? `size ${v}` : key === "n" ? `last ${v}` : String(v));
  }
  return parts.join(" · ");
}

function rowsFor(tool: ToolItem): Row[] {
  const r = tool.result;
  switch (tool.name) {
    case "get_session": {
      const blocks = get(r, "blocks");
      return [
        { label: "Player", value: str(get(r, "player")) },
        { label: "Hits", value: `${str(get(r, "hits")) ?? "?"} (${str(get(r, "clean_hits")) ?? "?"} clean)` },
        { label: "Blocks", value: Array.isArray(blocks) ? blocks.map((b) => str(get(b, "block"))).join(", ") : null },
        { label: "Wall times", value: <><Value value={q(get(r, "trust", "wall_time", "usable"))} /> {str(get(r, "trust", "wall_time", "verdict"))}</> },
        { label: "Speed uncertainty", value: <Value value={q(get(r, "trust", "speed_uncertainty_median"))} /> },
      ];
    }
    case "get_swing":
      return [
        { label: "Launch speed", value: <Value value={q(get(r, "ball", "speed_launch_mps"))} /> },
        { label: "Wall point", value: <><Value value={q(get(r, "ball", "wall_x_m"))} /> across, <Value value={q(get(r, "ball", "wall_y_m"))} /> up</> },
        { label: "Miss", value: <Value value={q(get(r, "ball", "miss_cm"))} /> },
        { label: "Shoulder turn at contact", value: <Value value={q(get(r, "body_at_contact", "shoulder_turn_deg"))} /> },
        { label: "Elbow", value: <Value value={q(get(r, "body_at_contact", "elbow_deg"))} /> },
      ];
    case "get_history":
      return [
        { label: "Hits", value: str(get(r, "hits_returned")) },
        {
          label: "Miss, first half → second half",
          value: <><Value value={q(get(r, "trends", "miss_m", "first_half_mean"))} /> → <Value value={q(get(r, "trends", "miss_m", "second_half_mean"))} /></>,
        },
        { label: "Notebook lines", value: str(Array.isArray(get(r, "notebook")) ? (get(r, "notebook") as unknown[]).length : 0) },
      ];
    case "find_smallest_fix": {
      const cands = get(r, "candidates");
      const rows: Row[] = Array.isArray(cands)
        ? cands.slice(0, 4).map((c) => ({
            label: `${str(get(c, "fix"))} ${q(get(c, "size")) ? formatQuantity(q(get(c, "size")) as Quantity) : ""}`,
            value: get(c, "gain") ? (
              <span className="flex flex-col gap-0.5">
                <span><Value value={q(get(c, "gain", "middle"))} /> closer{get(c, "clears_zero") ? "" : ", not backed"}</span>
                <Range low={q(get(c, "gain", "low"))} high={q(get(c, "gain", "high"))} />
              </span>
            ) : (
              <span className="text-xs text-muted-foreground">{str(get(c, "why_no_gain"))}</span>
            ),
          }))
        : [];
      const rec = get(r, "recommended");
      rows.push({ label: "Pick", value: rec ? <strong>{str(get(rec, "fix"))}</strong> : <span>{str(get(r, "decline"))}</span> });
      return rows;
    }
    case "simulate":
      if (get(r, "available") === false) return [{ label: "No prediction", value: str(get(r, "why")) }];
      return [
        { label: "Change", value: <><Value value={q(get(r, "change", "from"))} /> → <Value value={q(get(r, "change", "to"))} /></> },
        {
          label: "Gain",
          value: (
            <span className="flex flex-col gap-0.5">
              <Value value={q(get(r, "gain", "middle"))} />
              <Range low={q(get(r, "gain", "low"))} high={q(get(r, "gain", "high"))} />
            </span>
          ),
        },
        { label: "Miss", value: <><Value value={q(get(r, "ball_now", "miss"))} /> → <Value value={q(get(r, "ball_after", "miss"))} /></> },
      ];
    case "show":
      return [{ label: "Caption", value: str(get(r, "display", "caption")) }];
    case "log_prediction":
      return [
        { label: "Prediction", value: <span className="font-mono text-xs">{str(get(r, "prediction_id"))}</span> },
        {
          label: "Predicted gain",
          value: (
            <span className="flex flex-col gap-0.5">
              <Value value={q(get(r, "predicted_gain", "middle"))} />
              <Range low={q(get(r, "predicted_gain", "low"))} high={q(get(r, "predicted_gain", "high"))} />
            </span>
          ),
        },
        { label: "Locked", value: <span className="font-mono text-xs">hash {str(get(r, "hash"))}…</span> },
      ];
    case "compare_retest":
      return [
        { label: "Measured gain (80% range)", value: <Value value={q(get(r, "measured", "gain"))} /> },
        { label: "Logged prediction", value: <Value value={q(get(r, "logged", "gain", "middle"))} /> },
        { label: "Direction right", value: <YesNo yes={get(r, "verdict", "direction_correct")} text="direction right" /> },
        { label: "Inside the predicted range", value: <YesNo yes={get(r, "verdict", "inside_predicted_range")} text="inside range" /> },
        { label: "Change made", value: <><Value value={q(get(r, "measured", "change_made"))} /> of <Value value={q(get(r, "measured", "change_asked"))} /></> },
      ];
    case "remember":
      return [{ label: "Notebook lines", value: str(get(r, "notes_in_notebook")) }];
    default:
      return [];
  }
}

function ToolCard({ tool }: { tool: ToolItem }) {
  const rows = tool.status === "done" ? rowsFor(tool).filter((row) => row.value !== null && row.value !== "") : [];
  return (
    <li className="rounded-2xl border bg-(--media) px-3.5 py-3 text-sm">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
        <Wrench aria-hidden className="size-3.5 text-muted-foreground" />
        <span className="font-mono text-[13px] font-semibold">{tool.name}</span>
        {tool.input && <span className="min-w-0 truncate text-xs text-muted-foreground">{inputSummary(tool)}</span>}
        <span className="ml-auto">
          {tool.status === "running" && (
            <span role="status" className="inline-flex items-center gap-1 text-xs text-muted-foreground">
              <LoaderCircle aria-hidden className="size-3.5 motion-safe:animate-spin" /> running
            </span>
          )}
          {tool.status === "done" && <CircleCheck aria-label="done" className="size-4 text-primary" />}
          {tool.status === "error" && <CircleAlert aria-label="tool error" className="size-4 text-destructive" />}
        </span>
      </div>
      {tool.status === "error" && tool.error && <p className="mt-1.5 text-xs text-destructive">{tool.error}</p>}
      {rows.length > 0 && (
        <dl className="mt-2.5 grid grid-cols-1 gap-x-4 gap-y-1.5 sm:grid-cols-[minmax(8rem,auto)_1fr]">
          {rows.map((row, i) => (
            <div key={i} className="contents">
              <dt className="text-xs text-muted-foreground">{row.label}</dt>
              <dd className="min-w-0 text-[13px]">{row.value}</dd>
            </div>
          ))}
        </dl>
      )}
      {tool.status === "done" && tool.result !== undefined && (
        <details className="mt-2">
          <summary className="cursor-pointer text-xs text-muted-foreground hover:text-foreground">Raw result</summary>
          <pre className="mt-1.5 max-h-64 overflow-auto rounded-lg bg-background p-2 text-[11px] leading-snug">
            {JSON.stringify(tool.result, null, 1)}
          </pre>
        </details>
      )}
    </li>
  );
}

// ---- the transcript ---------------------------------------------------------------------------

function CueCard({ cue }: { cue: string }) {
  return (
    <div className="rounded-2xl border px-4 py-3" style={{ borderColor: `${GHOST_COLOUR}80`, background: `${GHOST_COLOUR}14` }}>
      <p className={look.label} style={{ color: GHOST_COLOUR }}>Spoken cue</p>
      <p className="ghost-swing-title mt-1 text-lg leading-snug text-balance">{cue}</p>
    </div>
  );
}

function ItemView({ item }: { item: Item }) {
  switch (item.kind) {
    case "text":
      return <p className="text-[15px] leading-relaxed whitespace-pre-wrap text-pretty">{item.text.trim()}</p>;
    case "tool": // groupItems puts tool calls in lists; this keeps a lone one valid HTML too
      return <ul><ToolCard tool={item} /></ul>;
    case "show":
      return (
        <p className="text-xs text-muted-foreground">
          On screen: <span className="text-foreground">{item.display.caption}</span>
        </p>
      );
    case "cue":
      return <CueCard cue={item.cue} />;
    case "notice":
      return <p className="text-xs text-muted-foreground italic">{item.message}</p>;
    case "error":
      return (
        <div role="alert" className="rounded-2xl border border-destructive/40 bg-destructive/10 px-4 py-3 text-sm">
          <p className="flex items-center gap-2 font-semibold text-destructive">
            <CircleAlert aria-hidden className="size-4" /> {item.message}
          </p>
          {item.problems && item.problems.length > 0 && (
            <ul className="mt-1.5 list-disc pl-6 text-xs text-muted-foreground">
              {item.problems.map((p) => <li key={p}>{p}</li>)}
            </ul>
          )}
        </div>
      );
  }
}

function groupItems(items: Item[]): (Item | ToolItem[])[] {
  const out: (Item | ToolItem[])[] = [];
  for (const item of items) {
    const last = out[out.length - 1];
    if (item.kind === "tool" && Array.isArray(last)) last.push(item);
    else out.push(item.kind === "tool" ? [item] : item);
  }
  return out;
}

function TurnView({ turn }: { turn: Turn }) {
  const done = turn.done;
  const usage = done?.usage;
  // Everything the model read or wrote this turn; cache reads are part of it, billed at a tenth.
  const tokens = usage
    ? (usage.input_tokens ?? 0) + (usage.cache_creation_input_tokens ?? 0) + (usage.cache_read_input_tokens ?? 0) + (usage.output_tokens ?? 0)
    : null;
  const cached = usage?.cache_read_input_tokens ?? 0;
  return (
    <li className="flex flex-col gap-3">
      {turn.user && (
        <p className="self-end rounded-2xl rounded-br-md bg-secondary px-3.5 py-2 text-sm text-pretty">{turn.user}</p>
      )}
      {groupItems(turn.items).map((entry, i) =>
        Array.isArray(entry) ? (
          <ul key={i} className="flex flex-col gap-2" aria-label="Tool calls">
            {entry.map((tool) => <ToolCard key={tool.id} tool={tool} />)}
          </ul>
        ) : (
          <ItemView key={i} item={entry} />
        ),
      )}
      {done && (
        <p className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-muted-foreground tabular-nums">
          {typeof done.seconds === "number" && <span>{done.seconds.toFixed(0)} s</span>}
          {typeof done.tool_calls === "number" && <span>{done.tool_calls} tool calls</span>}
          {tokens !== null && tokens > 0 && (
            <span>
              {tokens.toLocaleString("en-GB")} tokens{cached > 0 ? ` (${cached.toLocaleString("en-GB")} from cache)` : ""}
            </span>
          )}
          {done.retried && (
            <span>
              number check: rewritten once
              {done.caught_unsourced && done.caught_unsourced.length > 0 ? ` (caught ${done.caught_unsourced.join(", ")})` : ""}
            </span>
          )}
          {done.declined && <span className="text-foreground">declined: no fix it could back</span>}
        </p>
      )}
    </li>
  );
}

function Stage({ display, cue, mock }: { display: ShowDisplay | null; cue: string | null; mock: boolean }) {
  return (
    <div className={cn(look.card, look.pad, "flex flex-col gap-4")}>
      <div className="flex items-center justify-between gap-3">
        <p className={cn(look.label, "text-muted-foreground")}>On screen</p>
        {mock && <LabelTag label="MOCK" />}
      </div>
      {display ? (
        <>
          <p className="ghost-swing-title text-balance">{display.caption}</p>
          {display.wall && <AgentWall display={display} />}
          {display.ghost && (
            <p className="text-xs text-muted-foreground">
              The coach asked for the ghost of clip {display.ghost.clip ?? "(no clip)"} at contact frame{" "}
              {display.ghost.contact_frame ?? "(unknown)"}
              {display.fix && display.fix.size ? <> with {display.fix.fix} by {formatQuantity(display.fix.size)} (PREDICTED)</> : null}.
              This panel does not draw agent ghosts in 3D yet.
            </p>
          )}
        </>
      ) : (
        <p className="text-sm text-muted-foreground">
          When the coach calls show, the front wall with your hits, the target and the PREDICTED landing point appears here.
        </p>
      )}
      {cue && <CueCard cue={cue} />}
    </div>
  );
}

// ---- the panel ------------------------------------------------------------------------------

function isRunEntry(x: unknown): x is RunIndexEntry {
  return isRecord(x) && typeof x.run_id === "string" && typeof x.file === "string" && typeof x.recorded_at === "string";
}

/** Whether the coach service is up, which hit table it will use, and whether live turns can run. */
async function fetchStatus(): Promise<Status> {
  try {
    const res = await fetch("/api/agent/status", { cache: "no-store" });
    const body: unknown = await res.json();
    if (!res.ok || !isRecord(body) || typeof body.available !== "boolean") return { state: "offline" };
    return { state: "ready", ...(body as Omit<Extract<Status, { state: "ready" }>, "state">) };
  } catch {
    return { state: "offline" };
  }
}

/** The recorded runs listed in public/agent-runs/index.json, newest first (empty when there are none). */
async function fetchRuns(): Promise<RunIndexEntry[]> {
  try {
    const res = await fetch("/agent-runs/index.json", { cache: "no-store" });
    const list = get(res.ok ? await res.json() : null, "runs");
    return Array.isArray(list) ? list.filter(isRunEntry) : [];
  } catch {
    return [];
  }
}

function sleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) return reject(signal.reason);
    const timer = setTimeout(resolve, ms);
    signal.addEventListener("abort", () => { clearTimeout(timer); reject(signal.reason); }, { once: true });
  });
}

export function AgentPanel() {
  const [status, setStatus] = useState<Status>({ state: "loading" });
  const [live, dispatchLive] = useReducer(transcriptReducer, EMPTY);
  const [recorded, dispatchRecorded] = useReducer(transcriptReducer, EMPTY);
  const [replaying, setReplaying] = useState<RunIndexEntry | null>(null);
  const [runs, setRuns] = useState<RunIndexEntry[] | null>(null);
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState<"turn" | "replay" | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const skipRef = useRef(false);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const stickRef = useRef(true); // follow new events unless the reader has scrolled up

  useEffect(() => {
    let cancelled = false;
    // Checked again whenever the window regains focus, so starting the service or adding the key
    // shows up without a reload.
    const check = () =>
      void fetchStatus().then((next) => {
        if (!cancelled) setStatus(next);
      });
    check();
    void fetchRuns().then((list) => {
      if (!cancelled) setRuns(list);
    });
    window.addEventListener("focus", check);
    return () => {
      cancelled = true;
      window.removeEventListener("focus", check);
      abortRef.current?.abort();
    };
  }, []);

  const shown = replaying ? recorded : live;
  useEffect(() => {
    // Scroll the transcript box only, never the page, and only while the reader is at the bottom.
    const box = scrollRef.current;
    if (box && stickRef.current) box.scrollTop = box.scrollHeight;
  }, [shown]);

  /** End a turn that failed on this side: show the message and close the turn. */
  const fail = (text: string, user: string, sawTurn: boolean) => {
    if (!sawTurn) dispatchLive({ kind: "event", event: { type: "turn", turn: live.turns.length + 1, user } });
    dispatchLive({ kind: "event", event: { type: "error", kind: "client", message: text } });
    dispatchLive({ kind: "event", event: { type: "done", ok: false } });
  };

  const runTurn = async (text: string) => {
    const trimmed = text.trim();
    if (!trimmed || busy) return;
    setReplaying(null);
    setBusy("turn");
    setMessage("");
    const controller = new AbortController();
    abortRef.current = controller;
    stickRef.current = true;
    let sawTurn = false;
    let sawDone = false;
    try {
      const res = await fetch("/api/agent/turn", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify({ message: trimmed, session_id: live.sessionId }),
        signal: controller.signal,
      });
      if (!res.ok || !res.body) {
        const body: unknown = await res.json().catch(() => null);
        const detail = str(get(body, "detail")) ?? str(get(body, "error"));
        fail(detail ?? `The coach service answered ${res.status}.`, trimmed, false);
        return;
      }
      const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += value;
        const parsed = parseSse(buffer);
        buffer = parsed.rest;
        for (const event of parsed.events) {
          if (event.type === "turn") sawTurn = true;
          if (event.type === "done") sawDone = true;
          dispatchLive({ kind: "event", event });
        }
      }
      if (!sawDone) fail("The coach service stopped in the middle of the turn.", trimmed, sawTurn);
    } catch {
      if (sawDone) {
        // The turn had finished; only the closing of the stream went wrong.
      } else if (controller.signal.aborted) {
        fail("Stopped. This turn is not kept.", trimmed, sawTurn);
      } else {
        fail("Lost the connection to the coach service. Is it still running?", trimmed, sawTurn);
      }
    } finally {
      abortRef.current = null;
      setBusy(null);
      void fetchRuns().then(setRuns);
    }
  };

  const replay = async (entry: RunIndexEntry) => {
    if (busy) return;
    setReplaying(entry);
    dispatchRecorded({ kind: "reset" });
    setBusy("replay");
    skipRef.current = false;
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const res = await fetch(`/agent-runs/${encodeURIComponent(entry.file)}`, { cache: "no-store" });
      if (!res.ok) throw new Error("missing");
      const run = (await res.json()) as RecordedRun;
      for (const { event, delayMs } of replaySchedule(run)) {
        if (!skipRef.current) await sleep(delayMs, controller.signal);
        dispatchRecorded({ kind: "event", event });
      }
    } catch {
      if (!controller.signal.aborted) {
        dispatchRecorded({ kind: "event", event: { type: "error", kind: "client", message: "This recording could not be read." } });
      }
    } finally {
      abortRef.current = null;
      setBusy(null);
    }
  };

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    void runTurn(message);
  };

  const ready = status.state === "ready" ? status : null;
  const canRun = Boolean(ready?.available) && !busy;
  const mock = replaying ? replaying.mock : Boolean(shown.session?.mock ?? ready?.mock);

  return (
    <section aria-labelledby="agent-heading" className="ghost-swing flex flex-col gap-4">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div className="flex flex-col gap-1">
          <p className={cn(look.label, "text-muted-foreground")}>Coach agent</p>
          <h2 id="agent-heading" className="ghost-swing-display text-[22px] leading-tight tracking-[-0.4px] sm:text-[26px]">
            Claude runs the session; the code measures
          </h2>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
          {replaying && <span className={cn(look.chip, "inline-flex items-center border border-foreground/40 text-foreground")}>RECORDED</span>}
          {mock && <span className={cn(look.chip, "inline-flex items-center border border-dashed text-muted-foreground")}>MOCK DATA</span>}
          <span className={cn(look.chip, "inline-flex items-center border")}>Fix finder: RULES, not learned</span>
        </div>
      </header>

      {mock && (
        <p className="rounded-2xl border border-dashed px-4 py-2.5 text-sm text-muted-foreground">
          These hits are made up (a MOCK table for building the agent). Every number from them is labelled MOCK. Real sessions
          replace it as soon as a hit table exists.
        </p>
      )}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(320px,440px)]">
        <div className={cn(look.card, "flex min-h-[22rem] flex-col")}>
          <div
            ref={scrollRef}
            onScroll={(e) => {
              const box = e.currentTarget;
              stickRef.current = box.scrollHeight - box.scrollTop - box.clientHeight < 48;
            }}
            className="max-h-[min(46rem,75svh)] flex-1 overflow-y-auto px-4 py-4 sm:px-6"
            role="log"
            aria-label="Coach transcript"
            aria-busy={busy !== null}
          >
            {shown.turns.length === 0 ? (
              <EmptyState status={status} replaying={replaying} />
            ) : (
              <ol className="flex flex-col gap-6">
                {shown.turns.map((turn, i) => <TurnView key={`${turn.turn}-${i}`} turn={turn} />)}
              </ol>
            )}
          </div>
          <div className="border-t px-4 py-3 sm:px-6">
            {replaying ? (
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-sm text-muted-foreground">
                  Replaying a RECORDED run from {new Date(replaying.recorded_at).toLocaleString("en-GB")}.
                  {replaying.live_api === false ? " It came from the test stub, not the real API." : ""}
                </span>
                <span className="ml-auto flex gap-2">
                  {busy === "replay" && (
                    <Button type="button" variant="outline" size="sm" onClick={() => { skipRef.current = true; }}>
                      <FastForward data-icon="inline-start" aria-hidden /> Show all
                    </Button>
                  )}
                  <Button type="button" variant="outline" size="sm" onClick={() => { abortRef.current?.abort(); setReplaying(null); }}>
                    Back to live
                  </Button>
                </span>
              </div>
            ) : (
              <form onSubmit={onSubmit} className="flex flex-col gap-2">
                <label htmlFor="agent-message" className="sr-only">Message to the coach</label>
                <div className="flex items-end gap-2">
                  <textarea
                    id="agent-message"
                    value={message}
                    onChange={(e) => setMessage(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); void runTurn(message); }
                    }}
                    rows={2}
                    maxLength={2000}
                    disabled={!ready?.available}
                    placeholder={ready?.available ? "Ask the coach to look at your last block…" : "Live turns are off: see below"}
                    className="min-h-11 flex-1 resize-y rounded-xl border bg-background px-3 py-2 text-sm placeholder:text-muted-foreground focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring disabled:opacity-60"
                  />
                  {busy === "turn" ? (
                    <Button type="button" variant="outline" className={look.pill} onClick={() => abortRef.current?.abort()}>
                      <Square data-icon="inline-start" aria-hidden /> Stop
                    </Button>
                  ) : (
                    <Button type="submit" className={look.pill} disabled={!canRun || !message.trim()}>
                      <Send data-icon="inline-start" aria-hidden /> Run turn
                    </Button>
                  )}
                </div>
                <div className="flex flex-wrap gap-2">
                  {SUGGESTIONS.map((s) => (
                    <Button key={s} type="button" variant="outline" size="sm" disabled={!canRun} onClick={() => void runTurn(s)}>
                      {s}
                    </Button>
                  ))}
                </div>
                <StatusLine status={status} onRetry={() => void fetchStatus().then(setStatus)} />
              </form>
            )}
          </div>
        </div>
        <div className="flex flex-col gap-4">
          <Stage display={latestShow(shown)} cue={latestCue(shown)} mock={mock} />
          <RecordedRuns runs={runs} busy={busy !== null} current={replaying} onReplay={(r) => void replay(r)} />
        </div>
      </div>
    </section>
  );
}

function EmptyState({ status, replaying }: { status: Status; replaying: RunIndexEntry | null }) {
  if (replaying) {
    return (
      <p role="status" className="flex items-center gap-2 text-sm text-muted-foreground">
        <LoaderCircle aria-hidden className="size-4 motion-safe:animate-spin" /> Loading the recording…
      </p>
    );
  }
  return (
    <div className="flex flex-col gap-2 text-sm text-muted-foreground">
      <p className="text-foreground">Each turn, Claude looks at your hits, asks the code for the smallest fix, checks it, writes the prediction down, shows the ghost and gives you one spoken cue.</p>
      <p>
        It can only quote numbers its tools returned in that turn: a checker reads every sentence before it reaches this page. If no
        change is predicted to help even at the low end of its range, it says so and gives no fix.
      </p>
      {status.state === "loading" && <p role="status">Checking the coach service…</p>}
    </div>
  );
}

function StatusLine({ status, onRetry }: { status: Status; onRetry: () => void }) {
  if (status.state === "loading") return null;
  if (status.state === "offline") {
    return (
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <p className="min-w-0 flex-1 text-xs text-muted-foreground">
          The coach service is not running, so live turns are off. Start it from services/:{" "}
          <code className="font-mono break-all">python -m uvicorn pipeline.server:app --port 8000</code>. Recorded runs still replay.
        </p>
        <Button type="button" variant="outline" size="sm" onClick={onRetry}>
          <RefreshCw data-icon="inline-start" aria-hidden /> Check again
        </Button>
      </div>
    );
  }
  if (!status.available) {
    return (
      <p className="text-xs text-muted-foreground">
        {status.reason ?? "Live turns need ANTHROPIC_API_KEY in .env.local at the repo root; restart the service after adding it."} Recorded runs still replay.
      </p>
    );
  }
  return (
    <p className="text-xs text-muted-foreground">
      Session {status.session} · {status.hits} hits{status.model ? ` · ${status.model}` : ""}. Every turn is recorded for replay.
    </p>
  );
}

function RecordedRuns({
  runs,
  busy,
  current,
  onReplay,
}: {
  runs: RunIndexEntry[] | null;
  busy: boolean;
  current: RunIndexEntry | null;
  onReplay: (run: RunIndexEntry) => void;
}) {
  return (
    <div className={cn(look.card, look.pad, "flex flex-col gap-3")}>
      <p className={cn(look.label, "flex items-center gap-2 text-muted-foreground")}>
        <History aria-hidden className="size-3.5" /> Recorded runs
      </p>
      {runs === null ? (
        <p role="status" className="text-sm text-muted-foreground">Loading…</p>
      ) : runs.length === 0 ? (
        <p className="text-sm text-muted-foreground">No recorded runs yet. Every live turn is saved here and can be replayed without a key.</p>
      ) : (
        <ul className="flex flex-col gap-2">
          {runs.slice(0, 8).map((run) => (
            <li key={run.run_id} className="flex items-center gap-3 text-sm">
              <span className="min-w-0 flex-1">
                <span className="block truncate">{new Date(run.recorded_at).toLocaleString("en-GB")}</span>
                <span className="block truncate text-xs text-muted-foreground">
                  {run.session} · {run.turns} {run.turns === 1 ? "turn" : "turns"}{run.mock ? " · MOCK" : ""}
                  {run.live_api === false ? " · test stub, not the real API" : ""}
                </span>
              </span>
              <Button
                type="button"
                variant="outline"
                size="sm"
                disabled={busy}
                aria-label={`Replay the run from ${new Date(run.recorded_at).toLocaleString("en-GB")}`}
                aria-pressed={current?.run_id === run.run_id}
                onClick={() => onReplay(run)}
              >
                <Play data-icon="inline-start" aria-hidden /> Replay
              </Button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
