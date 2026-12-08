"use client";

// The coach agent panel: Claude runs the session by calling tools, and every call streams in as
// it happens. MEASURED numbers are orange, PREDICTED cyan, MOCK amber, ASSUMED plain. The text
// arrives one sentence at a time, each already checked against the numbers the tools returned
// (services/coach/session_agent.py); the page never shows an unchecked sentence. Recorded runs
// under /agent-runs/ replay here, labelled RECORDED, with no service and no API key.
//
// Laid out like a flight recorder (the showcase video holds on it, docs/showcase/VIDEO.md 0:35):
// each turn puts the coach's words and its one cue first, and beside them every tool call as one
// ruled line (step, tool, key arguments, key result; the full rows open from the line), then the
// logged prediction as its own block with its LOCKED hash. All of it stays on screen, no click.

import { useEffect, useReducer, useRef, useState, type FormEvent, type ReactNode } from "react";
import { CircleAlert, CircleCheck, FastForward, History, LoaderCircle, Play, RefreshCw, Send, Square } from "lucide-react";
import { HonestyTag, MockNote, Rows, Summary, Tag } from "@/components/ghost/blocks";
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
import { fixName } from "./compare";
import { DevCommand, ForDevelopers } from "./for-developers";
import { usePublishFixChoice, usePublishPrediction } from "./coach-prediction";
import { CueCard, Value } from "./agent-values";
import { look } from "./look";
import { COMPARE_WITH, type CompareWith } from "./reference";
import { DifferenceRow, SheetCard } from "./reference-items";
import { STORED, useStoredChoice } from "./stored-choice";
import { latestPrediction } from "./wall-clocks";
import { latestFixChoice } from "./what-if";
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

/** "1" -> "01": a step or turn number as a read-out. */
function pad(n: number): string {
  return String(n).padStart(2, "0");
}

/** A logged time as the panel shows every date (en-GB); the service's own string if it isn't a date. */
function when(time: string): string {
  const date = new Date(time);
  return Number.isNaN(date.getTime()) ? time : date.toLocaleString("en-GB");
}

function Range({ low, high }: { low: Quantity | null; high: Quantity | null }) {
  if (!low || !high) return null;
  return (
    <span className="font-mono text-[11.5px] text-muted-foreground tabular-nums">
      range {formatQuantity(low)} to {formatQuantity(high)}
    </span>
  );
}

function YesNo({ yes, text }: { yes: unknown; text: string }) {
  if (typeof yes !== "boolean") return null;
  return (
    <span className={cn("font-mono text-xs", yes ? "text-foreground" : "text-destructive")}>
      {yes ? "yes" : "no"}
      <span className="sr-only"> {text}</span>
    </span>
  );
}

// ---- tool calls -----------------------------------------------------------------------------

/** One read-out of a tool's result. `headline`: the one shown on the call's own line; all open from it. */
type Row = { label: string; value: ReactNode; headline?: boolean };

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

/** A value and its range on one line, wrapping under it when narrow. */
function WithRange({ value, low, high }: { value: Quantity | null; low: Quantity | null; high: Quantity | null }) {
  return (
    <span className="inline-flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5">
      <Value value={value} />
      <Range low={low} high={high} />
    </span>
  );
}

function rowsFor(tool: ToolItem): Row[] {
  const r = tool.result;
  switch (tool.name) {
    case "get_session": {
      const blocks = get(r, "blocks");
      return [
        { label: "Player", value: str(get(r, "player")) },
        { label: "Hits", value: `${str(get(r, "hits")) ?? "?"} (${str(get(r, "clean_hits")) ?? "?"} clean)`, headline: true },
        { label: "Blocks", value: Array.isArray(blocks) ? blocks.map((b) => str(get(b, "block"))).join(", ") : null },
        { label: "Wall times", value: <><Value value={q(get(r, "trust", "wall_time", "usable"))} /> {str(get(r, "trust", "wall_time", "verdict"))}</> },
        { label: "Speed uncertainty", value: <Value value={q(get(r, "trust", "speed_uncertainty_median"))} /> },
      ];
    }
    case "get_swing":
      return [
        { label: "Launch speed", value: <Value value={q(get(r, "ball", "speed_launch_mps"))} />, headline: true },
        { label: "Wall point", value: <><Value value={q(get(r, "ball", "wall_x_m"))} /> across, <Value value={q(get(r, "ball", "wall_y_m"))} /> up</> },
        { label: "Miss", value: <Value value={q(get(r, "ball", "miss_cm"))} /> },
        { label: "Shoulder turn at contact", value: <Value value={q(get(r, "body_at_contact", "shoulder_turn_deg"))} /> },
        { label: "Elbow", value: <Value value={q(get(r, "body_at_contact", "elbow_deg"))} /> },
      ];
    case "get_history":
      return [
        { label: "Hits", value: str(get(r, "hits_returned")), headline: true },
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
              <span className="inline-flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5">
                <span><Value value={q(get(c, "gain", "middle"))} /> closer{get(c, "clears_zero") ? "" : ", not backed"}</span>
                <Range low={q(get(c, "gain", "low"))} high={q(get(c, "gain", "high"))} />
              </span>
            ) : (
              <span className="text-xs text-muted-foreground">{str(get(c, "why_no_gain"))}</span>
            ),
          }))
        : [];
      const rec = get(r, "recommended");
      rows.push({
        label: "Pick",
        value: rec ? <strong className="font-mono font-normal text-foreground">{str(get(rec, "fix"))}</strong> : <span>{str(get(r, "decline"))}</span>,
        headline: true,
      });
      return rows;
    }
    case "simulate":
      if (get(r, "available") === false) return [{ label: "No prediction", value: str(get(r, "why")), headline: true }];
      return [
        { label: "Change", value: <><Value value={q(get(r, "change", "from"))} /> → <Value value={q(get(r, "change", "to"))} /></> },
        {
          label: "Gain",
          value: <WithRange value={q(get(r, "gain", "middle"))} low={q(get(r, "gain", "low"))} high={q(get(r, "gain", "high"))} />,
          headline: true,
        },
        { label: "Miss", value: <><Value value={q(get(r, "ball_now", "miss"))} /> → <Value value={q(get(r, "ball_after", "miss"))} /></> },
      ];
    case "show":
      return [{ label: "Caption", value: str(get(r, "display", "caption")), headline: true }];
    case "log_prediction":
      return [
        { label: "Prediction", value: <span className="font-mono text-xs">{str(get(r, "prediction_id"))}</span> },
        {
          label: "Predicted gain",
          value: (
            <WithRange
              value={q(get(r, "predicted_gain", "middle"))}
              low={q(get(r, "predicted_gain", "low"))}
              high={q(get(r, "predicted_gain", "high"))}
            />
          ),
        },
        { label: "Locked", value: <span className="font-mono text-xs">hash {str(get(r, "hash"))}…</span>, headline: true },
      ];
    case "compare_retest":
      return [
        { label: "Measured gain (80% range)", value: <Value value={q(get(r, "measured", "gain"))} />, headline: true },
        { label: "Logged prediction", value: <Value value={q(get(r, "logged", "gain", "middle"))} /> },
        { label: "Direction right", value: <YesNo yes={get(r, "verdict", "direction_correct")} text="direction right" /> },
        { label: "Inside the predicted range", value: <YesNo yes={get(r, "verdict", "inside_predicted_range")} text="inside range" /> },
        { label: "Change made", value: <><Value value={q(get(r, "measured", "change_made"))} /> of <Value value={q(get(r, "measured", "change_asked"))} /></> },
      ];
    case "remember":
      return [{ label: "Notebook lines", value: str(get(r, "notes_in_notebook")), headline: true }];
    default:
      return [];
  }
}

function ToolStatus({ tool }: { tool: ToolItem }) {
  if (tool.status === "running") {
    return (
      <span role="status" className={cn(look.label, "inline-flex items-center gap-1.5 text-[10px] text-muted-foreground")}>
        <LoaderCircle aria-hidden className="size-3 motion-safe:animate-spin" /> running
      </span>
    );
  }
  if (tool.status === "error") return <CircleAlert aria-label="tool error" className="size-3.5 text-destructive" />;
  return <CircleCheck aria-label="done" className="size-3.5 text-(--soft)" />;
}

/**
 * One tool call as one ruled line: its step, its name, its key arguments and its key result. A
 * finished call opens from the line to every read-out and the raw result.
 */
function ToolLine({ tool, step }: { tool: ToolItem; step: number }) {
  const rows = tool.status === "done" ? rowsFor(tool).filter((row) => row.value !== null && row.value !== "") : [];
  const keyRow = rows.find((row) => row.headline) ?? null;
  const args = tool.input ? inputSummary(tool) : "";
  const opens = tool.status === "done" && tool.result !== undefined;
  // Row one: step, tool, status. Under it, across the full width: the key arguments, then the key result.
  const line = (
    <>
      <span className="pt-px font-mono text-[11px] text-(--faint) tabular-nums">{pad(step)}</span>
      <span className="min-w-0 font-mono text-[13px] text-foreground">{tool.name}</span>
      <span className="flex items-center gap-2 pt-0.5">
        <ToolStatus tool={tool} />
        {opens && (
          <span aria-hidden className="ghost-mark text-muted-foreground" />
        )}
      </span>
      {(args || keyRow) && (
        <span className="col-span-2 col-start-2 flex min-w-0 flex-col gap-1">
          {args && (
            <span className="flex min-w-0 flex-wrap gap-x-2 font-mono text-[11.5px] text-muted-foreground">
              {args.split(" · ").map((part, i) => (
                <span key={i} className="max-w-full break-words">
                  {i > 0 && <span className="text-(--faint)">· </span>}
                  {part}
                </span>
              ))}
            </span>
          )}
          {keyRow && (
            <span className="flex min-w-0 flex-wrap items-baseline gap-x-2 gap-y-0.5 text-[13px] text-(--soft)">
              <span aria-hidden className="font-mono text-(--faint)">→</span>
              <span className="text-muted-foreground">{keyRow.label}</span>
              <span className="min-w-0 text-foreground">{keyRow.value}</span>
            </span>
          )}
        </span>
      )}
    </>
  );
  const grid = "grid grid-cols-[1.5rem_minmax(0,1fr)_auto] items-start gap-x-3 gap-y-1";
  return (
    <li className="border-t">
      {opens ? (
        <details className="group">
          <summary
            className={cn(
              grid,
              "min-h-11 cursor-pointer list-none py-2 transition-colors hover:bg-white/[0.03] [&::-webkit-details-marker]:hidden",
            )}
          >
            {line}
          </summary>
          <div className="flex flex-col gap-3 pb-4 pl-[2.25rem]">
            {rows.length > 0 && (
              <dl className="grid grid-cols-1 sm:grid-cols-[minmax(8rem,auto)_minmax(0,1fr)]">
                {rows.map((row, i) => (
                  <div key={i} className="contents">
                    <dt className="pt-1.5 text-xs text-muted-foreground sm:border-t sm:py-1.5">{row.label}</dt>
                    <dd className="min-w-0 border-b pb-1.5 text-[13px] sm:border-t sm:border-b-0 sm:py-1.5">{row.value}</dd>
                  </div>
                ))}
              </dl>
            )}
            <details>
              <Summary>Raw result</Summary>
              <pre className="mt-2 max-h-64 overflow-auto border p-2.5 text-[11px] leading-snug text-(--soft)">
                {JSON.stringify(tool.result, null, 1)}
              </pre>
            </details>
          </div>
        </details>
      ) : (
        <div className={cn(grid, "min-h-11 py-2")}>{line}</div>
      )}
      {tool.status === "error" && tool.error && <p className="pb-2.5 pl-[2.25rem] text-xs text-destructive">{tool.error}</p>}
    </li>
  );
}

/** A prediction log_prediction wrote down: what it predicts, and the hash that locks it, before the next swing. */
function LockedPrediction({ tool }: { tool: ToolItem }) {
  const r = tool.result;
  const fix = str(get(r, "fix"));
  const size = q(get(r, "size"));
  const hash = str(get(r, "hash"));
  const time = str(get(r, "time"));
  const rows: Row[] = [
    {
      label: "Fix",
      value:
        fix || size ? (
          <span className="inline-flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5">
            {fix && <span className="text-foreground">{fixName(fix)}</span>}
            {size && <Value value={size} />}
          </span>
        ) : null,
    },
    {
      label: "Predicted gain",
      value: (
        <WithRange
          value={q(get(r, "predicted_gain", "middle"))}
          low={q(get(r, "predicted_gain", "low"))}
          high={q(get(r, "predicted_gain", "high"))}
        />
      ),
    },
  ];
  return (
    <section aria-label="Logged prediction" className="mt-2 border border-(--line-strong) px-4 pt-3 pb-3">
      {/* The lock first: the hash that every later line of the log chains to. */}
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 pb-2.5">
        <p className={cn(look.label, "text-foreground")}>Prediction</p>
        {hash && (
          <p className="flex items-baseline gap-3">
            <Tag tone="plain">Locked</Tag>
            <span className="font-mono text-[13px] text-foreground">
              <span className="sr-only">hash </span>
              {hash}…
            </span>
          </p>
        )}
      </div>
      <dl className="grid grid-cols-[minmax(6.5rem,auto)_minmax(0,1fr)] gap-x-4 border-b">
        {rows
          .filter((row) => row.value !== null)
          .map((row) => (
            <div key={row.label} className="contents">
              <dt className="border-t py-2 text-xs text-muted-foreground">{row.label}</dt>
              <dd className="min-w-0 border-t py-2 text-[13px] break-words">{row.value}</dd>
            </div>
          ))}
      </dl>
      <p className="flex flex-wrap gap-x-5 gap-y-1 pt-2.5 font-mono text-[11px] text-muted-foreground tabular-nums">
        <span>
          <span className="text-(--faint)">ID </span>
          {str(get(r, "prediction_id"))}
        </span>
        {time && (
          <span>
            <span className="text-(--faint)">Logged </span>
            {when(time)}
          </span>
        )}
      </p>
    </section>
  );
}

// ---- the transcript ---------------------------------------------------------------------------

/** Everything in a turn except its tool calls: the coach's words, its cue, and what it put on screen. */
function ItemView({ item, narration }: { item: Item; narration: boolean }) {
  switch (item.kind) {
    case "text":
      // Text written before a later tool call narrates the work; the reply after the last call is the coach's answer.
      return (
        <p
          className={cn(
            "whitespace-pre-wrap text-pretty",
            narration ? "text-[13.5px] leading-relaxed text-muted-foreground" : "text-[16px] leading-[1.65] text-foreground",
          )}
        >
          {item.text.trim()}
        </p>
      );
    case "tool": // TurnView lists tool calls in the audit trail; this keeps a lone one valid HTML too
      return <ol><ToolLine tool={item} step={1} /></ol>;
    case "show":
      return (
        <p className="text-xs text-muted-foreground">
          On screen: <span className="text-foreground">{item.display.caption}</span>
        </p>
      );
    case "cue":
      return <CueCard cue={item.cue} />;
    case "sheet":
      return <SheetCard sheet={item.sheet} />;
    case "difference":
      return <ul><DifferenceRow difference={item.difference} /></ul>;
    case "notice":
      return <p className="border-l border-(--line-strong) pl-3 text-xs leading-relaxed text-muted-foreground">{item.message}</p>;
    case "error":
      return (
        <div role="alert" className="border-l-2 border-destructive py-1 pl-3 text-sm">
          <p className="flex items-center gap-2 text-destructive">
            <CircleAlert aria-hidden className="size-4 shrink-0" /> {item.message}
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

function TurnView({ turn }: { turn: Turn }) {
  const done = turn.done;
  const usage = done?.usage;
  // Everything the model read or wrote this turn; cache reads are part of it, billed at a tenth.
  const tokens = usage
    ? (usage.input_tokens ?? 0) + (usage.cache_creation_input_tokens ?? 0) + (usage.cache_read_input_tokens ?? 0) + (usage.output_tokens ?? 0)
    : null;
  const cached = usage?.cache_read_input_tokens ?? 0;
  const tools = turn.items.filter((item): item is ToolItem => item.kind === "tool");
  const lastTool = turn.items.findLastIndex((item) => item.kind === "tool");
  const words = turn.items.map((item, index) => ({ item, index })).filter(({ item }) => item.kind !== "tool");
  const locked = tools.filter((t) => t.name === "log_prediction" && t.status === "done" && str(get(t.result, "prediction_id")) !== null);
  return (
    <li className="flex flex-col">
      <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1 border-b pb-3">
        <span className={cn(look.label, "text-foreground tabular-nums")}>Turn {pad(turn.turn)}</span>
        {turn.user && <p className="min-w-0 text-sm text-pretty text-(--soft)">{turn.user}</p>}
      </div>
      <div className="grid grid-cols-1 gap-x-10 gap-y-8 pt-5 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.08fr)]">
        <div className="flex min-w-0 flex-col gap-4">
          <p className={cn(look.label, "text-muted-foreground")}>Coach</p>
          {words.map(({ item, index }) => (
            <ItemView key={index} item={item} narration={item.kind === "text" && index < lastTool} />
          ))}
          {words.length === 0 && !done && (
            <p role="status" className="flex items-center gap-2 text-sm text-muted-foreground">
              <LoaderCircle aria-hidden className="size-3.5 motion-safe:animate-spin" /> Working through the tools…
            </p>
          )}
          {/* What the fix should do for the player, written down before the next swing. */}
          {locked.map((tool) => <LockedPrediction key={tool.id} tool={tool} />)}
        </div>
        <div className="flex min-w-0 flex-col">
          <p className={cn(look.label, "pb-2 text-muted-foreground")}>Tool calls</p>
          {tools.length > 0 ? (
            <ol className="border-b" aria-label="Tool calls">
              {tools.map((tool, i) => <ToolLine key={tool.id} tool={tool} step={i + 1} />)}
            </ol>
          ) : (
            <p className="border-y py-2.5 text-xs text-muted-foreground">{done ? "No tool calls in this turn." : "None yet."}</p>
          )}
          {done && (
            <p className="mt-4 flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11px] text-muted-foreground tabular-nums">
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
        </div>
      </div>
    </li>
  );
}

/** What the coach's show call put on screen: its caption, the front wall and the latest cue. */
function Stage({ display, cue, mock }: { display: ShowDisplay | null; cue: string | null; mock: boolean }) {
  return (
    <div className={cn(look.pad, "flex flex-col gap-4")}>
      <div className="flex items-center justify-between gap-3">
        <p className={cn(look.label, "text-foreground")}>On screen</p>
        {mock && <HonestyTag label="MOCK" />}
      </div>
      {display ? (
        <>
          <p className={cn(look.title, "text-balance")}>{display.caption}</p>
          {display.wall && <AgentWall display={display} />}
          {display.ghost && (
            <div className="flex flex-col gap-1">
              {/* One plain line: what the ghost changes, by how much, and that it is PREDICTED. */}
              <p className="text-[13px] leading-relaxed text-pretty text-(--soft)">
                <span className="text-foreground">Ghost:</span>{" "}
                {display.fix ? (
                  <>
                    {fixName(display.fix.fix).toLowerCase()}
                    {display.fix.size ? (
                      <>
                        {" by "}
                        <Value value={display.fix.size} />
                      </>
                    ) : null}{" "}
                    at contact.
                  </>
                ) : (
                  "this hit's swing at contact, with no fix."
                )}
              </p>
              <details>
                <Summary>Which clip</Summary>
                <p className="pb-1 text-xs leading-relaxed text-pretty break-words text-muted-foreground">
                  Clip <span className="font-mono break-all text-(--soft)">{display.ghost.clip ?? "(no clip)"}</span>, contact frame{" "}
                  <span className="font-mono text-(--soft) tabular-nums">{display.ghost.contact_frame ?? "(unknown)"}</span>. This panel
                  doesn&apos;t draw the ghost in 3D; the demo&apos;s ghost step does.
                </p>
              </details>
            </div>
          )}
        </>
      ) : (
        <p className="text-[13.5px] leading-relaxed text-pretty text-muted-foreground">
          When the coach calls show, the front wall with your hits, the target and the PREDICTED landing point appears here.
        </p>
      )}
      {cue && <CueCard cue={cue} size="compact" />}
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
  // Replay swaps the message form for the replay notice and disables the Replay buttons, so focus moves to
  // "Back to live" instead of dropping to the page.
  const backToLiveRef = useRef<HTMLButtonElement | null>(null);
  const [replayStarts, setReplayStarts] = useState(0);
  useEffect(() => {
    if (replayStarts > 0) backToLiveRef.current?.focus();
  }, [replayStarts]);
  // "Back to live" swaps the notice back for the message form, so focus goes to the Replay button of the run just
  // left (or the panel's heading if that run is gone), not the page. A replay still stopping keeps the Replay
  // buttons disabled for a moment, so this waits until it has stopped.
  const sectionRef = useRef<HTMLElement | null>(null);
  const headingRef = useRef<HTMLHeadingElement | null>(null);
  const leftRunRef = useRef<string | null>(null);
  // PRO SHAPE's group for the coach's tools: the same remembered "Compare me with" as the 3D view.
  const [compareWith] = useStoredChoice<CompareWith>(STORED.compareWith, COMPARE_WITH, "all");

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
        body: JSON.stringify({ message: trimmed, session_id: live.sessionId, pro_group: compareWith }),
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

  useEffect(() => {
    const left = leftRunRef.current;
    if (left === null || replaying !== null || busy !== null) return;
    leftRunRef.current = null;
    const button = sectionRef.current?.querySelector<HTMLButtonElement>(`button[data-run-id="${CSS.escape(left)}"]`);
    if (button && !button.disabled) button.focus();
    else headingRef.current?.focus();
  }, [replaying, busy]);

  const replay = async (entry: RunIndexEntry) => {
    if (busy) return;
    setReplaying(entry);
    setReplayStarts((n) => n + 1);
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
  // The latest PREDICTED wall point, for the ghost's ring on the "Measured on court" front wall.
  const prediction = latestPrediction(shown);
  usePublishPrediction(
    prediction && { prediction, session: shown.session?.session ?? replaying?.session ?? ready?.session ?? null, mock, recorded: replaying !== null },
  );
  // The coach's latest chosen fix, where the "What if" slider under the front wall starts.
  const choice = latestFixChoice(shown);
  usePublishFixChoice(choice && { choice, session: shown.session?.session ?? replaying?.session ?? ready?.session ?? null, recorded: replaying !== null });

  return (
    <section ref={sectionRef} aria-labelledby="agent-heading" className="ghost-swing flex flex-col gap-6">
      <header className="flex flex-col gap-3">
        <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-2">
          <p className={cn(look.label, "text-muted-foreground")}>Coach agent</p>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
            {replaying && <Tag tone="plain">RECORDED</Tag>}
            {mock && (
              <HonestyTag label="MOCK DATA" />
            )}
            <Tag>Fix finder: RULES, not learned</Tag>
          </div>
        </div>
        <h2
          ref={headingRef}
          id="agent-heading"
          tabIndex={-1}
          className="ghost-swing-display text-[28px] leading-[1.08] text-balance outline-none sm:text-[36px]"
        >
          Your session, coached and checked
        </h2>
        <p className="text-[15px] leading-relaxed text-pretty text-(--soft)">
          The code measures your hits; the coach picks at most one fix and locks its prediction before you swing again.
        </p>
        {mock && (
          <MockNote>
            These hits are made up (a MOCK table for building the agent). Every number from them is labelled MOCK. Real sessions
            replace it as soon as a hit table exists.
          </MockNote>
        )}
        <details>
          <Summary>How a turn works</Summary>
          <div className="flex max-w-[72ch] flex-col gap-2 border-l py-1 pl-4 text-sm leading-relaxed text-pretty text-(--soft)">
            <p className="text-foreground">Claude runs the session; the code measures.</p>
            <p>
              Each turn, Claude looks at your hits, asks the code for the smallest fix, checks it, writes the prediction down, shows
              the ghost and gives you one spoken cue.
            </p>
            <p>
              It can only quote numbers its tools returned in that turn: a checker reads every sentence before it reaches this page.
              If no change is predicted to help even at the low end of its range, it says so and gives no fix.
            </p>
          </div>
        </details>
      </header>

      <div className={cn(look.card, "grid grid-cols-1 lg:grid-cols-[minmax(0,1fr)_minmax(300px,360px)] xl:grid-cols-[minmax(0,1fr)_400px]")}>
        <div className="flex min-w-0 flex-col">
          <div className="border-b px-4 py-4 sm:px-6 sm:py-5">
            {replaying ? (
              <div className="flex flex-wrap items-center gap-x-4 gap-y-3">
                <p className="min-w-0 flex-1 basis-72 text-[13.5px] leading-relaxed text-pretty text-(--soft)">
                  Replaying a RECORDED run from <span className="font-mono text-foreground tabular-nums">{new Date(replaying.recorded_at).toLocaleString("en-GB")}</span>.
                  {replaying.live_api === false ? " It came from the test stub, not the real API." : ""}
                </p>
                <span className="flex flex-wrap gap-2">
                  {busy === "replay" && (
                    <Button type="button" variant="outline" size="sm" onClick={() => { skipRef.current = true; }}>
                      <FastForward data-icon="inline-start" aria-hidden /> Show all
                    </Button>
                  )}
                  <Button
                    ref={backToLiveRef}
                    type="button"
                    variant="outline"
                    size="sm"
                    onClick={() => {
                      leftRunRef.current = replaying.run_id;
                      abortRef.current?.abort();
                      setReplaying(null);
                    }}
                  >
                    Back to live
                  </Button>
                </span>
              </div>
            ) : (
              <form onSubmit={onSubmit} className="flex flex-col gap-3">
                <label htmlFor="agent-message" className={cn(look.label, "text-foreground")}>
                  Message to the coach
                </label>
                <div className="flex flex-wrap items-stretch gap-2">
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
                    className="min-h-11 min-w-0 flex-1 basis-56 resize-y border px-3 py-2.5 leading-relaxed text-foreground placeholder:text-muted-foreground disabled:cursor-not-allowed disabled:opacity-60"
                  />
                  {busy === "turn" ? (
                    <Button type="button" variant="outline" className="h-auto" onClick={() => abortRef.current?.abort()}>
                      <Square data-icon="inline-start" aria-hidden /> Stop
                    </Button>
                  ) : (
                    <Button type="submit" variant={canRun && message.trim() ? "default" : "outline"} className="h-auto" disabled={!canRun || !message.trim()}>
                      <Send data-icon="inline-start" aria-hidden /> Run turn
                    </Button>
                  )}
                </div>
                {/* The two starting questions, only while live turns can run (they did nothing while off). */}
                {ready?.available && (
                  <div className="flex flex-wrap gap-2">
                    <div className={look.phoneRow}>
                      {SUGGESTIONS.map((s) => (
                        <Button key={s} type="button" variant="outline" size="sm" className={look.phoneRowItem} disabled={!canRun} onClick={() => void runTurn(s)}>
                          {s}
                        </Button>
                      ))}
                    </div>
                  </div>
                )}
                <StatusLine status={status} onRetry={() => void fetchStatus().then(setStatus)} />
              </form>
            )}
          </div>
          <div
            ref={scrollRef}
            onScroll={(e) => {
              const box = e.currentTarget;
              stickRef.current = box.scrollHeight - box.scrollTop - box.clientHeight < 48;
            }}
            className="flex-1 px-4 py-5 sm:px-6 sm:py-6"
            role="log"
            aria-label="Coach transcript"
            aria-busy={busy !== null}
          >
            {shown.turns.length === 0 ? (
              <EmptyState status={status} replaying={replaying} />
            ) : (
              <ol className="flex flex-col gap-12">
                {shown.turns.map((turn, i) => <TurnView key={`${turn.turn}-${i}`} turn={turn} />)}
              </ol>
            )}
          </div>
        </div>
        <div className="flex min-w-0 flex-col border-t lg:border-t-0 lg:border-l">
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
    <div className="flex flex-col gap-2 py-2">
      <p className={cn(look.label, "text-foreground")}>No turn yet</p>
      <p className="max-w-[60ch] text-sm leading-relaxed text-pretty text-(--soft)">
        A turn shows the coach&apos;s words and cue, every tool call it made, and any prediction it locked.
      </p>
      {status.state === "loading" && <p role="status" className="text-sm text-muted-foreground">Checking the coach service…</p>}
    </div>
  );
}

/** A small status dot: lit while live turns can run. */
function Dot({ on }: { on: boolean }) {
  return <span aria-hidden className={cn("mt-[0.45em] size-1.5 shrink-0 rounded-full", on ? "bg-foreground" : "bg-(--faint)")} />;
}

function StatusLine({ status, onRetry }: { status: Status; onRetry: () => void }) {
  if (status.state === "loading") return null;
  if (status.state === "offline") {
    return (
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <p className="flex min-w-0 flex-1 basis-72 gap-2.5 text-xs leading-relaxed text-muted-foreground">
          <Dot on={false} />
          <span className="min-w-0">Live coach turns aren&apos;t available right now: the coach service isn&apos;t running. Recorded runs still replay.</span>
        </p>
        <Button type="button" variant="outline" size="sm" onClick={onRetry}>
          <RefreshCw data-icon="inline-start" aria-hidden /> Check again
        </Button>
        <ForDevelopers>
          <p>Start the coach service from services/:</p>
          <DevCommand>python -m uvicorn pipeline.server:app --port 8000</DevCommand>
        </ForDevelopers>
      </div>
    );
  }
  if (!status.available) {
    return (
      <div className="flex flex-col gap-1">
        <p className="flex gap-2.5 text-xs leading-relaxed text-pretty text-muted-foreground">
          <Dot on={false} />
          <span className="min-w-0">Live coach turns aren&apos;t available right now. Recorded runs still replay.</span>
        </p>
        <ForDevelopers>
          <p>{status.reason ?? "Live turns need ANTHROPIC_API_KEY in .env.local at the repo root; restart the service after adding it."}</p>
        </ForDevelopers>
      </div>
    );
  }
  return (
    <p className="flex gap-2.5 text-xs leading-relaxed text-muted-foreground">
      <Dot on />
      <span className="min-w-0">
        Session {status.session} · {status.hits} hits{status.model ? ` · ${status.model}` : ""}. Every turn is recorded for replay.
      </span>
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
    <div className={cn(look.pad, "flex flex-col gap-3 border-t")}>
      <p className={cn(look.label, "flex items-center gap-2 text-foreground")}>
        <History aria-hidden className="size-3.5 text-muted-foreground" /> Recorded runs
      </p>
      {runs === null ? (
        <p role="status" className="text-sm text-muted-foreground">Loading…</p>
      ) : runs.length === 0 ? (
        <p className="text-[13.5px] leading-relaxed text-pretty text-muted-foreground">
          No recorded runs yet. Every live turn is saved here and can be replayed without a key.
        </p>
      ) : (
        <Rows as="ul">
          {runs.slice(0, 8).map((run) => (
            <li key={run.run_id} className="flex items-center gap-3 py-2.5">
              <span className="min-w-0 flex-1">
                <span className="block truncate font-mono text-[12.5px] text-foreground tabular-nums">
                  {new Date(run.recorded_at).toLocaleString("en-GB")}
                </span>
                <span className="mt-0.5 block truncate text-xs text-muted-foreground">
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
                data-run-id={run.run_id}
                onClick={() => onReplay(run)}
              >
                <Play data-icon="inline-start" aria-hidden /> Replay
              </Button>
            </li>
          ))}
        </Rows>
      )}
    </div>
  );
}
