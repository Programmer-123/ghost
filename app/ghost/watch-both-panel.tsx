"use client";

// Watch both, then check (Prompt 14): Claude looks at one of your hits beside a reference hit on a
// contact sheet the code made, names at most three differences it sees, and the code measures each
// one on your hits and the reference's clean hits. Shown here: the contact sheet, every difference
// with its verdict (a NOT SUPPORTED one struck through: "looked different, measurement says no"),
// what Claude said about the supported ones, and the cue. Every sentence passed the number checker
// before it arrived (services/coach/watch_both.py). Looks are recorded under /agent-runs/watch-both/
// and replay here with no service and no key, labelled RECORDED.

import { useEffect, useMemo, useReducer, useRef, useState } from "react";
import { CircleAlert, Eye, FastForward, History, LoaderCircle, Play, RefreshCw, Square } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import {
  differencesIn,
  EMPTY,
  latestCue,
  latestSheet,
  parseSse,
  reduce,
  replaySchedule,
  type AgentEvent,
  type RecordedRun,
  type RunIndexEntry,
  type Transcript,
} from "./agent-events";
import { CueCard, LabelTag } from "./agent-values";
import { REFERENCE_COLOUR, YOU_COLOUR } from "./colours";
import { look } from "./look";
import { COMPARE_WITH, type CompareWith } from "./reference";
import { DifferenceRow, SheetCard } from "./reference-items";
import { STORED, useStoredChoice } from "./stored-choice";
import "./swing-view.css";

const RUNS_DIR = "/agent-runs/watch-both";

type Hit = { hit_id: string; block: string; clean: boolean };

type Status =
  | { state: "loading" }
  | { state: "offline" }
  | { state: "ready"; available: boolean; watchBoth: boolean; mock: boolean; session: string | null; reason: string | null };

type Action = { kind: "event"; event: AgentEvent } | { kind: "reset" };

function transcriptReducer(state: Transcript, action: Action): Transcript {
  return action.kind === "reset" ? EMPTY : reduce(state, action.event);
}

function isRecord(x: unknown): x is Record<string, unknown> {
  return typeof x === "object" && x !== null && !Array.isArray(x);
}

function isRunEntry(x: unknown): x is RunIndexEntry {
  return isRecord(x) && typeof x.run_id === "string" && typeof x.file === "string" && typeof x.recorded_at === "string";
}

async function fetchStatus(): Promise<Status> {
  try {
    const res = await fetch("/api/agent/status", { cache: "no-store" });
    const body: unknown = await res.json();
    if (!res.ok || !isRecord(body) || typeof body.available !== "boolean") return { state: "offline" };
    return {
      state: "ready",
      available: body.available,
      watchBoth: body.watch_both === true,
      mock: body.mock === true,
      session: typeof body.session === "string" ? body.session : null,
      reason: typeof body.reason === "string" ? body.reason : null,
    };
  } catch {
    return { state: "offline" };
  }
}

/** The player's hits (GET /agent/hits); empty when the service can't list them. */
async function fetchHits(): Promise<Hit[]> {
  try {
    const res = await fetch("/api/agent/hits", { cache: "no-store" });
    const list = res.ok ? ((await res.json()) as { hits?: unknown }).hits : null;
    if (!Array.isArray(list)) return [];
    return list.filter(isRecord).flatMap((h) =>
      typeof h.hit_id === "string" && h.hit_id !== ""
        ? [{ hit_id: h.hit_id, block: typeof h.block === "string" ? h.block : "", clean: h.clean === true }]
        : [],
    );
  } catch {
    return [];
  }
}

/** The recorded looks listed in public/agent-runs/watch-both/index.json, newest first. */
async function fetchLooks(): Promise<RunIndexEntry[]> {
  try {
    const res = await fetch(`${RUNS_DIR}/index.json`, { cache: "no-store" });
    const list = res.ok ? ((await res.json()) as { runs?: unknown }).runs : null;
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

function detailOf(body: unknown): string | null {
  if (!isRecord(body)) return null;
  if (typeof body.detail === "string") return body.detail;
  return typeof body.error === "string" ? body.error : null;
}

export function WatchBothPanel() {
  const [status, setStatus] = useState<Status>({ state: "loading" });
  const [hits, setHits] = useState<Hit[] | null>(null);
  const [chosen, setChosen] = useState<string | null>(null);
  const [looks, setLooks] = useState<RunIndexEntry[] | null>(null);
  const [transcript, dispatch] = useReducer(transcriptReducer, EMPTY);
  const [replaying, setReplaying] = useState<RunIndexEntry | null>(null);
  const [busy, setBusy] = useState<"look" | "replay" | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const skipRef = useRef(false);
  // PRO SHAPE's group, should Claude check a posture against the pros: the page's "Compare me with".
  const [compareWith] = useStoredChoice<CompareWith>(STORED.compareWith, COMPARE_WITH, "all");

  const refresh = () => {
    void fetchStatus().then(setStatus);
    void fetchHits().then(setHits);
  };

  useEffect(() => {
    let cancelled = false;
    const check = () => {
      void fetchStatus().then((next) => !cancelled && setStatus(next));
      void fetchHits().then((next) => !cancelled && setHits(next));
    };
    check();
    void fetchLooks().then((list) => !cancelled && setLooks(list));
    window.addEventListener("focus", check); // starting the service shows up without a reload
    return () => {
      cancelled = true;
      window.removeEventListener("focus", check);
      abortRef.current?.abort();
    };
  }, []);

  // The hit to look at: the one picked while it's still listed, else the last clean hit.
  const hit = useMemo(() => {
    if (!hits || hits.length === 0) return null;
    if (chosen && hits.some((h) => h.hit_id === chosen)) return chosen;
    return (hits.findLast((h) => h.clean) ?? hits[hits.length - 1]).hit_id;
  }, [hits, chosen]);
  const blocks = useMemo(() => {
    const out = new Map<string, Hit[]>();
    for (const h of hits ?? []) out.set(h.block, [...(out.get(h.block) ?? []), h]);
    return [...out.entries()];
  }, [hits]);

  const fail = (message: string) => {
    dispatch({ kind: "event", event: { type: "error", kind: "client", message } });
    dispatch({ kind: "event", event: { type: "done", ok: false } });
  };

  const runLook = async () => {
    if (!hit || busy) return;
    setReplaying(null);
    dispatch({ kind: "reset" });
    setBusy("look");
    const controller = new AbortController();
    abortRef.current = controller;
    let sawDone = false;
    try {
      const res = await fetch("/api/agent/watch_both", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify({ hit_id: hit, pro_group: compareWith }),
        signal: controller.signal,
      });
      if (!res.ok || !res.body) {
        fail(detailOf(await res.json().catch(() => null)) ?? `The coach service answered ${res.status}.`);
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
          if (event.type === "done") sawDone = true;
          dispatch({ kind: "event", event });
        }
      }
      if (!sawDone) fail("The coach service stopped in the middle of the look.");
    } catch {
      if (sawDone) {
        // The look had finished; only the closing of the stream went wrong.
      } else if (controller.signal.aborted) {
        fail("Stopped. This look is not kept.");
      } else {
        fail("Lost the connection to the coach service. Is it still running?");
      }
    } finally {
      abortRef.current = null;
      setBusy(null);
      void fetchLooks().then(setLooks);
    }
  };

  const replay = async (entry: RunIndexEntry) => {
    if (busy) return;
    setReplaying(entry);
    dispatch({ kind: "reset" });
    setBusy("replay");
    skipRef.current = false;
    const controller = new AbortController();
    abortRef.current = controller;
    try {
      const res = await fetch(`${RUNS_DIR}/${encodeURIComponent(entry.file)}`, { cache: "no-store" });
      if (!res.ok) throw new Error("missing");
      const run = (await res.json()) as RecordedRun;
      for (const { event, delayMs } of replaySchedule(run)) {
        if (!skipRef.current) await sleep(delayMs, controller.signal);
        dispatch({ kind: "event", event });
      }
    } catch {
      if (!controller.signal.aborted) {
        dispatch({ kind: "event", event: { type: "error", kind: "client", message: "This recording could not be read." } });
      }
    } finally {
      abortRef.current = null;
      setBusy(null);
    }
  };

  const ready = status.state === "ready" ? status : null;
  const canLook = Boolean(ready?.available && ready.watchBoth) && hit !== null && busy === null;
  const sheet = latestSheet(transcript);
  const differences = differencesIn(transcript);
  const cue = latestCue(transcript);
  const items = transcript.turns.flatMap((t) => t.items);
  const said = items.filter((i) => i.kind === "text" || i.kind === "notice" || i.kind === "error");
  const done = transcript.turns.at(-1)?.done ?? null;
  const mock = replaying ? replaying.mock : Boolean(transcript.session?.mock ?? ready?.mock);
  const started = transcript.turns.length > 0;

  return (
    <section aria-labelledby="watch-both-heading" className="ghost-swing flex flex-col gap-4">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div className="flex flex-col gap-1">
          <p className={cn(look.label, "text-muted-foreground")}>Watch both, then check</p>
          <h2 id="watch-both-heading" className="ghost-swing-display text-[22px] leading-tight tracking-[-0.4px] sm:text-[26px]">
            Claude watches you beside a reference; the code checks what it saw
          </h2>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
          {replaying && <span className={cn(look.chip, "inline-flex items-center border border-foreground/40 text-foreground")}>RECORDED</span>}
          {mock && <span className={cn(look.chip, "inline-flex items-center border border-dashed text-muted-foreground")}>MOCK DATA</span>}
        </div>
      </header>

      <div className={cn(look.card, look.pad, "flex flex-col gap-5")}>
        {replaying ? (
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-sm text-muted-foreground">
              Replaying a RECORDED look from {new Date(replaying.recorded_at).toLocaleString("en-GB")}.
              {replaying.live_api === false ? " It came from the test stub, not the real API." : ""}
            </span>
            <span className="ml-auto flex gap-2">
              {busy === "replay" && (
                <Button type="button" variant="outline" size="sm" onClick={() => { skipRef.current = true; }}>
                  <FastForward data-icon="inline-start" aria-hidden /> Show all
                </Button>
              )}
              <Button type="button" variant="outline" size="sm" onClick={() => { abortRef.current?.abort(); setReplaying(null); dispatch({ kind: "reset" }); }}>
                Back to live
              </Button>
            </span>
          </div>
        ) : (
          <div className="flex flex-col gap-2">
            <div className="flex flex-wrap items-end gap-2">
              <label className="flex min-w-0 flex-col gap-1 text-xs text-muted-foreground">
                Your hit
                <select
                  value={hit ?? ""}
                  onChange={(e) => setChosen(e.target.value)}
                  disabled={!hits || hits.length === 0 || busy !== null}
                  className="h-10 min-w-48 rounded-full border bg-background px-3 text-sm text-foreground focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring disabled:opacity-60"
                >
                  {hits === null && <option value="">Loading hits…</option>}
                  {hits !== null && hits.length === 0 && <option value="">No hits listed</option>}
                  {blocks.map(([block, list]) => (
                    <optgroup key={block} label={block || "no block"}>
                      {list.map((h) => (
                        <option key={h.hit_id} value={h.hit_id}>
                          {h.hit_id}
                          {h.clean ? "" : " (not clean)"}
                        </option>
                      ))}
                    </optgroup>
                  ))}
                </select>
              </label>
              {busy === "look" ? (
                <Button type="button" variant="outline" className={cn(look.pill, "h-10")} onClick={() => abortRef.current?.abort()}>
                  <Square data-icon="inline-start" aria-hidden /> Stop
                </Button>
              ) : (
                <Button type="button" className={cn(look.pill, "h-10")} disabled={!canLook} onClick={() => void runLook()}>
                  <Eye data-icon="inline-start" aria-hidden /> Watch both
                </Button>
              )}
            </div>
            <StatusLine status={status} onRetry={refresh} />
          </div>
        )}

        {!started ? (
          <div className="flex flex-col gap-2 text-sm text-muted-foreground">
            <p className="text-pretty text-foreground">
              Claude gets a contact sheet: your hit at five phases on top (
              <span style={{ color: YOU_COLOUR }}>orange</span>), a reference hit below (
              <span style={{ color: REFERENCE_COLOUR }}>violet</span>). It names at most three differences it sees, and the code
              measures each one on your hits and the reference&apos;s clean hits: SUPPORTED, NOT SUPPORTED or CANNOT MEASURE.
            </p>
            <p className="text-pretty">
              Claude explains only the supported ones and ends with one cue, with no numbers in it. With nothing supported, it says
              so and gives no cue.
            </p>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
            <div className="flex flex-col gap-3">
              {sheet ? (
                <SheetCard sheet={sheet} />
              ) : (
                <p role="status" className="flex items-center gap-2 text-sm text-muted-foreground">
                  {busy ? <LoaderCircle aria-hidden className="size-4 motion-safe:animate-spin" /> : null}
                  {busy ? "Making the contact sheet…" : "No contact sheet in this look."}
                </p>
              )}
            </div>
            <div className="flex flex-col gap-4" role="log" aria-label="What Claude saw and what the code measured" aria-busy={busy !== null}>
              <div className="flex flex-col gap-2">
                <p className={cn(look.label, "text-muted-foreground")}>What Claude saw, measured</p>
                {differences.length > 0 ? (
                  <ul className="flex flex-col gap-2">
                    {differences.map((d, i) => <DifferenceRow key={`${d.feature}-${d.phase}-${i}`} difference={d} />)}
                  </ul>
                ) : (
                  <p className="text-sm text-muted-foreground">{busy ? "Claude is looking…" : "No differences were checked."}</p>
                )}
              </div>
              {said.length > 0 && (
                <div className="flex flex-col gap-2">
                  {said.map((item, i) =>
                    item.kind === "text" ? (
                      <p key={i} className="text-[15px] leading-relaxed whitespace-pre-wrap text-pretty">{item.text.trim()}</p>
                    ) : item.kind === "notice" ? (
                      <p key={i} className="text-xs text-muted-foreground italic">{item.message}</p>
                    ) : item.kind === "error" ? (
                      <p key={i} role="alert" className="flex items-start gap-2 rounded-2xl border border-destructive/40 bg-destructive/10 px-3 py-2 text-sm text-destructive">
                        <CircleAlert aria-hidden className="mt-0.5 size-4 shrink-0" /> {item.message}
                      </p>
                    ) : null,
                  )}
                </div>
              )}
              {cue && <CueCard cue={cue} />}
              {done && done.ok && !cue && (
                <p className="text-sm text-muted-foreground">No cue: none of the differences held up when measured.</p>
              )}
              {done && typeof done.seconds === "number" && (
                <p className="text-[11px] text-muted-foreground tabular-nums">
                  {done.seconds.toFixed(0)} s{typeof done.tool_calls === "number" ? ` · ${done.tool_calls} tool calls` : ""}
                  {done.retried ? " · number check: rewritten once" : ""}
                </p>
              )}
            </div>
          </div>
        )}
      </div>

      <RecordedLooks looks={looks} busy={busy !== null} current={replaying} onReplay={(r) => void replay(r)} />
    </section>
  );
}

function StatusLine({ status, onRetry }: { status: Status; onRetry: () => void }) {
  if (status.state === "loading") return null;
  if (status.state === "offline") {
    return (
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <p className="min-w-0 flex-1 text-xs text-muted-foreground">
          The coach service is not running, so live looks are off. Recorded looks still replay.
        </p>
        <Button type="button" variant="outline" size="sm" onClick={onRetry}>
          <RefreshCw data-icon="inline-start" aria-hidden /> Check again
        </Button>
      </div>
    );
  }
  if (!status.watchBoth) {
    return (
      <p className="text-xs text-pretty text-muted-foreground">
        Watch both needs a reference: no reference template is on file for this session yet (python -m reference.template
        &lt;session&gt; makes it). Recorded looks still replay.
      </p>
    );
  }
  if (!status.available) {
    return (
      <p className="text-xs text-pretty text-muted-foreground">
        {status.reason ?? "Live looks need ANTHROPIC_API_KEY in .env.local at the repo root; restart the service after adding it."}{" "}
        Recorded looks still replay.
      </p>
    );
  }
  return (
    <p className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
      Session {status.session}
      {status.mock && <LabelTag label="MOCK" />}
      <span>· one look per press, recorded for replay</span>
    </p>
  );
}

function RecordedLooks({
  looks,
  busy,
  current,
  onReplay,
}: {
  looks: RunIndexEntry[] | null;
  busy: boolean;
  current: RunIndexEntry | null;
  onReplay: (run: RunIndexEntry) => void;
}) {
  if (looks !== null && looks.length === 0) return null; // nothing recorded yet: no empty box
  return (
    <div className={cn(look.card, look.pad, "flex flex-col gap-3")}>
      <p className={cn(look.label, "flex items-center gap-2 text-muted-foreground")}>
        <History aria-hidden className="size-3.5" /> Recorded looks
      </p>
      {looks === null ? (
        <p role="status" className="text-sm text-muted-foreground">Loading…</p>
      ) : (
        <ul className="grid gap-2 sm:grid-cols-2">
          {looks.slice(0, 8).map((run) => (
            <li key={run.run_id} className="flex items-center gap-3 text-sm">
              <span className="min-w-0 flex-1">
                <span className="block truncate">{new Date(run.recorded_at).toLocaleString("en-GB")}</span>
                <span className="block truncate text-xs text-muted-foreground">
                  {run.session}{run.mock ? " · MOCK" : ""}
                  {run.live_api === false ? " · test stub, not the real API" : ""}
                </span>
              </span>
              <Button
                type="button"
                variant="outline"
                size="sm"
                disabled={busy}
                aria-label={`Replay the look from ${new Date(run.recorded_at).toLocaleString("en-GB")}`}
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
