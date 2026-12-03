"use client";

// The click-to-fix page (Prompt 8 part 2): one flagged hit at a time. Step 1 shows the frame where the ball
// meets the front wall; click the ball. Step 2 shows the contact frame; move it a frame at a time if the
// ball isn't on the strings. Enter saves and opens the next hit. Every fix goes to the session's
// fixes.jsonl through the local service, and measure.build applies it on its next run, marked "hand".
// Numbers on screen are the service's: frame numbers, frame times on the clip's audio clock, the ball's
// pixel, and where the service mapped it on the wall.

import { useCallback, useEffect, useEffectEvent, useMemo, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { ArrowLeft, ArrowRight, Check, RotateCcw, SkipForward, Undo2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { YOU_COLOUR } from "../colours";
import { look } from "../look";
import { StateCard } from "../state-card";
import "../swing-view.css";
import {
  FixApiError,
  frameTime,
  frameUrl,
  loadHits,
  loadSessions,
  saveFix,
  undoFix,
  type FlaggedHit,
  type HitList,
  type Mapped,
} from "./fix-api";
import { prefetchFrames } from "./frame-cache";
import { FramePanel, type Size } from "./frame-panel";

type Step = "wall" | "contact";

/** What has been set by hand for one hit on this visit (or carried from its fix in force). */
type Edit = {
  contact: number;
  contactHand: boolean;
  wall: number;
  ball: [number, number] | null;
};

type Status = { tone: "info" | "saved" | "error"; text: string } | null;

const SHORT_FLAGS = 4;

function startEdit(hit: FlaggedHit): Edit {
  const h = hit.hand;
  return {
    contact: h?.contact_frame ?? hit.contact.start,
    contactHand: h?.contact_frame != null,
    wall: h?.wall_frame ?? hit.wall.start,
    ball: h?.ball_px ?? null,
  };
}

function sameEdit(a: Edit, b: Edit): boolean {
  return (
    a.contact === b.contact &&
    a.contactHand === b.contactHand &&
    a.wall === b.wall &&
    (a.ball === b.ball || (a.ball !== null && b.ball !== null && a.ball[0] === b.ball[0] && a.ball[1] === b.ball[1]))
  );
}

function firstStep(hit: FlaggedHit): Step {
  return hit.src.wall_point === "auto" && hit.src.wall_time === "auto" ? "contact" : "wall";
}

function shortId(hit: FlaggedHit): string {
  return hit.hit_no !== null ? `hit ${String(hit.hit_no).padStart(3, "0")}` : hit.hit_id;
}

const fmtS = (t: number | null) => (t === null ? "time not known" : `${t.toFixed(4)} s`);
const fmtM = (m: number | null) => (m === null ? "–" : `${m.toFixed(2)} m`);
const signed = (n: number) => (n > 0 ? `+${n}` : n < 0 ? `\u2212${-n}` : "0");
const frames = (n: number) => `${Math.abs(n)} frame${Math.abs(n) === 1 ? "" : "s"}`;

function mappedWords(m: Mapped | null): string {
  if (!m) return "";
  if (m.ok && m.wall_x_m !== null && m.wall_y_m !== null) {
    return `ball on the wall ${fmtM(m.wall_x_m)} from the forehand wall, ${fmtM(m.wall_y_m)} up (hand-clicked)`;
  }
  return `pixels kept, not mapped: ${m.why ?? "no wall mapping"}`;
}

// ---- the URL --------------------------------------------------------------------------------------------

/** Reads ?session=. page.tsx wraps this in Suspense, as useSearchParams needs when prerendering. */
export function FixPageFromUrl() {
  const session = useSearchParams().get("session")?.trim() || null;
  return session ? <FixSession key={session} session={session} /> : <SessionPicker />;
}

function SessionPicker() {
  const [state, setState] = useState<{ status: "loading" } | { status: "ready"; sessions: string[] } | { status: "error"; error: string }>(
    { status: "loading" },
  );
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let live = true;
    loadSessions().then(
      (sessions) => live && setState({ status: "ready", sessions }),
      (e: unknown) => live && setState({ status: "error", error: e instanceof Error ? e.message : String(e) }),
    );
    return () => {
      live = false;
    };
  }, [attempt]);

  if (state.status === "loading") {
    return <StateCard tone="loading" role="status">Looking for processed sessions…</StateCard>;
  }
  if (state.status === "error") {
    return (
      <StateCard
        tone="error"
        role="alert"
        actions={
          <Button variant="outline" className={look.pill} onClick={() => setAttempt((a) => a + 1)}>
            <RotateCcw data-icon="inline-start" aria-hidden />
            Try again
          </Button>
        }
      >
        <p>{state.error}</p>
        <ServiceCommand />
      </StateCard>
    );
  }
  if (state.sessions.length === 0) {
    return (
      <StateCard tone="empty">
        No session has a hit table yet. Run <code className="font-mono text-foreground">python -m measure.build</code> on a
        session folder, then open this page again.
      </StateCard>
    );
  }
  return (
    <StateCard tone="empty">
      <p>Pick a session to fix. The page adds it to the address as ?session=.</p>
      <ul className="mt-3 flex flex-wrap justify-center gap-2">
        {state.sessions.map((s) => (
          <li key={s}>
            <Link
              href={`/ghost/fix?session=${encodeURIComponent(s)}`}
              className="inline-flex h-11 items-center rounded-full border px-4 font-mono text-sm text-foreground hover:bg-muted"
            >
              {s}
            </Link>
          </li>
        ))}
      </ul>
    </StateCard>
  );
}

/** How to start the local service (from services/, with the Python environment active). */
function ServiceCommand() {
  return (
    <code className="mt-2 block rounded-lg bg-(--media) px-3 py-2 text-left font-mono text-[12px] break-all text-foreground">
      cd services && python -m uvicorn pipeline.server:app --port 8000
    </code>
  );
}

// ---- one session ---------------------------------------------------------------------------------------

function FixSession({ session }: { session: string }) {
  const [state, setState] = useState<{ status: "loading" } | { status: "ready"; list: HitList } | { status: "error"; error: FixApiError | Error }>(
    { status: "loading" },
  );
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let live = true;
    loadHits(session).then(
      (list) => live && setState({ status: "ready", list }),
      (e: unknown) => live && setState({ status: "error", error: e instanceof Error ? e : new Error(String(e)) }),
    );
    return () => {
      live = false;
    };
  }, [session, attempt]);

  const retry = (
    <Button
      variant="outline"
      className={look.pill}
      onClick={() => {
        setState({ status: "loading" });
        setAttempt((a) => a + 1);
      }}
    >
      <RotateCcw data-icon="inline-start" aria-hidden />
      Try again
    </Button>
  );

  if (state.status === "loading") {
    return <StateCard tone="loading" role="status">Loading the flagged hits of {session}…</StateCard>;
  }
  if (state.status === "error") {
    const e = state.error;
    const missing = e instanceof FixApiError && e.kind === "missing";
    return (
      <StateCard
        tone="error"
        role="alert"
        actions={
          <>
            {retry}
            {missing && (
              <Link href="/ghost/fix" className="inline-flex h-11 items-center rounded-full border px-4 text-sm hover:bg-muted">
                Pick another session
              </Link>
            )}
          </>
        }
      >
        <p className="font-semibold">{missing ? `Session ${session} can't be opened.` : "The hits couldn't be loaded."}</p>
        <p className="mt-1">{e.message}</p>
        {e instanceof FixApiError && e.kind === "offline" && <ServiceCommand />}
      </StateCard>
    );
  }
  const list = state.list;
  if (list.flagged.length === 0) {
    return (
      <StateCard
        tone="empty"
        actions={retry}
      >
        <p className="font-semibold text-foreground">Nothing to fix in {list.session}.</p>
        <p className="mt-1">
          All {list.hits} hits are clean, with every source measured.
          {list.notListed.length > 0 && ` ${list.notListed.length} flagged hit(s) have no video to click, so they aren't listed.`}
        </p>
      </StateCard>
    );
  }
  return <Fixer key={`${list.session}-${attempt}`} initial={list} />;
}

// ---- the fixer -------------------------------------------------------------------------------------------

function Fixer({ initial }: { initial: HitList }) {
  const session = initial.session;
  const [hits, setHits] = useState<FlaggedHit[]>(initial.flagged);
  const [index, setIndex] = useState(() => {
    const i = initial.flagged.findIndex((h) => h.hand === null);
    return i < 0 ? 0 : i;
  });
  const [edits, setEdits] = useState<Record<string, Edit[]>>({});
  const [step, setStep] = useState<Step>(() => firstStep(initial.flagged[Math.max(0, initial.flagged.findIndex((h) => h.hand === null))]));
  const [sizes, setSizes] = useState<Record<string, Size>>({});
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<Status>(null);
  const [savedLog, setSavedLog] = useState<string[]>([]); // hit ids saved this visit, newest last
  const [skipped, setSkipped] = useState<Set<string>>(() => new Set());

  const done = index >= hits.length;
  const hit = done ? null : hits[index];
  const history = useMemo(() => (hit ? (edits[hit.hit_id] ?? [startEdit(hit)]) : []), [hit, edits]);
  const edit = history[history.length - 1] ?? null;
  const size = hit ? (sizes[hit.clip] ?? null) : null;
  const fixedCount = hits.filter((h) => h.hand !== null).length;

  const setEdit = useCallback(
    (next: (e: Edit) => Edit) => {
      if (!hit) return;
      setEdits((all) => {
        const stack = all[hit.hit_id] ?? [startEdit(hit)];
        const cur = stack[stack.length - 1];
        const nxt = next(cur);
        return sameEdit(cur, nxt) ? all : { ...all, [hit.hit_id]: [...stack, nxt] };
      });
    },
    [hit],
  );

  const open = useCallback(
    (i: number, list: FlaggedHit[] = hits) => {
      setIndex(i);
      if (i < list.length) setStep(firstStep(list[i]));
    },
    [hits],
  );

  // Fetch the frames this hit opens on, a few either side, and the next two hits' opening frames.
  useEffect(() => {
    if (!hit || !edit) return;
    const urls: string[] = [];
    const near = (h: FlaggedHit, centre: number, lo: number, hi: number, span: number) => {
      for (let f = Math.max(lo, centre - span); f <= Math.min(hi, centre + span); f++) urls.push(frameUrl(session, h.hit_id, f));
    };
    near(hit, edit.contact, hit.contact.window.first, hit.contact.window.last, 2);
    near(hit, edit.wall, hit.wall.window.first, hit.wall.window.last, 1);
    for (const h of hits.slice(index + 1, index + 3)) {
      const e = startEdit(h);
      urls.push(frameUrl(session, h.hit_id, e.wall), frameUrl(session, h.hit_id, e.contact));
    }
    prefetchFrames(urls);
  }, [hit, edit, hits, index, session]);

  const move = useCallback(
    (which: Step, by: number) => {
      if (!hit) return;
      setEdit((e) => {
        if (which === "contact") {
          const w = hit.contact.window;
          const c = Math.min(w.last, Math.max(w.first, e.contact + by));
          return c === e.contact ? e : { ...e, contact: c, contactHand: true };
        }
        const w = hit.wall.window;
        const f = Math.min(w.last, Math.max(w.first, e.wall + by));
        return f === e.wall ? e : { ...e, wall: f };
      });
    },
    [hit, setEdit],
  );

  const pickBall = useCallback(
    (p: [number, number]) => {
      setEdit((e) => ({ ...e, ball: p }));
      setStep("contact");
      setStatus({ tone: "info", text: `Ball clicked at x ${p[0].toFixed(1)}, y ${p[1].toFixed(1)} px. Now check the contact frame.` });
    },
    [setEdit],
  );

  const nudge = useCallback(
    (dx: number, dy: number) => {
      if (!size) return;
      setEdit((e) => {
        const [x, y] = e.ball ?? [size.w / 2, size.h / 2];
        const nx = Math.min(size.w - 0.1, Math.max(0, x + (e.ball ? dx : 0)));
        const ny = Math.min(size.h - 0.1, Math.max(0, y + (e.ball ? dy : 0)));
        return { ...e, ball: [Math.round(nx * 10) / 10, Math.round(ny * 10) / 10] };
      });
      setStep("wall");
    },
    [setEdit, size],
  );

  const next = useCallback(() => open(index + 1), [index, open]);

  const save = useCallback(async () => {
    if (!hit || !edit || busy) return;
    const start = startEdit(hit);
    const nothingHand = !edit.contactHand && edit.ball === null;
    if (nothingHand || sameEdit(edit, start)) {
      setStatus({ tone: "info", text: nothingHand ? `Nothing set on ${shortId(hit)}, so nothing saved.` : `${shortId(hit)} already has this fix.` });
      next();
      return;
    }
    if (edit.ball !== null && edit.wall <= edit.contact) {
      setStatus({ tone: "error", text: "The wall frame must come after the contact frame. Move one of them, then press Enter." });
      return;
    }
    setBusy(true);
    try {
      const out = await saveFix(session, {
        hit_id: hit.hit_id,
        contact_frame: edit.contactHand ? edit.contact : null,
        wall_frame: edit.ball !== null ? edit.wall : null,
        ball_px: edit.ball,
      });
      const updated = hits.map((h) => (h.hit_id === hit.hit_id ? out.hit : h));
      setHits(updated);
      setEdits((all) => {
        const rest = { ...all };
        delete rest[hit.hit_id];
        return rest;
      });
      setSavedLog((log) => [...log, hit.hit_id]);
      const words = [`Saved ${shortId(hit)}`, out.saved.changed.length ? `(${out.saved.changed.join(", ").replaceAll("_", " ")})` : ""];
      const where = mappedWords(out.saved.mapped);
      setStatus({ tone: "saved", text: `${words.join(" ").trim()}.${where ? ` ${where[0].toUpperCase()}${where.slice(1)}.` : ""}` });
      open(index + 1, updated);
    } catch (e) {
      setStatus({ tone: "error", text: `Not saved: ${e instanceof Error ? e.message : String(e)}` });
    } finally {
      setBusy(false);
    }
  }, [busy, edit, hit, hits, index, next, open, session]);

  const undo = useCallback(async () => {
    if (busy) return;
    if (hit && history.length > 1) {
      setEdits((all) => ({ ...all, [hit.hit_id]: history.slice(0, -1) }));
      setStatus({ tone: "info", text: `Took back the last change on ${shortId(hit)}.` });
      return;
    }
    const last = savedLog[savedLog.length - 1];
    if (!last) {
      setStatus({ tone: "info", text: "Nothing to undo on this visit." });
      return;
    }
    setBusy(true);
    try {
      const out = await undoFix(session, last);
      const updated = hits.map((h) => (h.hit_id === last ? out.hit : h));
      setHits(updated);
      setSavedLog((log) => log.slice(0, -1));
      setEdits((all) => {
        const rest = { ...all };
        delete rest[last];
        return rest;
      });
      const i = updated.findIndex((h) => h.hit_id === last);
      if (i >= 0) open(i, updated);
      setStatus({ tone: "info", text: `Undid the fix saved for ${i >= 0 ? shortId(updated[i]) : last} (an undo line in fixes.jsonl).` });
    } catch (e) {
      setStatus({ tone: "error", text: `Not undone: ${e instanceof Error ? e.message : String(e)}` });
    } finally {
      setBusy(false);
    }
  }, [busy, hit, history, hits, open, savedLog, session]);

  const skip = useCallback(() => {
    if (!hit) return;
    setSkipped((s) => new Set(s).add(hit.hit_id));
    setStatus({ tone: "info", text: `Skipped ${shortId(hit)}: nothing saved.` });
    next();
  }, [hit, next]);

  const previous = useCallback(() => {
    if (index > 0) open(index - 1);
  }, [index, open]);

  const onKey = useEffectEvent((e: KeyboardEvent) => {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
    const t = e.target as HTMLElement | null;
    if (t && (t.closest("input, textarea, select, [contenteditable='true']") !== null)) return;
    const onControl = t !== null && t.closest("button, a") !== null;
    const k = e.key;
    const by = e.shiftKey ? 5 : 1;
    let handled = true;
    if (done) {
      if (k === "u" || k === "U" || k === "Backspace") void undo();
      else if (k === "p" || k === "P") previous();
      else handled = false;
    } else if (k === "ArrowLeft" || k === "," || k === "<") move(step, -by);
    else if (k === "ArrowRight" || k === "." || k === ">") move(step, by);
    else if (k === "Enter" && !onControl) void save();
    else if (k === "s" || k === "S") skip();
    else if (k === "u" || k === "U" || k === "Backspace") void undo();
    else if (k === "p" || k === "P") previous();
    else if (k === "w" || k === "W") setStep("wall");
    else if (k === "c" || k === "C") setStep("contact");
    else if (k === "i" || k === "I") nudge(0, -(e.shiftKey ? 10 : 1));
    else if (k === "k" || k === "K") nudge(0, e.shiftKey ? 10 : 1);
    else if (k === "j" || k === "J") nudge(-(e.shiftKey ? 10 : 1), 0);
    else if (k === "l" || k === "L") nudge(e.shiftKey ? 10 : 1, 0);
    else handled = false;
    if (handled) e.preventDefault();
  });

  useEffect(() => {
    const listener = (e: KeyboardEvent) => onKey(e);
    window.addEventListener("keydown", listener);
    return () => window.removeEventListener("keydown", listener);
  }, []);

  const onSize = useCallback((clip: string, s: Size) => setSizes((all) => ({ ...all, [clip]: s })), []);

  const progress = useMemo(() => Math.round((Math.min(index, hits.length) / hits.length) * 100), [index, hits.length]);

  return (
    <section aria-label={`Fix the flagged hits of ${session}`} className="flex flex-col gap-4">
      <div className="flex flex-col gap-2">
        <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
          <p className="ghost-swing-title text-lg tabular-nums" aria-live="polite">
            {done ? `All ${hits.length} flagged hits seen` : `Hit ${index + 1} of ${hits.length} flagged`}
          </p>
          <p className="text-[13px] text-muted-foreground tabular-nums">
            {fixedCount} with a fix in force · {savedLog.length} saved this visit · {skipped.size} skipped
            {initial.label === "MOCK" && (
              <span className={cn(look.chip, "ml-2 inline-flex items-center border border-dashed")}>MOCK</span>
            )}
          </p>
        </div>
        <div aria-hidden className="h-1 w-full overflow-hidden rounded-full bg-muted">
          <div className="h-full rounded-full bg-primary transition-[width] motion-reduce:transition-none" style={{ width: `${progress}%` }} />
        </div>
      </div>

      {done || !hit || !edit ? (
        <DoneCard session={session} saved={savedLog.length} total={hits.length} onRestart={() => open(0)} onBack={previous} />
      ) : (
        <>
          <HitHeader hit={hit} />
          <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(280px,340px)]">
            <div className="min-w-0">
              {step === "wall" ? (
                <WallPanel hit={hit} edit={edit} session={session} size={size} onSize={(s) => onSize(hit.clip, s)} onPick={pickBall} />
              ) : (
                <ContactPanel hit={hit} edit={edit} session={session} size={size} onSize={(s) => onSize(hit.clip, s)} />
              )}
            </div>
            <aside className="flex min-w-0 flex-col gap-4">
              <StepSwitch step={step} onStep={setStep} edit={edit} />
              {step === "wall" ? (
                <ContactPanel compact hit={hit} edit={edit} session={session} size={size} onSize={(s) => onSize(hit.clip, s)} onActivate={() => setStep("contact")} />
              ) : (
                <WallPanel compact hit={hit} edit={edit} session={session} size={size} onSize={(s) => onSize(hit.clip, s)} onActivate={() => setStep("wall")} />
              )}
              <Keys />
            </aside>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Button variant="outline" className={look.pill} onClick={() => move(step, -1)} aria-label={`${step === "wall" ? "Wall" : "Contact"} frame one earlier`}>
              <ArrowLeft data-icon="inline-start" aria-hidden />
              Earlier
            </Button>
            <Button variant="outline" className={look.pill} onClick={() => move(step, 1)} aria-label={`${step === "wall" ? "Wall" : "Contact"} frame one later`}>
              Later
              <ArrowRight data-icon="inline-end" aria-hidden />
            </Button>
            <span className="mx-1 hidden h-6 w-px bg-border sm:block" aria-hidden />
            <Button variant="ghost" className={look.pill} onClick={previous} disabled={index === 0 || busy}>
              Previous
            </Button>
            <Button variant="ghost" className={look.pill} onClick={() => void undo()} disabled={busy}>
              <Undo2 data-icon="inline-start" aria-hidden />
              Undo
            </Button>
            <Button variant="outline" className={look.pill} onClick={skip} disabled={busy}>
              <SkipForward data-icon="inline-start" aria-hidden />
              Skip
            </Button>
            <Button className={cn(look.pill, "ml-auto")} onClick={() => void save()} disabled={busy}>
              <Check data-icon="inline-start" aria-hidden />
              {busy ? "Saving…" : "Save and next"}
            </Button>
          </div>
        </>
      )}

      <p
        role="status"
        aria-live="polite"
        className={cn(
          "min-h-5 text-[13px] leading-relaxed",
          status?.tone === "error" ? "text-destructive" : status?.tone === "saved" ? "text-foreground" : "text-muted-foreground",
        )}
      >
        {status?.text ?? ""}
      </p>
      {initial.unreadableLines > 0 && (
        <p className="text-[13px] text-muted-foreground">
          {initial.fixesFile} has {initial.unreadableLines} line(s) the service couldn&apos;t read; they are skipped.
        </p>
      )}
    </section>
  );
}

// ---- pieces -------------------------------------------------------------------------------------------------

function HitHeader({ hit }: { hit: FlaggedHit }) {
  const flags = hit.flags.slice(0, SHORT_FLAGS);
  return (
    <div className={cn(look.card, "flex flex-col gap-2 px-4 py-3 sm:px-5")}>
      <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
        <h2 className="ghost-swing-title text-[17px]">{hit.hit_id}</h2>
        <p className="text-[13px] text-muted-foreground">
          Block <span className="text-foreground">{hit.block ?? "–"}</span> · clip{" "}
          <span className="font-mono text-foreground">{hit.clip}</span> · {hit.fps.toFixed(1)} fps ({hit.frame_times})
          {hit.player_id && hit.player_id !== "player1" && <> · player <span className="text-foreground">{hit.player_id}</span></>}
        </p>
      </div>
      <p className="text-[13px] leading-relaxed text-muted-foreground">
        <span className="text-foreground">Why it&apos;s here:</span> {hit.why.join(" · ") || "flagged"}
        {flags.length > 0 && (
          <>
            {" "}
            · flags: {flags.join("; ")}
            {hit.flags.length > SHORT_FLAGS && ` (+${hit.flags.length - SHORT_FLAGS} more)`}
          </>
        )}
      </p>
      {hit.hand && (
        <p className="text-[13px] text-muted-foreground">
          <span className="font-semibold" style={{ color: YOU_COLOUR }}>
            HAND
          </span>{" "}
          A fix is in force{hit.hand.at ? ` (saved ${hit.hand.at.replace("T", " ").replace("Z", " UTC")})` : ""}: it opens on its frames.
          {hit.hand.mapped ? ` ${mappedWords(hit.hand.mapped)}.` : ""}
        </p>
      )}
    </div>
  );
}

function StepSwitch({ step, onStep, edit }: { step: Step; onStep: (s: Step) => void; edit: Edit }) {
  const item = (s: Step, n: number, label: string, key: string, done: boolean) => (
    <button
      type="button"
      aria-pressed={step === s}
      onClick={() => onStep(s)}
      className={cn(
        "flex min-h-11 flex-1 items-center justify-between gap-2 rounded-full border px-4 text-left text-[13px] transition-colors",
        step === s ? "border-primary/60 bg-accent text-foreground" : "text-muted-foreground hover:bg-muted",
      )}
    >
      <span>
        {n} {label}
        {done && <span className="sr-only"> (set)</span>}
      </span>
      <kbd className="rounded border px-1.5 font-mono text-[11px] text-muted-foreground">{key}</kbd>
    </button>
  );
  return (
    <div className="flex gap-2" role="group" aria-label="Step">
      {item("wall", 1, "Ball on the wall", "W", edit.ball !== null)}
      {item("contact", 2, "Contact", "C", edit.contactHand)}
    </div>
  );
}

function WallPanel({
  hit,
  edit,
  session,
  size,
  onSize,
  onPick,
  compact = false,
  onActivate,
}: {
  hit: FlaggedHit;
  edit: Edit;
  session: string;
  size: Size | null;
  onSize: (s: Size) => void;
  onPick?: (p: [number, number]) => void;
  compact?: boolean;
  onActivate?: () => void;
}) {
  const t = frameTime(hit.wall.window, edit.wall);
  const moved = edit.wall - hit.wall.start;
  const handTime = !hit.wall.has_sound || (hit.wall.sound_frame !== null && edit.wall !== hit.wall.sound_frame);
  return (
    <FramePanel
      title={compact ? "1 Ball on the wall" : "Step 1 · Ball on the wall: click the ball"}
      url={frameUrl(session, hit.hit_id, edit.wall)}
      size={size}
      onSize={onSize}
      marker={edit.ball}
      onPick={onPick}
      loupe={!compact}
      compact={compact}
      onActivate={onActivate}
      activateLabel="Show the wall frame (W)"
      heading={
        <>
          Frame <span className="text-foreground">{edit.wall}</span> · t <span className="text-foreground">{fmtS(t)}</span>
        </>
      }
    >
      {!compact && (
        <>
          <p className="text-muted-foreground">
            Opened on frame {hit.wall.start}: {hit.wall.basis}.
            {moved !== 0 && ` Moved ${signed(moved)} (${frames(moved)}).`}{" "}
            {hit.wall.has_sound
              ? handTime
                ? "Saving here makes this frame the wall time (hand-clicked)."
                : "The wall time stays the sound's."
              : "There's no wall sound, so this frame becomes the wall time (hand-clicked): step to where the ball touches the wall."}
          </p>
          <p>
            <span className={look.label} style={{ color: YOU_COLOUR }}>
              Ball
            </span>{" "}
            {edit.ball ? (
              <span className="tabular-nums">
                x {edit.ball[0].toFixed(1)}, y {edit.ball[1].toFixed(1)} px
                {size && <span className="text-muted-foreground"> in the clip&apos;s {size.w} × {size.h} frame</span>}
              </span>
            ) : (
              <span className="text-muted-foreground">not clicked yet</span>
            )}
          </p>
          <p className="text-muted-foreground">
            {hit.mapping.ok
              ? `Mapped to metres with ${hit.mapping.basis}.`
              : `No wall mapping yet (${hit.mapping.why}): the pixels are saved, and a rebuild maps them once the wall points are clicked.`}
            {hit.table.wall_x_m !== null && hit.table.wall_y_m !== null &&
              ` In the table now: ${fmtM(hit.table.wall_x_m)} from the forehand wall, ${fmtM(hit.table.wall_y_m)} up (${hit.src.wall_point === "hand" ? "hand-clicked" : "measured"}).`}
          </p>
        </>
      )}
      {compact && (
        <p className="text-muted-foreground">
          {edit.ball ? `Ball at x ${edit.ball[0].toFixed(1)}, y ${edit.ball[1].toFixed(1)} px` : "Ball not clicked"}
        </p>
      )}
    </FramePanel>
  );
}

function ContactPanel({
  hit,
  edit,
  session,
  size,
  onSize,
  compact = false,
  onActivate,
}: {
  hit: FlaggedHit;
  edit: Edit;
  session: string;
  size: Size | null;
  onSize: (s: Size) => void;
  compact?: boolean;
  onActivate?: () => void;
}) {
  const t = frameTime(hit.contact.window, edit.contact);
  const moved = edit.contact - hit.contact.start;
  return (
    <FramePanel
      title={compact ? "2 Contact" : "Step 2 · Contact: is the ball on the strings?"}
      url={frameUrl(session, hit.hit_id, edit.contact)}
      size={size}
      onSize={onSize}
      loupe={!compact}
      compact={compact}
      onActivate={onActivate}
      activateLabel="Show the contact frame (C)"
      heading={
        <>
          Frame <span className="text-foreground">{edit.contact}</span> · t <span className="text-foreground">{fmtS(t)}</span>
        </>
      }
    >
      {!compact && (
        <>
          <p className="text-muted-foreground">
            Opened on frame {hit.contact.start}: {hit.contact.basis}.
            {hit.contact.table_frame !== null && hit.contact.table_frame !== hit.contact.start &&
              ` The table's contact_frame is ${hit.contact.table_frame}, the frame nearest the heard sound.`}
          </p>
          <p>
            {edit.contactHand ? (
              <span style={{ color: YOU_COLOUR }}>
                {moved === 0 ? "Hand-clicked contact at the opening frame" : `Moved ${signed(moved)} (${frames(moved)} ${moved < 0 ? "earlier" : "later"})`}:
                saves as a hand-clicked contact.
              </span>
            ) : (
              <span className="text-muted-foreground">Not moved: the contact stays the sound&apos;s. Use ← → if the ball isn&apos;t on the strings.</span>
            )}
          </p>
        </>
      )}
      {compact && (
        <p className="text-muted-foreground">{edit.contactHand ? `Moved ${signed(moved)} from frame ${hit.contact.start}` : "Not moved"}</p>
      )}
    </FramePanel>
  );
}

const KEYS: [string, string][] = [
  ["Click", "the ball (step 1)"],
  ["← →  or  , .", "one frame (Shift: 5)"],
  ["I J K L", "nudge the ball 1 px (Shift: 10)"],
  ["W  C", "step 1 or 2"],
  ["Enter", "save and next"],
  ["S", "skip"],
  ["U", "undo"],
  ["P", "previous hit"],
];

function Keys() {
  return (
    <div className={cn(look.card, "px-4 py-3")}>
      <p className={cn(look.label, "text-muted-foreground")}>Keys</p>
      <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-[13px]">
        {KEYS.map(([k, v]) => (
          <div key={k} className="contents">
            <dt>
              <kbd className="rounded border px-1.5 py-px font-mono text-[11px] whitespace-nowrap">{k}</kbd>
            </dt>
            <dd className="text-muted-foreground">{v}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

function DoneCard({
  session,
  saved,
  total,
  onRestart,
  onBack,
}: {
  session: string;
  saved: number;
  total: number;
  onRestart: () => void;
  onBack: () => void;
}) {
  return (
    <StateCard
      tone="empty"
      actions={
        <>
          <Button variant="outline" className={look.pill} onClick={onBack}>
            <ArrowLeft data-icon="inline-start" aria-hidden />
            Last hit
          </Button>
          <Button variant="outline" className={look.pill} onClick={onRestart}>
            Back to the first
          </Button>
        </>
      }
    >
      <p className="font-semibold text-foreground">That&apos;s all {total} flagged hits. {saved} saved on this visit.</p>
      <p className="mt-1">
        The fixes are in data/processed/sessions/{session}/fixes.jsonl. The next rebuild applies them, marked hand:
      </p>
      <code className="mt-2 block rounded-lg bg-(--media) px-3 py-2 text-left font-mono text-[12px] break-all text-foreground">
        python -m measure.build ../data/raw/sessions/{session}
      </code>
    </StateCard>
  );
}
