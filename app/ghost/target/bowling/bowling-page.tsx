"use client";

// Bowling target practice at the nets: set a length and line zone for each block, show it big on a propped-up
// phone or iPad at the end of the run-up, and copy the `bowling:` snippet for session.yaml. No server and no
// network: everything stays in this browser (localStorage). Every number here is a setting the bowler chooses
// (ASSUMED), not a measurement. The screen wake lock is the squash target page's, copied so that page's files
// stay untouched.

import { useCallback, useEffect, useId, useMemo, useState, useSyncExternalStore } from "react";
import { Copy, Maximize2, Plus, Trash2, X } from "lucide-react";
import { HonestyTag, Segment, Segments, Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";
import { look } from "../../look";
import { PitchMap } from "./pitch-map";
import {
  EMPTY,
  LENGTH_PRESETS,
  LINE_PRESETS,
  MAX_LENGTH_M,
  MAX_LINE_M,
  NAME_MAX,
  STORAGE_KEY,
  bowlerWords,
  cleanName,
  describe,
  lengthPreset,
  linePreset,
  moveTo,
  nextName,
  onPitch,
  parseSaved,
  setEdge,
  toYaml,
  type Hand,
  type Saved,
  type Side,
  type Target,
} from "./bowl";

// ---- what the page remembers ----------------------------------------------------------------------------------

const CHANGED = "ghost:bowltarget-saved";
let memory: string | null = null; // used when storage is blocked (a private window)

function readRaw(): string | null {
  if (memory !== null) return memory;
  try {
    return window.localStorage.getItem(STORAGE_KEY);
  } catch {
    return null;
  }
}

function subscribe(on: () => void): () => void {
  window.addEventListener("storage", on);
  window.addEventListener(CHANGED, on);
  return () => {
    window.removeEventListener("storage", on);
    window.removeEventListener(CHANGED, on);
  };
}

function useSaved(): [Saved, (next: Saved) => void] {
  const raw = useSyncExternalStore(subscribe, readRaw, () => null);
  const saved = useMemo(() => parseSaved(raw), [raw]);
  const set = useCallback((next: Saved) => {
    const text = JSON.stringify(next);
    try {
      window.localStorage.setItem(STORAGE_KEY, text);
      memory = null;
    } catch {
      memory = text;
    }
    window.dispatchEvent(new Event(CHANGED));
  }, []);
  return [saved, set];
}

// ---- keeping the screen on (as app/ghost/target/target-page.tsx does it) ---------------------------------------

type Wake = "asking" | "on" | "refused" | "unsupported";

function useWakeLock(active: boolean): Wake {
  const supported = typeof navigator !== "undefined" && "wakeLock" in navigator;
  const [state, setState] = useState<Exclude<Wake, "unsupported">>("asking");
  useEffect(() => {
    if (!active || !supported) return;
    let lock: WakeLockSentinel | null = null;
    let stopped = false;
    const ask = () => {
      navigator.wakeLock
        .request("screen")
        .then((l) => {
          if (stopped) {
            void l.release();
            return;
          }
          lock = l;
          setState("on");
          l.addEventListener("release", () => !stopped && setState("asking"));
        })
        .catch(() => !stopped && setState("refused"));
    };
    // The browser drops the lock when the page is hidden; ask again when it comes back.
    const again = () => document.visibilityState === "visible" && ask();
    ask();
    document.addEventListener("visibilitychange", again);
    return () => {
      stopped = true;
      document.removeEventListener("visibilitychange", again);
      void lock?.release();
    };
  }, [active, supported]);
  return supported ? state : "unsupported";
}

const WAKE_WORDS: Record<Wake, string> = {
  asking: "Asking to keep the screen on…",
  on: "The screen stays on while this is open.",
  refused: "The browser refused to keep the screen on (low battery mode can do this). Set Auto-Lock to Never while you bowl.",
  unsupported: "This browser can't keep the screen on. Set Auto-Lock to Never in Settings while you bowl.",
};

// ---- the page -----------------------------------------------------------------------------------------------------

type Edge = "length_from_m" | "length_to_m" | "line_from_m" | "line_to_m";

const EDGES: { key: Edge; label: string; min: number; max: number; step: number }[] = [
  { key: "length_from_m", label: "Length from, m", min: 0, max: MAX_LENGTH_M, step: 0.1 },
  { key: "length_to_m", label: "Length to, m", min: 0, max: MAX_LENGTH_M, step: 0.1 },
  { key: "line_from_m", label: "Line from, m (+ off)", min: -MAX_LINE_M, max: MAX_LINE_M, step: 0.01 },
  { key: "line_to_m", label: "Line to, m (+ off)", min: -MAX_LINE_M, max: MAX_LINE_M, step: 0.01 },
];

/** A zone edge typed by hand: kept as typed until Enter or leaving the field, so a half-typed number never moves
 * the other edge. */
function EdgeInput({ edge, value, onCommit }: { edge: (typeof EDGES)[number]; value: number; onCommit: (v: number) => void }) {
  const [draft, setDraft] = useState<string | null>(null);
  const commit = () => {
    if (draft !== null && draft.trim() !== "" && Number.isFinite(Number(draft))) onCommit(Number(draft));
    setDraft(null);
  };
  return (
    <Input
      type="number"
      inputMode="decimal"
      step={edge.step}
      min={edge.min}
      max={edge.max}
      value={draft ?? value.toFixed(2)}
      onChange={(ev) => setDraft(ev.target.value)}
      onBlur={commit}
      onKeyDown={(ev) => ev.key === "Enter" && commit()}
    />
  );
}

function PresetButtons({ title, presets, chosen, onPick }: { title: string; presets: typeof LENGTH_PRESETS; chosen?: string; onPick: (id: string) => void }) {
  return (
    <fieldset className="flex flex-col gap-2">
      <legend className={cn(look.label, "mb-2 text-muted-foreground")}>{title}</legend>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-2 xl:grid-cols-4">
        {presets.map((p) => {
          const on = chosen === p.id;
          return (
            <button
              key={p.id}
              type="button"
              aria-pressed={on}
              onClick={() => onPick(p.id)}
              className={cn(
                "flex min-h-11 flex-col items-start gap-1 border px-3 py-2.5 text-left transition-colors",
                on ? "border-foreground text-foreground" : "text-(--soft) hover:border-(--line-strong) hover:text-foreground",
              )}
            >
              <span className="text-[15px] text-foreground">{p.name}</span>
              <span className="text-[12.5px] leading-snug">{p.detail}</span>
            </button>
          );
        })}
      </div>
    </fieldset>
  );
}

export function BowlingPage() {
  const [saved, save] = useSaved();
  const [aiming, setAiming] = useState(false);
  const [copied, setCopied] = useState<"" | "copied" | "select">("");
  const ids = { name: useId(), yaml: useId(), pitch: useId(), edges: useId() };
  const t = saved.blocks[saved.current] ?? EMPTY.blocks[0];
  const yaml = toYaml(saved);

  const put = (next: Target) => {
    const blocks = saved.blocks.map((b, i) => (i === saved.current ? next : b));
    save({ ...saved, blocks });
    setCopied("");
  };
  const update = (patch: Partial<Target>) => put(onPitch({ ...t, ...patch }));
  const addBlock = () => {
    const blocks = [...saved.blocks, { ...t, name: nextName(saved.blocks) }];
    save({ ...saved, blocks, current: blocks.length - 1 });
  };
  const removeBlock = () => {
    if (saved.blocks.length < 2) return;
    const blocks = saved.blocks.filter((_, i) => i !== saved.current);
    save({ ...saved, blocks, current: Math.max(0, saved.current - 1) });
  };
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(yaml);
      setCopied("copied");
    } catch {
      setCopied("select");
      const el = document.getElementById(ids.yaml);
      if (el) window.getSelection()?.selectAllChildren(el);
    }
  };

  if (aiming) return <AimView target={t} arm={saved.arm} side={saved.side} onDone={() => setAiming(false)} />;

  const name = cleanName(t.name);
  const words = describe(t);
  return (
    <div className="grid gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(340px,1.15fr)] landscape:md:grid-cols-[minmax(0,1fr)_minmax(320px,1.15fr)]">
      {/* The pitch: tap or drag to place the zone */}
      <section aria-labelledby={ids.pitch} className="flex min-w-0 flex-col gap-3">
        <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
          <h2 id={ids.pitch}>
            <span className={cn(look.label, "text-foreground")}>Block {name || "(no name)"}: the target</span>
          </h2>
          <span className="text-[13px] text-(--soft)">Tap or drag on the pitch. Arrow keys move it too.</span>
        </div>
        <div className="mx-auto w-full max-w-[440px] border p-2 sm:p-3">
          <PitchMap
            target={t}
            onMove={(length_m, off_m) => put(moveTo(t, length_m, off_m))}
            className="block h-auto w-full"
            label={`The pitch from your end. The target for block ${name || "with no name"} is ${words}. Tap to move it, or use the arrow keys.`}
          />
        </div>
        <p className="text-[14px] leading-relaxed text-(--soft)" aria-live="polite">
          <span className="text-foreground">{words}</span>. <HonestyTag label="ASSUMED" /> your setting, not a measurement. The pitch is
          drawn wider than to scale so the line shows.
        </p>
        <fieldset className="grid grid-cols-2 gap-3 sm:max-w-md" aria-describedby={ids.edges}>
          <legend className="sr-only">The zone&apos;s edges in metres</legend>
          {EDGES.map((e) => (
            <label key={e.key} className="flex flex-col gap-1.5">
              <span className={cn(look.label, "text-muted-foreground")}>{e.label}</span>
              <EdgeInput edge={e} value={t[e.key]} onCommit={(v) => put(setEdge(t, e.key, v))} />
            </label>
          ))}
          <span id={ids.edges} className="col-span-2 text-[13px] text-(--soft)">
            Length from the batter&apos;s stumps. Line from the middle-stump line: plus to the off side, minus to the leg side.
          </span>
        </fieldset>
      </section>

      {/* The block: its name, presets, the batter and the bowler; then at the nets */}
      <section aria-label="This block" className="flex min-w-0 flex-col gap-6">
        <div className="flex flex-col gap-2">
          <span className={cn(look.label, "text-muted-foreground")}>Blocks</span>
          <div className="flex flex-wrap items-center gap-2">
            <Segments aria-label="Which block" className="flex-wrap">
              {saved.blocks.map((b, i) => (
                <Segment key={i} pressed={i === saved.current} onClick={() => save({ ...saved, current: i })}>
                  {cleanName(b.name) || "(no name)"}
                </Segment>
              ))}
            </Segments>
            <Button variant="outline" onClick={addBlock}>
              <Plus aria-hidden /> Add block
            </Button>
            {saved.blocks.length > 1 && (
              <Button variant="ghost" onClick={removeBlock} aria-label={`Remove block ${name || "with no name"}`}>
                <Trash2 aria-hidden /> Remove
              </Button>
            )}
          </div>
        </div>

        <label htmlFor={ids.name} className="flex flex-col gap-1.5">
          <span className={cn(look.label, "text-muted-foreground")}>Block name</span>
          <Input id={ids.name} value={t.name} maxLength={NAME_MAX} autoComplete="off" spellCheck={false} onChange={(e) => update({ name: e.target.value })} aria-describedby={`${ids.name}-hint`} />
          <span id={`${ids.name}-hint`} className="text-[13px] text-(--soft)">
            The label page tags each delivery with this name, so use the same one there.
          </span>
        </label>

        <PresetButtons
          title="Length"
          presets={LENGTH_PRESETS}
          chosen={lengthPreset(t)?.id}
          onPick={(id) => {
            const p = LENGTH_PRESETS.find((x) => x.id === id);
            if (p) update({ length_from_m: p.from, length_to_m: p.to });
          }}
        />
        <PresetButtons
          title="Line"
          presets={LINE_PRESETS}
          chosen={linePreset(t)?.id}
          onPick={(id) => {
            const p = LINE_PRESETS.find((x) => x.id === id);
            if (p) update({ line_from_m: p.from, line_to_m: p.to });
          }}
        />

        <div className="flex flex-wrap gap-x-8 gap-y-4">
          <div className="flex flex-col gap-2">
            <span className={cn(look.label, "text-muted-foreground")}>Batter, this block</span>
            <Segments aria-label="Which hand the batter bats with in this block">
              {(["right", "left"] as Hand[]).map((h) => (
                <Segment key={h} pressed={t.batter === h} onClick={() => update({ batter: h })}>
                  {h === "right" ? "Right-hand" : "Left-hand"}
                </Segment>
              ))}
            </Segments>
          </div>
          <div className="flex flex-col gap-2">
            <span className={cn(look.label, "text-muted-foreground")}>You bowl</span>
            <div className="flex flex-wrap gap-2">
              <Segments aria-label="Your bowling arm">
                {(["right", "left"] as Hand[]).map((h) => (
                  <Segment key={h} pressed={saved.arm === h} onClick={() => save({ ...saved, arm: h })}>
                    {h === "right" ? "Right-arm" : "Left-arm"}
                  </Segment>
                ))}
              </Segments>
              <Segments aria-label="Over or round the wicket">
                {(["over", "round"] as Side[]).map((s) => (
                  <Segment key={s} pressed={saved.side === s} onClick={() => save({ ...saved, side: s })}>
                    {s === "over" ? "Over" : "Round"}
                  </Segment>
                ))}
              </Segments>
            </div>
          </div>
        </div>
        <p className="text-[14px] leading-relaxed text-(--soft)">{bowlerWords(saved.arm, saved.side, t.batter)}.</p>

        <Button onClick={() => setAiming(true)} disabled={!name} className="self-start">
          <Maximize2 aria-hidden /> Show it at the nets
        </Button>
        {!name && <p className="text-[13px] text-destructive">Give the block a name first.</p>}

        <div className="flex flex-col gap-2 border-t pt-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className={cn(look.label, "text-foreground")}>For session.yaml</span>
            <Button variant="outline" onClick={copy} disabled={!yaml}>
              <Copy aria-hidden /> Copy
            </Button>
          </div>
          <pre id={ids.yaml} tabIndex={0} aria-label="The bowling: snippet for session.yaml" className="max-h-64 overflow-auto border px-3 py-2.5 font-mono text-[12.5px] leading-relaxed text-foreground">
            {yaml || "Name a block to get the snippet."}
          </pre>
          <p role="status" className="min-h-5 text-[13px] text-(--soft)">
            {copied === "copied" ? "Copied. Paste it at the end of session.yaml." : copied === "select" ? "This browser won't copy for the page: the snippet is selected, copy it yourself." : ""}
          </p>
          <p className="text-[13px] leading-relaxed text-muted-foreground">
            Paste it into the session&apos;s session.yaml, then check it with <code>python -m bowltarget check</code>. After the session, click each
            delivery&apos;s pitching point on the label page and the report counts each block&apos;s deliveries in its own zone. Nothing leaves this
            browser: the targets are kept on this device only.
          </p>
        </div>
      </section>
    </div>
  );
}

/** The view at the nets: the block's name, "Aim here" and the pitch with the zone, as big as the screen allows. */
function AimView({ target, arm, side, onDone }: { target: Target; arm: Hand; side: Side; onDone: () => void }) {
  const wake = useWakeLock(true);
  const titleId = useId();
  useEffect(() => {
    const onKey = (e: globalThis.KeyboardEvent) => e.key === "Escape" && onDone();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onDone]);
  const name = cleanName(target.name);
  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-labelledby={titleId}
      className="ghost-swing fixed inset-0 z-50 flex flex-col gap-4 overflow-auto bg-black p-[max(16px,env(safe-area-inset-top))_max(16px,env(safe-area-inset-right))_max(16px,env(safe-area-inset-bottom))_max(16px,env(safe-area-inset-left))] landscape:flex-row landscape:items-center landscape:gap-8"
    >
      <div className="flex shrink-0 flex-col gap-3 landscape:w-[42%] landscape:max-w-lg">
        <div className="flex items-start justify-between gap-4">
          <div className="flex flex-col gap-1">
            <span className={cn(look.label, "text-muted-foreground")}>Block</span>
            <span className="ghost-swing-display text-[clamp(28px,6vmin,56px)] leading-none break-all text-foreground">{name}</span>
          </div>
          <Button variant="outline" onClick={onDone} autoFocus aria-label="Done: back to setting the target">
            <X aria-hidden /> Done
          </Button>
        </div>
        <h1 id={titleId} className="ghost-swing-display text-[clamp(52px,14vmin,140px)] leading-[0.95] text-(--ghost)">
          Aim here
        </h1>
        <p className="text-[clamp(15px,2.6vmin,22px)] leading-snug text-(--soft)">{describe(target)}.</p>
        <p className="text-[clamp(13px,2vmin,17px)] leading-snug text-muted-foreground">{bowlerWords(arm, side, target.batter)}.</p>
        <p className="flex flex-wrap items-baseline gap-x-2 text-[13px] text-muted-foreground" role="status">
          <Tag tone={wake === "on" ? "plain" : "muted"}>{wake === "on" ? "SCREEN ON" : "SCREEN MAY SLEEP"}</Tag>
          <span>{WAKE_WORDS[wake]}</span>
        </p>
      </div>
      <div className="flex min-h-0 min-w-0 flex-1 items-center justify-center">
        <PitchMap target={target} big className="block h-auto max-h-full w-full portrait:max-h-[58svh] landscape:max-h-[90svh]" />
      </div>
    </div>
  );
}
