"use client";

// Target practice on court: set a target box for each block, show it big on a propped-up phone or iPad while
// you play, and copy the `targets:` snippet for session.yaml. No server and no network: everything stays in this
// browser (localStorage). The numbers here are settings the player chooses, not measurements.

import { useCallback, useEffect, useId, useMemo, useState, useSyncExternalStore } from "react";
import { Copy, Maximize2, Plus, Trash2, X } from "lucide-react";
import { Segment, Segments, Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";
import { look } from "../look";
import { TargetWall } from "./target-wall";
import {
  EMPTY,
  NAME_MAX,
  PRESETS,
  STANDARD_BOX,
  STORAGE_KEY,
  TIGHT_BOX,
  cleanName,
  describe,
  isStandard,
  nextName,
  onWall,
  parseSaved,
  toYaml,
  type Saved,
  type Target,
} from "./target";

// ---- what the page remembers ----------------------------------------------------------------------------------

const CHANGED = "ghost:target-saved";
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

// ---- keeping the screen on --------------------------------------------------------------------------------------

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
  refused: "The browser refused to keep the screen on (low battery mode can do this). Set Auto-Lock to Never while you play.",
  unsupported: "This browser can't keep the screen on. Set Auto-Lock to Never in Settings while you play.",
};

// ---- the page -----------------------------------------------------------------------------------------------------

const fmt = (v: number) => v.toFixed(2);

export function TargetPage() {
  const [saved, save] = useSaved();
  const [aiming, setAiming] = useState(false);
  const [copied, setCopied] = useState<"" | "copied" | "select">("");
  const ids = { name: useId(), x: useId(), y: useId(), yaml: useId(), wall: useId() };
  const t = saved.blocks[saved.current] ?? EMPTY.blocks[0];
  const yaml = toYaml(saved.blocks);
  const standard = isStandard(t);

  const update = (patch: Partial<Target>) => {
    const blocks = saved.blocks.map((b, i) => (i === saved.current ? onWall({ ...b, ...patch }) : b));
    save({ ...saved, blocks });
    setCopied("");
  };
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

  if (aiming) return <AimView target={t} hand={saved.hand} onDone={() => setAiming(false)} />;

  const name = cleanName(t.name);
  return (
    <div className="grid gap-8 lg:grid-cols-[minmax(0,1.35fr)_minmax(320px,1fr)] landscape:md:grid-cols-[minmax(0,1.35fr)_minmax(300px,1fr)]">
      {/* The wall: tap or drag to place the target */}
      <section aria-labelledby={ids.wall} className="flex min-w-0 flex-col gap-3">
        <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
          <h2 id={ids.wall}>
            <span className={cn(look.label, "text-foreground")}>Block {name || "(no name)"}: the target</span>
          </h2>
          <span className="text-[13px] text-(--soft)">Tap or drag on the wall. Arrow keys move it too.</span>
        </div>
        <div className="border p-2 sm:p-3">
          <TargetWall
            target={t}
            hand={saved.hand}
            onMove={(x_m, y_m) => update({ x_m, y_m })}
            className="block h-auto w-full"
            label={`Front wall. The target for block ${name || "with no name"} is ${describe(t)}. Tap to move it, or use the arrow keys.`}
          />
        </div>
        <p className="text-[14px] leading-relaxed text-(--soft)" aria-live="polite">
          <span className="text-foreground">{describe(t)}</span>. The zone reaches{" "}
          <span className={look.value}>{fmt(t.half_width_m)} m</span> either side and{" "}
          <span className={look.value}>{fmt(t.half_height_m)} m</span> above and below
          {standard ? ": shotq's standard zone." : "."}
        </p>
        <div className="grid grid-cols-2 gap-3 sm:max-w-md">
          <label htmlFor={ids.x} className="flex flex-col gap-1.5">
            <span className={cn(look.label, "text-muted-foreground")}>From side wall, m</span>
            <Input id={ids.x} type="number" inputMode="decimal" step={0.05} min={0} max={6.4} value={t.x_m} onChange={(e) => e.target.value !== "" && update({ x_m: Number(e.target.value) })} />
          </label>
          <label htmlFor={ids.y} className="flex flex-col gap-1.5">
            <span className={cn(look.label, "text-muted-foreground")}>Height, m</span>
            <Input id={ids.y} type="number" inputMode="decimal" step={0.05} min={0} max={4.57} value={t.y_m} onChange={(e) => e.target.value !== "" && update({ y_m: Number(e.target.value) })} />
          </label>
        </div>
      </section>

      {/* The block: its name, a preset, the box's size; then on court */}
      <section aria-label="This block" className="flex min-w-0 flex-col gap-6">
        <div className="flex flex-col gap-2">
          <span className={cn(look.label, "text-muted-foreground")} id={`${ids.name}-blocks`}>
            Blocks
          </span>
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
            The block&apos;s name in session.yaml&apos;s <code>blocks:</code> (the clip&apos;s block).
          </span>
        </label>

        <fieldset className="flex flex-col gap-2">
          <legend className={cn(look.label, "mb-2 text-muted-foreground")}>Start from</legend>
          <div className="grid gap-2 sm:grid-cols-3 lg:grid-cols-1 xl:grid-cols-3">
            {PRESETS.map((p) => {
              const on = t.x_m === p.x_m && t.y_m === p.y_m;
              return (
                <button
                  key={p.id}
                  type="button"
                  aria-pressed={on}
                  onClick={() => update({ x_m: p.x_m, y_m: p.y_m })}
                  className={cn(
                    "flex min-h-11 flex-col items-start gap-1 border px-3 py-2.5 text-left transition-colors",
                    on ? "border-foreground text-foreground" : "text-(--soft) hover:border-(--line-strong) hover:text-foreground",
                  )}
                >
                  <span className="text-[15px] text-foreground">{p.title}</span>
                  <span className="text-[12.5px] leading-snug">{p.detail}</span>
                </button>
              );
            })}
          </div>
        </fieldset>

        <div className="flex flex-col gap-2">
          <span className={cn(look.label, "text-muted-foreground")}>Size of the zone</span>
          <Segments aria-label="Size of the zone">
            <Segment pressed={standard} onClick={() => update({ ...STANDARD_BOX })}>
              Standard
            </Segment>
            <Segment pressed={t.half_width_m === TIGHT_BOX.half_width_m && t.half_height_m === TIGHT_BOX.half_height_m} onClick={() => update({ ...TIGHT_BOX })}>
              Tight
            </Segment>
          </Segments>
          <span className="text-[13px] text-(--soft)">Standard is shotq&apos;s zone. Tight is for when you already hit it.</span>
        </div>

        <div className="flex flex-col gap-2">
          <span className={cn(look.label, "text-muted-foreground")}>You play</span>
          <Segments aria-label="Which hand you play with">
            <Segment pressed={saved.hand === "right"} onClick={() => save({ ...saved, hand: "right" })}>
              Right-handed
            </Segment>
            <Segment pressed={saved.hand === "left"} onClick={() => save({ ...saved, hand: "left" })}>
              Left-handed
            </Segment>
          </Segments>
        </div>

        <Button onClick={() => setAiming(true)} disabled={!name} className="self-start">
          <Maximize2 aria-hidden /> Show it on court
        </Button>
        {!name && <p className="text-[13px] text-destructive">Give the block a name first.</p>}

        <div className="flex flex-col gap-2 border-t pt-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className={cn(look.label, "text-foreground")}>For session.yaml</span>
            <Button variant="outline" onClick={copy} disabled={!yaml}>
              <Copy aria-hidden /> Copy
            </Button>
          </div>
          <pre id={ids.yaml} tabIndex={0} aria-label="The targets: snippet for session.yaml" className="max-h-64 overflow-auto border px-3 py-2.5 font-mono text-[12.5px] leading-relaxed text-foreground">
            {yaml || "Name a block to get the snippet."}
          </pre>
          <p role="status" className="min-h-5 text-[13px] text-(--soft)">
            {copied === "copied" ? "Copied. Paste it at the end of session.yaml." : copied === "select" ? "This browser won't copy for the page: the snippet is selected, copy it yourself." : ""}
          </p>
          <p className="text-[13px] leading-relaxed text-muted-foreground">
            Paste it into the session&apos;s session.yaml, then check it with <code>python -m targetmode check</code>. The report then counts each
            block&apos;s drives in its own zone. Nothing leaves this browser: the targets are kept on this device only.
          </p>
        </div>
      </section>
    </div>
  );
}

/** The on-court view: the block's name, "Aim here" and the wall with the box, as big as the screen allows. */
function AimView({ target, hand, onDone }: { target: Target; hand: "right" | "left"; onDone: () => void }) {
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
      <div className="flex shrink-0 flex-col gap-3 landscape:w-[34%] landscape:max-w-md">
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
        <p className="flex flex-wrap items-baseline gap-x-2 text-[13px] text-muted-foreground" role="status">
          <Tag tone={wake === "on" ? "plain" : "muted"}>{wake === "on" ? "SCREEN ON" : "SCREEN MAY SLEEP"}</Tag>
          <span>{WAKE_WORDS[wake]}</span>
        </p>
      </div>
      <div className="flex min-h-0 min-w-0 flex-1 items-center justify-center">
        <TargetWall target={target} hand={hand} big className="block h-auto max-h-full w-full portrait:max-h-[62svh] landscape:max-h-[88svh]" />
      </div>
    </div>
  );
}
