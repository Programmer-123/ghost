"use client";

// What the two target pages (the squash drive and the tennis serve) share on court: remembering the targets in
// this browser, keeping the screen on while the target is shown, the full-screen "Aim here" view around a
// diagram, and the copyable `targets:` snippet. No server and no network.

import { useCallback, useEffect, useId, useMemo, useState, useSyncExternalStore, type ReactNode } from "react";
import { Copy, X } from "lucide-react";
import { Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { noteKept } from "../saving";

// ---- what a page remembers ------------------------------------------------------------------------------------

/**
 * A hook for one value kept in localStorage under `key`, read back with `parse` (which must give a safe value for
 * anything, including null). When storage is blocked or full (a private window, a full phone) the value lives in memory
 * until reload, and the page can say so (../saving). What it is set to can be worked out from what is there by then
 * (`(was) => next`), for whoever had to wait for something first. `raw` and `put` are the text itself, outside React.
 */
export function storedHook<T extends object>(key: string, parse: (raw: string | null) => T): Stored<T> {
  const changed = `ghost:stored:${key}`;
  let memory: string | null = null;
  const readRaw = (): string | null => {
    if (memory !== null) return memory;
    try {
      return window.localStorage.getItem(key);
    } catch {
      return null;
    }
  };
  const subscribe = (on: (e: Event) => void): (() => void) => {
    window.addEventListener("storage", on); // another tab stored it
    window.addEventListener(changed, on);
    return () => {
      window.removeEventListener("storage", on);
      window.removeEventListener(changed, on);
    };
  };
  const put = (text: string) => {
    try {
      window.localStorage.setItem(key, text);
      memory = null;
    } catch {
      memory = text;
    }
    noteKept(key, memory === null);
    window.dispatchEvent(new Event(changed));
  };
  function useStored(): [T, (next: T | ((was: T) => T)) => void] {
    const raw = useSyncExternalStore(subscribe, readRaw, () => null);
    const value = useMemo(() => parse(raw), [raw]);
    const set = useCallback((next: T | ((was: T) => T)) => put(JSON.stringify(typeof next === "function" ? next(parse(readRaw())) : next)), []);
    return [value, set];
  }
  return Object.assign(useStored, { raw: readRaw, put, subscribe, inMemory: () => memory !== null });
}
type Stored<T> = {
  (): [T, (next: T | ((was: T) => T)) => void];
  raw(): string | null;
  put(text: string): void;
  subscribe(on: (e: Event) => void): () => void;
  /** The browser refused the last one, so it lasts only as long as the page is open. */
  inMemory(): boolean;
};

// ---- keeping the screen on --------------------------------------------------------------------------------------

export type Wake = "asking" | "on" | "refused" | "unsupported";

export function useWakeLock(active: boolean): Wake {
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

export const WAKE_WORDS: Record<Wake, string> = {
  asking: "Asking to keep the screen on…",
  on: "The screen stays on while this is open.",
  refused: "The browser refused to keep the screen on (low battery mode can do this). Set Auto-Lock to Never while you play.",
  unsupported: "This browser can't keep the screen on. Set Auto-Lock to Never in Settings while you play.",
};

// ---- the on-court view --------------------------------------------------------------------------------------------

type AimProps = {
  /** The small label over the name ("Block", "You call"). */
  kicker: string;
  /** The block's name, big. */
  name?: string;
  /** The biggest words on the screen. */
  title?: string;
  /** Where to aim, in words. */
  words: ReactNode;
  /** Names the Done button for screen readers. */
  doneLabel: string;
  onDone: () => void;
  /** A button under Done, such as the next set. */
  action?: ReactNode;
  /** The diagram, as big as the screen allows. */
  children: ReactNode;
};

/** The on-court view: the block's name, "Aim here", where in words, whether the screen stays on, and the diagram. */
export function AimScreen({ kicker, name, title = "Aim here", words, doneLabel, onDone, action, children }: AimProps) {
  const wake = useWakeLock(true);
  const titleId = useId();
  useEffect(() => {
    const onKey = (e: globalThis.KeyboardEvent) => e.key === "Escape" && onDone();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onDone]);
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
            <span className={cn(mono.label, "text-muted-foreground")}>{kicker}</span>
            {name && <span className="ghost-swing-display text-[clamp(28px,6vmin,56px)] leading-none wrap-anywhere text-foreground">{name}</span>}
          </div>
          <div className="flex shrink-0 flex-col items-stretch gap-2">
            <Button variant="outline" onClick={onDone} autoFocus aria-label={doneLabel}>
              <X aria-hidden /> Done
            </Button>
            {action}
          </div>
        </div>
        <h1 id={titleId} className="ghost-swing-display text-[clamp(52px,14vmin,140px)] leading-[0.95] text-(--ghost)">
          {title}
        </h1>
        <p className="text-[clamp(15px,2.6vmin,22px)] leading-snug text-(--soft)">{words}</p>
        <p className="flex flex-wrap items-baseline gap-x-2 text-[13px] text-muted-foreground" role="status">
          <Tag tone={wake === "on" ? "plain" : "muted"}>{wake === "on" ? "SCREEN ON" : "SCREEN MAY SLEEP"}</Tag>
          <span>{WAKE_WORDS[wake]}</span>
        </p>
      </div>
      <div className="flex min-h-0 min-w-0 flex-1 items-center justify-center landscape:self-stretch">{children}</div>
    </div>
  );
}

// ---- the snippet ----------------------------------------------------------------------------------------------------

type SnippetProps = {
  /** The YAML to copy; empty when there is nothing to copy yet. */
  yaml: string;
  /** Where it goes, as the panel's title ("For session.yaml"). */
  title: string;
  /** Names the snippet for screen readers. */
  label: string;
  /** Shown in place of the snippet while `yaml` is empty. */
  empty: string;
  /** Shown once it is copied. */
  copiedWords: string;
  /** What to do with it, under the snippet. */
  children: ReactNode;
};

/** The copyable snippet: a Copy button, the snippet itself (selected for the player when copying is refused). */
export function SnippetPanel({ yaml, title, label, empty, copiedWords, children }: SnippetProps) {
  const id = useId();
  // Which snippet the last copy was for, so an edit clears the message by itself.
  const [copied, setCopied] = useState<{ yaml: string; how: "copied" | "select" } | null>(null);
  const how = copied?.yaml === yaml ? copied.how : "";
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(yaml);
      setCopied({ yaml, how: "copied" });
    } catch {
      setCopied({ yaml, how: "select" });
      const el = document.getElementById(id);
      if (el) window.getSelection()?.selectAllChildren(el);
    }
  };
  return (
    <div className="flex flex-col gap-2 border-t pt-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className={cn(mono.label, "text-foreground")}>{title}</span>
        <Button variant="outline" onClick={copy} disabled={!yaml}>
          <Copy aria-hidden /> Copy
        </Button>
      </div>
      <pre id={id} tabIndex={0} aria-label={label} className="max-h-64 overflow-auto border px-3 py-2.5 font-mono text-[12.5px] leading-relaxed text-foreground">
        {yaml || empty}
      </pre>
      <p role="status" className="min-h-5 text-[13px] text-(--soft)">
        {how === "copied" ? copiedWords : how === "select" ? "This browser won't copy for the page: the snippet is selected, copy it yourself." : ""}
      </p>
      <p className="text-[13px] leading-relaxed text-muted-foreground">{children}</p>
    </div>
  );
}
