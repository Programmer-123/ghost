"use client";

// A small setting the page remembers in this browser (localStorage), such as "Compare me with" and
// which reference layers are on. Every reader of the same key stays in step, in this tab and others.
// When storage is blocked (a private window), the choice still holds until the page reloads.

import { useCallback, useSyncExternalStore } from "react";

const CHANGED = "ghost:stored-choice";
/** Choices kept only in memory because storage refused them. */
const memory = new Map<string, string>();

function readStored(key: string): string | null {
  if (memory.has(key)) return memory.get(key) ?? null;
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function subscribe(onChange: () => void): () => void {
  window.addEventListener("storage", onChange);
  window.addEventListener(CHANGED, onChange);
  return () => {
    window.removeEventListener("storage", onChange);
    window.removeEventListener(CHANGED, onChange);
  };
}

/** Pass `allowed` as a constant (module level), so the reader stays the same between renders. */
export function useStoredChoice<T extends string>(key: string, allowed: readonly T[], fallback: T): [T, (next: T) => void] {
  const read = useCallback((): T => {
    const stored = readStored(key);
    return stored !== null && (allowed as readonly string[]).includes(stored) ? (stored as T) : fallback;
  }, [key, allowed, fallback]);
  // The server render (and the first render in the browser) uses the fallback, so hydration matches.
  const value = useSyncExternalStore(subscribe, read, () => fallback);
  const set = useCallback(
    (next: T) => {
      try {
        window.localStorage.setItem(key, next);
        memory.delete(key);
      } catch {
        memory.set(key, next);
      }
      window.dispatchEvent(new Event(CHANGED));
    },
    [key],
  );
  return [value, set];
}

export const ON_OFF = ["on", "off"] as const;
export type OnOff = (typeof ON_OFF)[number];

/** The settings' keys, in one place. */
export const STORED = {
  compareWith: "ghost.compareWith",
  referenceLayer: "ghost.layer.reference",
  proShapeLayer: "ghost.layer.proShape",
} as const;
