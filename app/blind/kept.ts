// The blind checks a coach has done, in this browser and nowhere else: what was picked, never a swing. One for each
// player, the newest, and one for the two videos that are nobody's. Removing a player takes theirs with them.

import { useMemo, useSyncExternalStore } from "react";
import { noteKept } from "../ghost/saving";
import { readDone, type Done } from "./trial";

const KEY = "ghost.coach.blind.v1", CHANGED = "ghost:blind";
/** What a blocked or full browser wouldn't keep: it lasts as long as the page. */
let spare: string | null = null;

const raw = (): string => {
  if (spare !== null) return spare;
  try {
    return localStorage.getItem(KEY) ?? "";
  } catch {
    return "";
  }
};
function read(text: string): Map<string, Done> {
  try {
    const all: unknown = JSON.parse(text || "{}");
    return new Map(Object.entries(all && typeof all === "object" ? all : {}).flatMap(([id, v]) => { const d = readDone(v); return d ? [[id, d] as const] : []; }));
  } catch {
    return new Map();
  }
}
function write(all: Map<string, Done>) {
  const text = JSON.stringify(Object.fromEntries(all));
  try {
    localStorage.setItem(KEY, text);
    spare = null;
  } catch {
    spare = text;
  }
  noteKept("blind", spare === null);
  window.dispatchEvent(new Event(CHANGED));
}

export const getBlind = (id: string): Done | null => read(raw()).get(id) ?? null;
export const putBlind = (id: string, done: Done) => write(read(raw()).set(id, done));
export function dropBlind(ids: readonly string[]) {
  const all = read(raw()), some = ids.filter((id) => all.delete(id));
  if (some.length) write(all);
}

const on = (heard: () => void) => {
  window.addEventListener("storage", heard);
  window.addEventListener(CHANGED, heard);
  return () => {
    window.removeEventListener("storage", heard);
    window.removeEventListener(CHANGED, heard);
  };
};
/** This player's blind check, or null. */
export function useBlind(id: string): Done | null {
  const text = useSyncExternalStore(on, raw, () => "");
  return useMemo(() => read(text).get(id) ?? null, [text, id]);
}
