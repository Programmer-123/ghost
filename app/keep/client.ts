"use client";

// What the rest of the page knows about saving to the coach's other devices: whether they are signed in, and how it is
// going. Everything that does the work is a part of its own (start.ts), fetched only by a browser that is signed in or
// by somebody opening the account screen, so a player's phone never loads it.

import { useEffect, useSyncExternalStore } from "react";
import { SIGNED_IN } from "../coach/touched";
import type { Engine, Status } from "./engine";
import { DATABASE } from "./row";

/** A picture has come from another device, or gone because it was dropped there. Its name is the event's `detail`. */
export const SENT = "ghost:keep:sent";

export const NOT_YET: Status = { signed: null, busy: false, owed: false, at: null, trouble: null, pictures: 0, spare: null, shutting: false };
let now = NOT_YET;
const watchers = new Set<() => void>();
const tell = (s: Status) => {
  now = s;
  watchers.forEach((w) => w());
};

let asked: Promise<Engine> | null = null;
/** The part that does the work. Fails when it can't be fetched, and can be asked for again. */
export function keeper(): Promise<Engine> {
  // Written out here, not read from on.ts, so that a build without it leaves the whole part out.
  return (asked ??= (process.env.COACH_KEEP === "on" ? import("./start") : Promise.reject(new Error("switched off"))).then(
    ({ start }) => {
      const engine = start();
      engine.watch(() => tell(engine.status()));
      tell(engine.status());
      return engine;
    },
    (e) => {
      asked = null;
      tell({ ...now, trouble: "offline" });
      throw e;
    },
  ));
}

/** Is this browser signed in? One that has cleared what the page keeps may still have the coach's key. */
async function signedIn(): Promise<boolean> {
  try {
    if (localStorage.getItem(SIGNED_IN)) return true;
    return ((await indexedDB.databases?.()) ?? []).some((d) => d.name === DATABASE);
  } catch {
    return false;
  }
}
const wake = async () => {
  if (await signedIn()) await keeper().catch(() => {});
  else if (!asked) tell({ ...NOT_YET, signed: false });
};
const subscribe = (on: () => void) => {
  watchers.add(on);
  return () => void watchers.delete(on);
};

/** How the saving is going. `signed` is null until that is known. */
export const useKeep = (): Status => useSyncExternalStore(subscribe, () => now, () => NOT_YET);

/** Starts the saving in a browser that is signed in, and keeps trying while the page is open. For the page's frame. */
export function useKeeping(here: boolean) {
  useEffect(() => {
    if (process.env.COACH_KEEP !== "on" || !here) return;
    const again = () => void (!asked && document.visibilityState === "visible" && wake());
    again();
    const other = (e: StorageEvent) => void (e.key === SIGNED_IN && again()); // signed in or out in another tab
    window.addEventListener("online", again);
    window.addEventListener("storage", other);
    document.addEventListener("visibilitychange", again);
    return () => {
      window.removeEventListener("online", again);
      window.removeEventListener("storage", other);
      document.removeEventListener("visibilitychange", again);
    };
  }, [here]);
}
