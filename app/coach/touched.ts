// Which swing pictures and body checks have changed since they were last saved to the coach's other devices
// (../keep/engine.ts). Only written down in a browser that is signed in, so a page without sign-in keeps no list. The
// two picture stores say what they changed here, and know nothing else about it. No React.

import { FIELDS } from "../keep/fields";
import { KEEPING } from "../keep/on";

/** There in a browser that is signed in, with the plan fields known to the page that last wrote the players. Also how
 *  the page can tell that the browser has cleared its storage. */
export const SIGNED_IN = "ghost.coach.keep.v1";
const TOUCHED = "ghost.coach.keep.touched.v1";
/** Something here has changed that the other devices don't have. */
export const CHANGED = "ghost:keep:changed";

/** A picture's name, and when it was changed. */
export type Touched = Record<string, number>;
/** What the browser wouldn't store, for as long as the page is open. Without it, every change would look like one that was
 *  made before the coach signed in, and give way to what the server has. */
const held = new Map<string, string | null>();
const read = (key: string): string | null => {
  if (held.has(key)) return held.get(key) ?? null;
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
};
const store = (key: string, value: string | null) => {
  try {
    if (value === null) localStorage.removeItem(key);
    else localStorage.setItem(key, value);
    held.delete(key);
  } catch {
    held.set(key, value);
  }
};

export function readTouched(): Touched {
  try {
    const v = JSON.parse(read(TOUCHED) ?? "{}");
    return v && typeof v === "object" ? v : {};
  } catch {
    return {};
  }
}
const write = (t: Touched) => store(TOUCHED, Object.keys(t).length ? JSON.stringify(t) : null);

/** The plan fields known to every page that has stored the players since they were last saved, or null when this browser
 *  isn't signed in, or has been cleared since. */
export function wrote(): readonly string[] | null {
  try {
    const v: unknown = JSON.parse(read(SIGNED_IN) ?? "null");
    return Array.isArray(v) ? v.filter((k): k is string => typeof k === "string") : null;
  } catch {
    return null;
  }
}
/** This page has just stored the players, so any field it has never heard of may be missing from them. */
export function wroteHere() {
  const was = wrote();
  if (was) store(SIGNED_IN, JSON.stringify(was.filter((k) => FIELDS.includes(k))));
}
/** This browser is signed in from now on, or isn't any more. */
export const sign = (on: boolean) => store(SIGNED_IN, on ? JSON.stringify(FIELDS) : null);

let last = 0;
export function touched(...keys: string[]) {
  if (!KEEPING || read(SIGNED_IN) === null) return;
  last = Math.max(last + 1, Date.now()); // two changes in one millisecond are still two
  write({ ...readTouched(), ...Object.fromEntries(keys.map((k) => [k, last])) });
  window.dispatchEvent(new Event(CHANGED));
}
/** These have been saved, unless they changed again while they were on their way. */
export function untouch(done: Touched) {
  write(Object.fromEntries(Object.entries(readTouched()).filter(([k, at]) => done[k] !== at)));
}
