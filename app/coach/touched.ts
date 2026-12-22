// Which swing pictures and body checks have changed since they were last saved to the coach's other devices
// (../keep/engine.ts). Only written down in a browser that is signed in, so a page without sign-in keeps no list. The
// two picture stores say what they changed here, and know nothing else about it. No React.

import { KEEPING } from "../keep/on";

/** There in a browser that is signed in, with the plan fields known to the page that last wrote the players. Also how
 *  the page can tell that the browser has cleared its storage. */
export const SIGNED_IN = "ghost.coach.keep.v1";
const TOUCHED = "ghost.coach.keep.touched.v1";
/** Something here has changed that the other devices don't have. */
export const CHANGED = "ghost:keep:changed";

/** A picture's name, and when it was changed. */
export type Touched = Record<string, number>;
export function readTouched(): Touched {
  try {
    const v = JSON.parse(localStorage.getItem(TOUCHED) ?? "{}");
    return v && typeof v === "object" ? v : {};
  } catch {
    return {};
  }
}
const write = (t: Touched) => {
  try {
    if (Object.keys(t).length) localStorage.setItem(TOUCHED, JSON.stringify(t));
    else localStorage.removeItem(TOUCHED);
  } catch {}
};

let last = 0;
export function touched(...keys: string[]) {
  if (!KEEPING) return;
  try {
    if (!localStorage.getItem(SIGNED_IN)) return;
  } catch {
    return;
  }
  last = Math.max(last + 1, Date.now()); // two changes in one millisecond are still two
  write({ ...readTouched(), ...Object.fromEntries(keys.map((k) => [k, last])) });
  window.dispatchEvent(new Event(CHANGED));
}
/** These have been saved, unless they changed again while they were on their way. */
export function untouch(done: Touched) {
  write(Object.fromEntries(Object.entries(readTouched()).filter(([k, at]) => done[k] !== at)));
}
export const forgetTouched = () => write({});
