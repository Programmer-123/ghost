// Where the coach's letterbox is, for the links they send from this browser: a player who opens one can then send their
// counts straight to it. There while the browser is signed in (engine.ts writes it), and gone when it isn't.

import { useSyncExternalStore } from "react";

const KEY = "ghost.coach.post.v1";
const CHANGED = "ghost:keep:address";
let held: string | null = null; // when the browser won't store it

function read(): string | null {
  try {
    return localStorage.getItem(KEY) ?? held;
  } catch {
    return held;
  }
}
export function setAddress(address: string | null) {
  if (read() === address) return;
  held = address;
  try {
    if (address) localStorage.setItem(KEY, address);
    else localStorage.removeItem(KEY);
  } catch {
    // It lasts as long as the page is open.
  }
  window.dispatchEvent(new Event(CHANGED));
}
const subscribe = (on: () => void) => {
  window.addEventListener("storage", on);
  window.addEventListener(CHANGED, on);
  return () => {
    window.removeEventListener("storage", on);
    window.removeEventListener(CHANGED, on);
  };
};
const useStored = (): string | null => useSyncExternalStore(subscribe, read, () => null);
/** The address, or null when players' counts don't come to this browser's coach by themselves. */
export const useAddress: typeof useStored = process.env.COACH_POST === "on" ? useStored : () => null;
