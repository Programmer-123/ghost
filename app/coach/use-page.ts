"use client";

// The few things every coach screen asks the browser: which screen the address names, the time, and whether the phone
// can open its share sheet. All are null or false while the page is drawn on the server.

import { useCallback, useSyncExternalStore } from "react";
import { notKept, onSaving } from "../ghost/saving";
import { storedHook } from "../ghost/target/on-court";
import { useAddress } from "../keep/address";
import { KEEPING, POSTING } from "../keep/on";
import { PLANS_KEY, addressed, parseStore } from "./plan";
import { wroteHere } from "./touched";

const onHash = (on: () => void) => {
  window.addEventListener("hashchange", on);
  return () => window.removeEventListener("hashchange", on);
};
/** What is after "#", or null before the page has started. */
export const useHash = () => useSyncExternalStore(onHash, () => window.location.hash, () => null);

export const go = (to: string) => {
  window.location.hash = to;
};
/** Goes there without leaving the old address in the history, for a link that has been read and saved. */
export const swap = (to: string) => window.location.replace(`#${to}`);

const MINUTE = 60_000;
const onMinute = (on: () => void) => {
  const timer = window.setInterval(on, MINUTE);
  document.addEventListener("visibilitychange", on);
  return () => {
    window.clearInterval(timer);
    document.removeEventListener("visibilitychange", on);
  };
};
/** Now, to the minute. */
export const useNow = () => useSyncExternalStore(onMinute, () => Math.floor(Date.now() / MINUTE) * MINUTE, () => 0);

const never = () => () => {};
export const useCanShare = () => useSyncExternalStore(never, () => typeof navigator.share === "function", () => false);

/** The coach's players, in this browser. */
export const usePlayers = storedHook(PLANS_KEY, parseStore);
if (KEEPING && typeof window !== "undefined") usePlayers.subscribe((e) => e.type !== "storage" && wroteHere());
/** A player's own copy of the plans they were sent, kept apart so a player's phone never looks like a coach's. */
export const useMine = storedHook("ghost.coach.mine.v1", parseStore);

/** What this browser is refusing to keep, or "" when all is well. */
export const useNotKept = () => useSyncExternalStore(onSaving, notKept, () => "");

/** The address of this page with something after "#", for a link to send. One that asks for counts says where they go, when
 *  this coach's come in by themselves. */
export function useLink() {
  const post = useAddress();
  return useCallback((what: "plan" | "counts" | "result" | "team", code: string) => `${window.location.origin}${window.location.pathname}#${what}=${POSTING && (what === "plan" || what === "team") ? addressed(code, post) : code}`, [post]);
}
