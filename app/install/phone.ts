// How this phone puts the page on a Home Screen. A browser's own offer to do that comes once, soon
// after the page has loaded, so it is caught here and kept for whoever opens the screen that uses it.

import { useSyncExternalStore } from "react";
import { isApple, isInside } from "./where";

/** How somebody adds it here: a button of ours, the browser's own menu, or Apple's Share sheet or File menu. */
export type Way = "button" | "menu" | "share" | "file";

type Offer = Event & { prompt: () => Promise<unknown>; userChoice: Promise<{ outcome: "accepted" | "dismissed" }> };

let offer: Offer | null = null;
let added = false;
const watching = new Set<() => void>();
const tell = () => watching.forEach((on) => on());

if (typeof window !== "undefined") {
  window.addEventListener("beforeinstallprompt", (e) => {
    e.preventDefault(); // or Chrome lays its own bar over the In and Out buttons
    offer = e as Offer;
    tell();
  });
  window.addEventListener("appinstalled", () => {
    offer = null;
    added = true;
    tell();
  });
}

const onChange = (on: () => void) => {
  watching.add(on);
  return () => void watching.delete(on);
};
const never = () => () => {};

const touch = () => navigator.maxTouchPoints > 1;
/** What to call it. An iPad says it's a Mac, but only one of them has a screen to touch. */
const device = () => (!isApple() ? "phone" : !touch() ? "Mac" : /iPhone|iPod/.test(navigator.userAgent) ? "iPhone" : "iPad");

export const useApple = () => useSyncExternalStore(never, isApple, () => false);
export const useDevice = () => useSyncExternalStore(never, device, () => "phone" as const);
export const useInside = () => useSyncExternalStore(never, isInside, () => false);
export const useWay = () => useSyncExternalStore<Way>(onChange, () => (isApple() ? (touch() ? "share" : "file") : offer ? "button" : "menu"), () => "menu");
/** It went on the Home Screen while this page was open. */
export const useAdded = () => useSyncExternalStore(onChange, () => added, () => false);

/** Puts the browser's own question up. It can only be asked once, so after a no the menu is the way. */
export async function askToAdd() {
  const asked = offer;
  if (!asked) return;
  await asked.prompt();
  await asked.userChoice;
  if (offer === asked) offer = null;
  tell();
}

const onLine = (on: () => void) => {
  window.addEventListener("online", on);
  window.addEventListener("offline", on);
  return () => {
    window.removeEventListener("online", on);
    window.removeEventListener("offline", on);
  };
};
/** False only when the phone itself says it has no signal. */
export const useSignal = () => useSyncExternalStore(onLine, () => navigator.onLine, () => true);
