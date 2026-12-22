"use client";

// The last time two on a captain's list became one, held so that it can be undone. It lasts as long as this page is open,
// on whichever of the team's screens the captain is looking at.

import { useSyncExternalStore } from "react";
import { movePictures } from "./move-pictures";
import type { Step } from "./twins";

export type Joined = {
  team: string;
  /** The captain said they were one person. Otherwise a typed name gave up its place by itself. */
  asked: boolean;
  steps: readonly Step[];
  /** Puts the pictures of whoever went back with them. */
  picturesBack: () => Promise<void>;
};

let last: Joined | null = null;
const CHANGED = "ghost:joined";
const set = (next: Joined | null) => {
  last = next;
  window.dispatchEvent(new Event(CHANGED));
};
const subscribe = (on: () => void) => {
  window.addEventListener(CHANGED, on);
  return () => window.removeEventListener(CHANGED, on);
};
export const useJoined = () => useSyncExternalStore(subscribe, () => last, () => null);

/** These gave up their place. Their pictures go along with them. */
export function noteJoined(team: string, asked: boolean, steps: readonly Step[]) {
  const moved = steps.map(({ gone, keep }) => movePictures(gone, keep));
  const picturesBack = async () => {
    for (const back of [...moved].reverse()) await (await back)();
  };
  set({ team, asked, steps, picturesBack });
}
export const forgetJoined = () => set(null);
