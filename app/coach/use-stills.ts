"use client";

// The kept swing pictures as React sees them: read from this browser's database when a screen opens, and a picture
// made from them, ready to send, whenever something it shows changes.

import { useEffect, useRef, useState, type Dispatch, type SetStateAction } from "react";
import { getStill, putStill, type Slot, type Still } from "./stills";

type Kept = Still | null | undefined;
/** One kept picture: undefined while it is being read, null when there isn't one. */
export function useStill(id: string, slot: Slot): [Kept, Dispatch<SetStateAction<Kept>>] {
  const [still, setStill] = useState<Kept>(undefined);
  useEffect(() => {
    let here = true;
    getStill(id, slot).then((s) => here && setStill(s));
    return () => {
      here = false;
    };
  }, [id, slot]);
  return [still, setStill];
}

/** Keeps a picture as it is changed, once the finger has rested or the screen is left, so a phone that reloads the
 *  page loses nothing. */
export function useKeptAs(id: string, slot: Slot, still: Kept) {
  const owed = useRef<(() => void) | null>(null);
  useEffect(() => {
    if (!still) return;
    const keep = () => {
      owed.current = null;
      void putStill(id, slot, still);
    };
    owed.current = keep;
    const timer = window.setTimeout(keep, 300);
    return () => window.clearTimeout(timer);
  }, [id, slot, still]);
  useEffect(() => {
    if (still === null) owed.current = null; // dropped on purpose
  }, [still]);
  useEffect(() => () => owed.current?.(), []);
}

/** A picture drawn from what is on the screen, made ahead of time: a phone only opens its share sheet straight from a tap. */
export function usePicture(make: () => Promise<File | null>): File | null {
  const [made, setMade] = useState<{ make: unknown; file: File | null } | null>(null);
  useEffect(() => {
    let here = true;
    make().then((file) => here && setMade({ make, file }), () => {});
    return () => {
      here = false;
    };
  }, [make]);
  return made?.make === make ? made.file : null;
}

