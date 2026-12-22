"use client";

// The kept swing pictures as React sees them: read from this browser's database when a screen opens, and a picture
// made from them, ready to send, whenever something it shows changes.

import { useEffect, useRef, useState, type Dispatch, type SetStateAction } from "react";
import { SENT } from "../keep/client";
import { getStill, putStill, stillName, type Slot, type Still } from "./stills";

type Kept = Still | null | undefined;
/** One kept picture: undefined while it is being read, null when there isn't one. */
export function useStill(id: string, slot: Slot): [Kept, Dispatch<SetStateAction<Kept>>] {
  const [still, setStill] = useState<Kept>(undefined);
  useEffect(() => {
    let here = true;
    const read = () => void getStill(id, slot).then((s) => here && setStill(s));
    read();
    // The one on the coach's other phone, when it gets here while this is open.
    const sent = (e: Event) => void ((e as CustomEvent<string>).detail === stillName(id, slot) && read());
    window.addEventListener(SENT, sent);
    return () => {
      here = false;
      window.removeEventListener(SENT, sent);
    };
  }, [id, slot]);
  return [still, setStill];
}

/** Keeps a picture as it is changed: each change straight away or, while one is still being saved, the newest as soon as
 *  that is done. So a phone that reloads or closes the page loses nothing. */
export function useKeptAs(id: string, slot: Slot, still: Kept) {
  const owed = useRef<(() => Promise<unknown>) | null>(null);
  const saving = useRef(false);
  useEffect(() => {
    if (still === null) owed.current = null; // dropped on purpose
    if (!still) return;
    owed.current = () => {
      owed.current = null;
      return putStill(id, slot, still);
    };
    const save = async () => {
      if (saving.current) return;
      saving.current = true;
      while (owed.current) await owed.current();
      saving.current = false;
    };
    void save();
  }, [id, slot, still]);
  useEffect(() => {
    const flush = () => void owed.current?.();
    // The last thing a phone tells a page before it may be closed for good.
    document.addEventListener("visibilitychange", flush);
    window.addEventListener("pagehide", flush);
    return () => {
      document.removeEventListener("visibilitychange", flush);
      window.removeEventListener("pagehide", flush);
      flush();
    };
  }, []);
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

