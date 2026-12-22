"use client";

// The session book as React sees it, kept in this browser.

import { useEffect } from "react";
import { storedHook } from "../ghost/target/on-court";
import { BOOK_KEY, parseBook } from "./book";

export const useBook = storedHook(BOOK_KEY, parseBook);

/**
 * Reads what is stored again whenever this tab comes back to the front. A phone's camera opens each scanned count in a
 * tab of its own, and a tab left behind may have been asleep when the count was saved. Without this, the next tap in the
 * sleeping one would save its old list over the new count.
 */
export function useFresh() {
  useEffect(() => {
    const again = () => document.visibilityState === "visible" && window.dispatchEvent(new Event("storage"));
    document.addEventListener("visibilitychange", again);
    window.addEventListener("pageshow", again);
    window.addEventListener("focus", again);
    return () => {
      document.removeEventListener("visibilitychange", again);
      window.removeEventListener("pageshow", again);
      window.removeEventListener("focus", again);
    };
  }, []);
}
