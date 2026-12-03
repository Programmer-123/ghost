"use client";

// Shares the coach panel's latest PREDICTED wall point with the "Measured on court" section, so the
// ghost's cyan ring sits on the same front wall as the player's MEASURED hits. The coach panel
// publishes (usePublishPrediction); the section reads (useSharedPrediction). Outside the provider
// both do nothing, so either panel still works on its own.

import { createContext, useContext, useEffect, useState, type Dispatch, type ReactNode, type SetStateAction } from "react";
import type { SharedPrediction } from "./wall-clocks";

const ValueContext = createContext<SharedPrediction | null>(null);
const SetContext = createContext<Dispatch<SetStateAction<SharedPrediction | null>> | null>(null);

export function CoachPredictionProvider({ children }: { children: ReactNode }) {
  const [value, setValue] = useState<SharedPrediction | null>(null);
  return (
    <SetContext.Provider value={setValue}>
      <ValueContext.Provider value={value}>{children}</ValueContext.Provider>
    </SetContext.Provider>
  );
}

/** Publish the coach panel's latest prediction (null clears it). Republished only when it changes. */
export function usePublishPrediction(value: SharedPrediction | null) {
  const set = useContext(SetContext);
  const key = value === null ? "" : JSON.stringify(value);
  useEffect(() => {
    if (!set) return;
    set(key ? (JSON.parse(key) as SharedPrediction) : null);
    return () => set(null);
  }, [key, set]);
}

export function useSharedPrediction(): SharedPrediction | null {
  return useContext(ValueContext);
}
