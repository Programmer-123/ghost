"use client";

// Shares the coach panel's latest PREDICTED wall point with the "Measured on court" section, so the
// ghost's cyan ring sits on the same front wall as the player's MEASURED hits. The coach panel
// publishes (usePublishPrediction); the section reads (useSharedPrediction). Outside the provider
// both do nothing, so either panel still works on its own. The coach's latest chosen fix is shared the
// same way (usePublishFixChoice, useSharedFixChoice), for the "What if" slider's starting point.

import { createContext, useContext, useEffect, useState, type Dispatch, type ReactNode, type SetStateAction } from "react";
import type { SharedPrediction } from "./wall-clocks";
import type { FixChoice } from "./what-if";

/** The coach panel's latest chosen fix (what-if.ts latestFixChoice) and the session its run worked on. */
export type SharedFixChoice = { choice: FixChoice; session: string | null; recorded: boolean };

const ValueContext = createContext<SharedPrediction | null>(null);
const SetContext = createContext<Dispatch<SetStateAction<SharedPrediction | null>> | null>(null);
const ChoiceContext = createContext<SharedFixChoice | null>(null);
const SetChoiceContext = createContext<Dispatch<SetStateAction<SharedFixChoice | null>> | null>(null);

export function CoachPredictionProvider({ children }: { children: ReactNode }) {
  const [value, setValue] = useState<SharedPrediction | null>(null);
  const [choice, setChoice] = useState<SharedFixChoice | null>(null);
  return (
    <SetContext.Provider value={setValue}>
      <SetChoiceContext.Provider value={setChoice}>
        <ChoiceContext.Provider value={choice}>
          <ValueContext.Provider value={value}>{children}</ValueContext.Provider>
        </ChoiceContext.Provider>
      </SetChoiceContext.Provider>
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

/** Publish the coach panel's latest chosen fix (null clears it). Republished only when it changes. */
export function usePublishFixChoice(value: SharedFixChoice | null) {
  const set = useContext(SetChoiceContext);
  const key = value === null ? "" : JSON.stringify(value);
  useEffect(() => {
    if (!set) return;
    set(key ? (JSON.parse(key) as SharedFixChoice) : null);
    return () => set(null);
  }, [key, set]);
}

export function useSharedFixChoice(): SharedFixChoice | null {
  return useContext(ChoiceContext);
}
