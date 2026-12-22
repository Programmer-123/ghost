"use client";

import { storedHook } from "../ghost/target/on-court";
import { MATCHES_KEY, parseMatches } from "./match";

/** Every match on this phone: a coach's players', or the one somebody was asked to tap in. */
export const useMatches = storedHook(MATCHES_KEY, parseMatches);
