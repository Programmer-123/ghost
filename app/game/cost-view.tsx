"use client";

import type { Match } from "./match";

/** Where the points went, for one match or several of the same player's. */
export function WherePointsGo({ matches }: { matches: readonly Match[] }) {
  return <p>{matches.length}</p>;
}
