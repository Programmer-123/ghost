"use client";

import type { Route, Store } from "../coach/plan";

export function MatchApp({ route }: { route: Extract<Route, { to: "new-match" | "match" | "match-link" }>; /** The coach's players, for their names and details. Empty on anyone else's phone. */ store: Store; back: { href: string; label: string } }) {
  return <p>{route.to}</p>;
}
