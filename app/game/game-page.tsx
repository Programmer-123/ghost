"use client";

import type { Store } from "../coach/plan";

export function GameScreen({ name }: { name: string; store: Store; now: number; back: { href: string; label: string } }) {
  return <h1>{name}</h1>;
}
