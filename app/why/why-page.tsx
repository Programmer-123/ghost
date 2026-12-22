"use client";

import type { Plan } from "../coach/plan";

export function WhyScreen({ plan }: { /** Whose set it is. Missing when it was opened by itself. */ plan?: Plan; back: { href: string; label: string } }) {
  return <h1>{plan?.player}</h1>;
}
