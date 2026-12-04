// The Ghost look's shared building blocks (components/ghost/DESIGN.md): the bracketed tag, the honesty label,
// ruled rows and pips. Their styles live in ghost.css; these components only pick the class and its data
// attributes. No state and no hooks, so server components (the evidence page) and client components share them.

import type { ComponentProps, ReactNode } from "react";
import { cn } from "@/lib/utils";

/**
 * A tag's colour, by meaning (the colour rule): `you` orange = what the player did or MEASURED, `ghost` cyan =
 * the ghost, the fix or PREDICTED, `reference` violet, `mock` amber = MOCK, `plain` white and `soft` grey for
 * neutral words and ASSUMED, `muted` for what is quieter still, `error` red.
 */
export type Tone = "you" | "ghost" | "reference" | "mock" | "plain" | "soft" | "muted" | "error";

/** A bracketed read-out, `[ SAMPLE ]`. The brackets are drawn by `.ghost-tag`, so the words stay as written. */
export function Tag({
  tone = "soft",
  wrap = false,
  className,
  children,
  ...props
}: { tone?: Tone; wrap?: boolean } & ComponentProps<"span">) {
  return (
    <span {...props} className={cn("ghost-tag", className)} data-tone={tone === "soft" ? undefined : tone} data-wrap={wrap || undefined}>
      {children}
    </span>
  );
}

/**
 * The tone an honesty label is drawn in: MEASURED orange, PREDICTED cyan, MOCK (and "MOCK DATA", "MOCK (sensor)")
 * amber, FITTED and RECORDED white, anything else (ASSUMED, ESTIMATE, a model's basis line) soft grey.
 */
export function honestyTone(label: string): Tone {
  if (label === "MEASURED") return "you";
  if (label === "PREDICTED") return "ghost";
  if (/^MOCK\b/.test(label)) return "mock";
  if (label === "FITTED" || label === "RECORDED") return "plain";
  return "soft";
}

/**
 * An honesty label as a bracketed read-out in its colour (`honestyTone`). The words are the label's own; `wrap`
 * lets a long one break. Never drop, shorten or move it away from the number it labels.
 */
export function HonestyTag({ label, className, wrap = false }: { label: string; className?: string; wrap?: boolean }) {
  return (
    <Tag tone={honestyTone(label)} wrap={wrap} className={className}>
      {label}
    </Tag>
  );
}

/** A stack of ruled rows: a hairline over each row and under the last (`.ghost-rows`). */
export function Rows({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={cn("ghost-rows flex min-w-0 flex-col", className)}>{children}</div>;
}

/**
 * A count as square pips: lit for a right answer, hollow for a miss, dim for one not run yet. Display only and
 * hidden from screen readers: the same numbers are always written beside it.
 */
export function Pips({ lit, hollow = 0, dim = 0, className }: { lit: number; hollow?: number; dim?: number; className?: string }) {
  const cells = [
    ...Array.from({ length: Math.max(0, lit) }, () => "lit" as const),
    ...Array.from({ length: Math.max(0, hollow) }, () => "hollow" as const),
    ...Array.from({ length: Math.max(0, dim) }, () => "dim" as const),
  ];
  if (cells.length === 0) return null;
  return (
    <span aria-hidden className={cn("ghost-pips", className)}>
      {cells.map((state, i) => (
        <span key={i} className="ghost-pip" data-state={state} />
      ))}
    </span>
  );
}
