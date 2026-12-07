// The Ghost look's shared building blocks (components/ghost/DESIGN.md): the bracketed tag and the honesty label,
// a disclosure's summary, a segmented control, ruled rows and pips, a select field and a MOCK note. Their styles
// live in ghost.css; these components only pick the class and its data attributes. No state and no hooks, so
// server components (the evidence page) and client components share them.

import type { ComponentProps, HTMLAttributes, ReactNode } from "react";
import { cn } from "@/lib/utils";

/**
 * A tag's colour, by meaning (the colour rule): `you` orange = what the player did or MEASURED, `ghost` cyan =
 * the ghost, the fix or PREDICTED, `reference` violet, `mock` amber = MOCK, `plain` white and `soft` grey for
 * neutral words and ASSUMED, `muted` for what is quieter still, `error` red.
 */
export type Tone = "you" | "ghost" | "reference" | "mock" | "plain" | "soft" | "muted" | "error";

/**
 * A bracketed read-out, `[ SAMPLE ]`. The brackets are drawn by `.ghost-tag`, so the words stay as written. Its
 * colour comes only from `tone` (ghost.css owns it, so a `text-*` class can't recolour it).
 */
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
 * The tone an honesty label is drawn in: MEASURED orange, PREDICTED cyan, any label that says MOCK ("MOCK DATA",
 * "MOCK EXAMPLE", "SAMPLE (sensor) · MOCK") amber, FITTED and RECORDED white, anything else (ASSUMED, ESTIMATE,
 * "MEASURED (sensor)", a model's basis line) soft grey.
 */
export function honestyTone(label: string): Tone {
  if (/\bMOCK\b/.test(label)) return "mock";
  if (label === "MEASURED") return "you";
  if (label === "PREDICTED") return "ghost";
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

/**
 * A disclosure's summary (`.ghost-summary`): a quiet mono label, 44 px to tap, "+" while closed and "−" while
 * open, lit while open. Put it first inside a native `<details>`, which gives the open/close and keyboard access.
 */
export function Summary({ className, ...props }: ComponentProps<"summary">) {
  return <summary {...props} className={cn("ghost-summary", className)} />;
}

/**
 * A square segmented control (`.ghost-segments`): a labelled group of `Segment` cells that share hairlines.
 * Give it an `aria-label`. `vertical` stacks the cells.
 */
export function Segments({
  vertical = false,
  className,
  ...props
}: { vertical?: boolean; "aria-label": string } & ComponentProps<"div">) {
  return <div role="group" {...props} data-orientation={vertical ? "vertical" : undefined} className={cn("ghost-segments", className)} />;
}

/** One cell of a `Segments` control: a button that says whether it is the chosen one (white border and text). */
export function Segment({ pressed, className, ...props }: { pressed: boolean } & Omit<ComponentProps<"button">, "type" | "aria-pressed">) {
  return <button {...props} type="button" aria-pressed={pressed} className={cn("ghost-segment", className)} />;
}

/** A native select in the look (`.ghost-field`): square, hairline, mono, 44 px tall, as wide as its column. */
export function SelectField({ className, ...props }: ComponentProps<"select">) {
  return <select {...props} className={cn("ghost-field", className)} />;
}

/**
 * A stack of ruled rows (`.ghost-rows`): a hairline over each row and under the last. `as` keeps a list a list
 * (`ol`, `ul`, `dl`) for screen readers.
 */
export function Rows({
  as: As = "div",
  className,
  ...props
}: { as?: "div" | "ol" | "ul" | "dl"; children?: ReactNode } & HTMLAttributes<HTMLElement>) {
  return <As {...props} className={cn("ghost-rows flex min-w-0 flex-col", className)} />;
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

/**
 * A note that made-up data is on screen (`.ghost-mock-note`): an amber dashed box led by its honesty label, so it
 * can't be missed or read as a measurement. `label` is the label's own words ("MOCK", "MOCK EXAMPLE").
 */
export function MockNote({ label = "MOCK", className, children }: { label?: string; className?: string; children: ReactNode }) {
  return (
    <p className={cn("ghost-mock-note flex flex-wrap items-baseline gap-x-3 gap-y-1", className)}>
      <HonestyTag label={label} />
      <span className="min-w-0 flex-1 basis-64">{children}</span>
    </p>
  );
}
