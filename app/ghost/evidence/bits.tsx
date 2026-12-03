// Small pieces the evidence page repeats, in the Afterimage look (components/ghost/DESIGN.md): bracketed status
// and honesty tags, a read-out row (label left, mono value right, its results.json key under the label), the
// results.json path under a number, the link to the script that wrote it, a disclosure with a mono-label summary,
// a section heading, a pip row, and inline `code` from CLAIMS.md. Server components; no state.

import type { CSSProperties, ReactNode } from "react";
import { cn } from "@/lib/utils";
import { GHOST_COLOUR, REFERENCE_COLOUR, YOU_COLOUR } from "../colours";
import { look } from "../look";
import type { Status } from "./results";

export const REPO_BLOB = "https://github.com/Programmer-123/ghost/blob/main/";

/** Amber means MOCK in this look (DESIGN.md), as `text-amber-300` does elsewhere. */
const MOCK_COLOUR = "var(--color-amber-300, #fcd34d)";

/** The colour each kind of tag is drawn in. Colour means something: orange MEASURED, cyan PREDICTED, amber MOCK, red an error. */
const TONES = {
  plain: "var(--foreground)",
  soft: "var(--soft)",
  muted: "var(--muted-foreground)",
  error: "var(--destructive)",
  mock: MOCK_COLOUR,
  you: YOU_COLOUR,
  ghost: GHOST_COLOUR,
  reference: REFERENCE_COLOUR,
} as const;
export type Tone = keyof typeof TONES;

/** A bracketed read-out, `[ MEASURED ]`. The brackets are drawn by `.ghost-tag`, so the words stay as written. */
export function Tag({ children, tone = "soft", className }: { children: ReactNode; tone?: Tone; className?: string }) {
  // `.ghost-tag` sets its own colour and beats utilities (ghost.css is unlayered), so the tone goes inline.
  return (
    <span className={cn("ghost-tag", className)} style={{ color: TONES[tone] }}>
      {children}
    </span>
  );
}

/** An honesty label in its colour: MEASURED orange, PREDICTED cyan, MOCK amber, anything else (ASSUMED, FITTED, RULES baseline) plain. */
export function LabelTag({ label, className }: { label: string; className?: string }) {
  const tone: Tone = label === "MEASURED" ? "you" : label === "PREDICTED" ? "ghost" : label === "MOCK" ? "mock" : label === "FITTED" ? "plain" : "soft";
  return (
    <Tag tone={tone} className={className}>
      {label}
    </Tag>
  );
}

/** "invalid": the entry is there but not in its writer's shape, so the page can't say anything about it. */
const STATUS: Record<Status | "invalid", { text: string; tone: Tone }> = {
  "not-measured": { text: "Not measured yet", tone: "muted" },
  met: { text: "Met", tone: "plain" },
  missed: { text: "Missed", tone: "error" },
  result: { text: "Result in", tone: "soft" },
  invalid: { text: "Can't be read", tone: "error" },
};

export function StatusChip({ status, className }: { status: Status | "invalid"; className?: string }) {
  const s = STATUS[status];
  return (
    <Tag tone={s.tone} className={className}>
      {s.text}
    </Tag>
  );
}

export function Chip({ children, dashed, className }: { children: ReactNode; dashed?: boolean; className?: string }) {
  const tone: Tone = dashed ? "muted" : children === "MEASURED" ? "you" : children === "PREDICTED" ? "ghost" : children === "MOCK" ? "mock" : "soft";
  return (
    <Tag tone={tone} className={className}>
      {children}
    </Tag>
  );
}

export function MockChip() {
  return <Tag tone="mock">MOCK</Tag>;
}

/** Where a number lives in results.json, under the number. */
export function PathTag({ path, className }: { path: string; className?: string }) {
  return <code className={cn("block font-mono text-[10.5px] leading-4 tracking-[0.02em] break-all text-muted-foreground", className)}>{path}</code>;
}

/** A repo path as a link to the file on GitHub when it is in this checkout, else as plain code. */
export function ScriptLink({ path, linked }: { path: string; linked: boolean }) {
  const code = <code className="font-mono text-[11.5px] tracking-[0.02em]">{path}</code>;
  if (!linked) return <span className="inline-flex min-h-6 items-center text-(--soft)">{code}</span>;
  return (
    <a
      href={`${REPO_BLOB}${path}`}
      className="inline-flex min-h-6 items-center border-b border-(--line-strong) text-(--soft) transition-colors hover:border-foreground hover:text-foreground"
    >
      {code}
    </a>
  );
}

/** "Written by" and the files behind a section, as one quiet line. */
export function WrittenBy({ paths, linked, children }: { paths: string[]; linked: (p: string) => boolean; children?: ReactNode }) {
  if (paths.length === 0 && !children) return null;
  return (
    <p className="flex flex-wrap items-center gap-x-4 gap-y-1">
      <span className={cn(look.label, "text-muted-foreground")}>Written by</span>
      {paths.map((p) => (
        <ScriptLink key={p} path={p} linked={linked(p)} />
      ))}
      {children}
    </p>
  );
}

/** Text from CLAIMS.md or a script's own words, with `backtick` spans shown as code. */
export function Prose({ text }: { text: string }) {
  const parts = text.split(/(`[^`]+`)/g);
  return (
    <>
      {parts.map((p, i) =>
        p.startsWith("`") && p.endsWith("`") && p.length > 2 ? (
          <code key={i} className="font-mono text-[0.88em] text-foreground">
            {p.slice(1, -1)}
          </code>
        ) : (
          p
        ),
      )}
    </>
  );
}

/**
 * A labelled figure as a read-out row: the label left, the value right in mono, its key in results.json under the
 * label, any detail under both. The DOM keeps the order label, value, detail, key (a screen reader, and the
 * section tests, read the label straight into its value); the grid only places the key under the label. `wide`:
 * the value is a sentence, so it goes under the label instead of beside it.
 */
export function Figure({
  label,
  value,
  path,
  detail,
  className,
  wide,
}: {
  label: string;
  value: ReactNode;
  path: string;
  detail?: ReactNode;
  className?: string;
  wide?: boolean;
}) {
  return (
    <div
      className={cn(
        "grid min-w-0 gap-x-6 gap-y-1 border-t py-3",
        wide ? "grid-cols-1" : "grid-cols-[minmax(0,1fr)_minmax(0,auto)] items-baseline",
        className,
      )}
    >
      <p className="row-start-1 text-[13.5px] leading-5 text-(--soft)">{label}</p>
      <p
        className={cn(
          "min-w-0 text-foreground [overflow-wrap:anywhere]",
          wide
            ? "row-start-2 text-[15px] leading-relaxed text-pretty"
            : "col-start-2 row-span-2 row-start-1 text-right font-mono text-[15px] leading-5 tabular-nums",
        )}
      >
        {value}
      </p>
      {detail && (
        <p className={cn("col-span-full text-xs leading-relaxed text-pretty text-muted-foreground", wide ? "row-start-3" : "row-start-3")}>{detail}</p>
      )}
      <PathTag path={path} className={wide ? "row-start-4" : "col-start-1 row-start-2"} />
    </div>
  );
}

/** A stack of read-out rows: hairline between each, and under the last. */
export function Rows({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={cn("flex min-w-0 flex-col [&>*:last-child]:border-b", className)}>{children}</div>;
}

/**
 * A disclosure whose summary is a mono label: the full wording sits inside. A 44 px summary, a +/− mark that
 * changes with the state, and the browser's own open/close behaviour and keyboard access.
 */
export function Disclosure({
  summary,
  children,
  open,
  className,
  bodyClassName,
}: {
  summary: ReactNode;
  children: ReactNode;
  open?: boolean;
  className?: string;
  bodyClassName?: string;
}) {
  return (
    <details open={open} className={cn("group/disc border-t", className)}>
      <summary
        className={cn(
          look.label,
          "flex min-h-11 w-full cursor-pointer list-none items-center gap-3 text-muted-foreground transition-colors select-none hover:text-foreground group-open/disc:text-foreground [&::-webkit-details-marker]:hidden",
        )}
      >
        <span aria-hidden className="w-2.5 shrink-0 text-center text-[13px] leading-none">
          <span className="group-open/disc:hidden">+</span>
          <span className="hidden group-open/disc:inline">−</span>
        </span>
        <span className="min-w-0">{summary}</span>
      </summary>
      <div className={cn("flex min-w-0 flex-col gap-3 pb-5 pl-[22px] text-sm leading-relaxed text-(--soft)", bodyClassName)}>{children}</div>
    </details>
  );
}

/** A section's heading: its mono label, its status tags, a thin title and the one line that says what was checked. */
export function SectionHead({
  id,
  eyebrow,
  title,
  tags,
  checked,
  level = 2,
}: {
  id: string;
  eyebrow: ReactNode;
  title: ReactNode;
  tags?: ReactNode;
  checked?: ReactNode;
  level?: 2 | 3;
}) {
  const H = level === 2 ? "h2" : "h3";
  return (
    <header className="flex flex-col gap-3">
      <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-2">
        <p className={cn(look.label, "text-muted-foreground")}>{eyebrow}</p>
        {tags && <div className="flex flex-wrap items-center gap-x-3 gap-y-1">{tags}</div>}
      </div>
      <H
        id={id}
        className={cn(
          "ghost-swing-display text-balance",
          level === 2 ? "text-[32px] leading-[1.04] sm:text-[40px]" : "text-[24px] leading-[1.1] sm:text-[28px]",
        )}
      >
        {title}
      </H>
      {checked && <p className="max-w-3xl text-[15px] leading-relaxed text-pretty text-(--soft)">{checked}</p>}
    </header>
  );
}

/** A small mono heading over a group of rows, in the foreground. */
export function GroupLabel({ children, className }: { children: ReactNode; className?: string }) {
  return <p className={cn(look.label, "text-foreground", className)}>{children}</p>;
}

/** The big thin "Not measured yet" a section shows until its script has written it. */
export function NotYet({ className, children = "Not measured yet" }: { className?: string; children?: ReactNode }) {
  return <p className={cn("ghost-swing-display text-[40px] leading-[1.02] text-(--soft) sm:text-[52px]", className)}>{children}</p>;
}

/** A note that must be read with the numbers (MOCK, another results file, a check that failed): visible, never folded. */
export function Note({ children, tone = "plain", className }: { children: ReactNode; tone?: "plain" | "mock" | "error"; className?: string }) {
  const edge = tone === "mock" ? MOCK_COLOUR : tone === "error" ? "var(--destructive)" : "var(--line-strong)";
  return (
    <p role="note" className={cn("border-l py-1 pl-4 text-sm leading-relaxed text-pretty text-(--soft)", className)} style={{ borderLeftColor: edge } as CSSProperties}>
      {children}
    </p>
  );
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
    <span aria-hidden className={cn("flex flex-wrap gap-[3px]", className)}>
      {cells.map((c, i) => (
        <span
          key={i}
          className={cn(
            "size-[9px] shrink-0 border",
            c === "lit" && "border-foreground bg-foreground",
            c === "hollow" && "border-foreground/70",
            c === "dim" && "border-(--line-strong) opacity-60",
          )}
        />
      ))}
    </span>
  );
}

/** The raw entry as the file holds it, behind a disclosure. */
export function Raw({ path, value, className }: { path: string; value: unknown; className?: string }) {
  return (
    <Disclosure
      className={className}
      summary={
        <>
          Raw entry: <code className="ml-1 font-mono tracking-[0.02em] normal-case">{path}</code>
        </>
      }
    >
      <pre tabIndex={0} className="max-h-96 overflow-auto border p-3 font-mono text-[11px] leading-relaxed whitespace-pre-wrap break-all text-(--soft)">
        {JSON.stringify(value, null, 1)}
      </pre>
    </Disclosure>
  );
}

/** A number the page shows exactly as the file holds it. */
export function written(value: number): string {
  return String(value);
}
