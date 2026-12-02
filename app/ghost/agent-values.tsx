"use client";

// How the coach agent's numbers and cue look, shared by the coach panel and the watch-both panel:
// MEASURED numbers orange, PREDICTED cyan, MOCK grey and dashed, ASSUMED plain, each with its label.

import { cn } from "@/lib/utils";
import { formatQuantity, type Quantity } from "./agent-events";
import { GHOST_COLOUR, YOU_COLOUR } from "./colours";
import { look } from "./look";

const LABEL_STYLE: Record<string, { color?: string; className: string }> = {
  MEASURED: { color: YOU_COLOUR, className: "" },
  PREDICTED: { color: GHOST_COLOUR, className: "" },
  MOCK: { className: "text-muted-foreground border-dashed" },
  ASSUMED: { className: "text-muted-foreground" },
};

export function LabelTag({ label }: { label: string }) {
  const style = LABEL_STYLE[label] ?? LABEL_STYLE.ASSUMED;
  return (
    <span
      className={cn("rounded-full border px-1.5 py-px font-mono text-[10px] font-bold tracking-wider", style.className)}
      style={style.color ? { color: style.color, borderColor: `${style.color}66` } : undefined}
    >
      {label}
    </span>
  );
}

export function Value({ value }: { value: Quantity | null }) {
  if (!value) return <span className="text-muted-foreground">not measured</span>;
  const style = LABEL_STYLE[value.label];
  return (
    <span className="inline-flex items-center gap-1.5">
      <span className={cn(look.value, "font-semibold")} style={style?.color ? { color: style.color } : undefined}>
        {formatQuantity(value)}
      </span>
      <LabelTag label={value.label} />
    </span>
  );
}

export function CueCard({ cue }: { cue: string }) {
  return (
    <div className="rounded-2xl border px-4 py-3" style={{ borderColor: `${GHOST_COLOUR}80`, background: `${GHOST_COLOUR}14` }}>
      <p className={look.label} style={{ color: GHOST_COLOUR }}>Spoken cue</p>
      <p className="ghost-swing-title mt-1 text-lg leading-snug text-balance">{cue}</p>
    </div>
  );
}
