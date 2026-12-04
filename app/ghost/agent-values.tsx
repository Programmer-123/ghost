"use client";

// How the coach agent's numbers and cue look, shared by the coach panel, the watch-both panel and the
// evidence pages: MEASURED numbers orange, PREDICTED cyan, anything else white, each a mono read-out with its
// honesty label beside it (`HonestyTag`, components/ghost/blocks.tsx). The cue is the coach's own words: the
// serif italic face, cyan because it is the fix.

import { HonestyTag } from "@/components/ghost/blocks";
import { cn } from "@/lib/utils";
import { formatQuantity, type Quantity } from "./agent-events";
import { GHOST_COLOUR, YOU_COLOUR } from "./colours";
import { look } from "./look";

/** A number's own colour: orange when MEASURED, cyan when PREDICTED. Its label carries MOCK and ASSUMED. */
const NUMBER_COLOUR: Record<string, string> = { MEASURED: YOU_COLOUR, PREDICTED: GHOST_COLOUR };

export function Value({ value }: { value: Quantity | null }) {
  if (!value) return <span className="text-muted-foreground">not measured</span>;
  const colour = NUMBER_COLOUR[value.label];
  return (
    <span className="inline-flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
      <span className={cn(look.value, "text-foreground")} style={colour ? { color: colour } : undefined}>
        {formatQuantity(value)}
      </span>
      <HonestyTag label={value.label} />
    </span>
  );
}

/**
 * The coach's one spoken cue, in the coach's own face. "large" where it is the call (the turn, a
 * watch-both look); "compact" beside the front wall, where it repeats the latest cue as a caption.
 */
export function CueCard({ cue, size = "large" }: { cue: string; size?: "large" | "compact" }) {
  const large = size === "large";
  return (
    <figure className={cn("flex flex-col border-t", large ? "gap-2.5 pt-4" : "gap-1.5 pt-3")}>
      <figcaption className={look.label} style={{ color: GHOST_COLOUR }}>
        Spoken cue
      </figcaption>
      <blockquote
        className={cn(
          "ghost-voice text-balance",
          large ? "text-[28px] leading-[1.08] sm:text-[34px]" : "text-[19px] leading-[1.2]",
        )}
        style={{ color: GHOST_COLOUR }}
      >
        “{cue}”
      </blockquote>
    </figure>
  );
}
