// Small pieces shared by the "Measured on court" section (on-court-panel.tsx, front-wall.tsx,
// three-clock-strip.tsx, what-if-panel.tsx) in the Ghost look: an honesty label as a bracketed read-out,
// and the class strings for its fields and disclosures. Display only.

import { useEffect, useRef, useState, type CSSProperties, type RefObject } from "react";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import { GHOST_COLOUR, YOU_COLOUR } from "./colours";
import { look } from "./look";

/**
 * An honesty label as a bracketed read-out: [ MEASURED ] orange, [ PREDICTED ] cyan, [ MOCK ] amber, anything
 * else (ASSUMED, a basis line) in the soft grey. The words are the label's own; `wrap` lets a long one break.
 */
export function HonestyTag({ label, className, wrap = false }: { label: string; className?: string; wrap?: boolean }) {
  const colour = label === "MEASURED" ? YOU_COLOUR : label === "PREDICTED" ? GHOST_COLOUR : null;
  const style: CSSProperties = { ...(colour ? { color: colour } : {}), ...(wrap ? { whiteSpace: "normal" } : {}) };
  return (
    <Badge
      variant="outline"
      className={cn(colour ? null : /^MOCK\b/.test(label) ? "text-amber-300" : "text-(--soft)", className)}
      style={style}
    >
      {label}
    </Badge>
  );
}

/** A native select in the look: square, hairline, mono (ghost.css sets the face and the border colour), 44 px tall. */
export const fieldClass = "h-11 w-full min-w-0 border bg-transparent px-3 text-foreground disabled:opacity-60";

/** A disclosure's summary: a mono label, 44 px tall to tap. */
export const summaryClass = cn(look.label, "w-fit cursor-pointer py-3.5 text-muted-foreground hover:text-foreground");

/** The element's width in CSS pixels, so a drawing can be made in true pixels (crisp hairlines, marks a few px across). */
export function useWidth<T extends HTMLElement>(): [RefObject<T | null>, number] {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.round(entry.contentRect.width)));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return [ref, width];
}

/** A MOCK note: amber, dashed, so it can't be missed or read as a measurement. */
export const mockNoteClass = "border border-dashed border-amber-300/40 px-4 py-3 text-[13px] leading-relaxed text-pretty text-(--soft)";
