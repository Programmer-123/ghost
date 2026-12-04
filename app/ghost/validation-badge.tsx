// A small note beside the court view when physics checked the PREDICTED ball against a real one
// (compare `validation`): the number predicted, the number seen, and how the real ball was found.
// Shown only when the file has a complete `validation`; the numbers are the file's, unchanged.
// Worded as a reference check, not a claim about the ball on screen, so the court view's
// "There is no real ball" lines stay true beside it.

import { Info } from "lucide-react";
import { cn } from "@/lib/utils";
import type { BallValidation } from "./compare";
import { look } from "./look";

/** Decimal places a number has as written ("1.92" -> 2, "1.9" -> 1). */
function decimals(value: number): number {
  return String(value).split(".")[1]?.length ?? 0;
}

/**
 * Both numbers with the same decimal places, padding zeros only (1.92 and 1.9 -> "1.92", "1.90"),
 * so the pair reads evenly without rounding either one.
 */
function evenly(a: number, b: number): [string, string] {
  const places = Math.max(decimals(a), decimals(b));
  return [a.toFixed(places), b.toFixed(places)];
}

export function ValidationBadge({ validation }: { validation: BallValidation }) {
  const [predicted, tracked] = evenly(validation.predicted, validation.tracked);
  return (
    <div className="flex max-w-full flex-col gap-1.5 text-[13px] leading-snug text-(--soft)">
      <p className="flex items-start gap-2">
        <Info aria-hidden className="mt-px size-4 shrink-0 text-muted-foreground" />
        <span>
          Reference check against a real ball: <span className={look.value}>{predicted} m</span> predicted,{" "}
          <span className={look.value}>{tracked} m</span> tracked
        </span>
      </p>
      <p className={cn(look.label, "pl-6 text-muted-foreground")}>Method: {validation.method}</p>
    </div>
  );
}
