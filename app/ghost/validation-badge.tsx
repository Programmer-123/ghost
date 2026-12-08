// A small note beside the court view when physics checked the PREDICTED ball against a real one
// (compare `validation`): the number predicted, the number seen, and how the real ball was found.
// Shown only when the file has a complete `validation`; the numbers are the file's, unchanged.
// Worded as a reference check, not a claim about the ball on screen, so the court view's
// "There is no real ball" lines stay true beside it.

import { Info } from "lucide-react";
import { HonestyTag } from "@/components/ghost/blocks";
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
  // Two short rows, each number with its own label: the model's number is PREDICTED, the real ball's carries the
  // method that found it ("tracked" or "hand-labelled"), in the file's own words.
  return (
    <div className="flex max-w-full flex-col gap-1.5 text-[13px] leading-snug text-(--soft)">
      <p className="flex items-start gap-2">
        <Info aria-hidden className="mt-px size-4 shrink-0 text-muted-foreground" />
        <span>Reference check against a real ball</span>
      </p>
      <dl className="flex flex-col gap-1 pl-6">
        <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5">
          <dt className="sr-only">Predicted</dt>
          <dd className="flex items-baseline gap-2.5 whitespace-nowrap">
            <span className={cn(look.value, "text-foreground")}>{predicted} m</span>
            <HonestyTag label="PREDICTED" />
          </dd>
        </div>
        <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5">
          <dt className="sr-only">Real ball, {validation.method}</dt>
          <dd className="flex items-baseline gap-2.5 whitespace-nowrap">
            <span className={cn(look.value, "text-foreground")}>{tracked} m</span>
            <HonestyTag label={validation.method} />
          </dd>
        </div>
      </dl>
    </div>
  );
}
