// Fix picker: which coaching fix the ghost shows. One square toggle per fix physics can make, its
// size as a mono read-out under its name. "Coach's pick" = the fix the coach starts the ghost on;
// "Coach flagged" = another fault the coach found. The rest are real ghost edits at a fixed demo
// size. A fix physics can't apply to this swing stays visible (and focusable) with its reason.

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { GHOST_COLOUR } from "./colours";
import { fixName, formatValue, type CoachFault } from "./compare";
import { look } from "./look";
import type { FixOption } from "./sources";

/** "Not available: the wrist already…" -> "the wrist already…" (the list says it's unavailable). */
function reasonText(reason: string): string {
  const text = reason.replace(/^not available:\s*/i, "");
  return text.charAt(0).toUpperCase() + text.slice(1);
}

export function FixPicker({
  fixes,
  selected,
  loading,
  faults,
  coachPick,
  coached,
  onSelect,
}: {
  fixes: FixOption[];
  selected: string | null;
  /** The selected fix's ghost is still being fetched or computed. */
  loading: boolean;
  /** Faults the coach found, worst first. */
  faults: CoachFault[];
  /** The fix the coach starts the ghost on. */
  coachPick: string | null;
  /** False when the coach's call couldn't be loaded. */
  coached: boolean;
  onSelect: (fixId: string) => void;
}) {
  const unavailable = fixes.filter((f) => f.unavailable !== null);
  return (
    <div className="flex flex-col gap-3">
      <div role="group" aria-labelledby="fix-picker-label" className="flex flex-col gap-3">
        <div className="flex flex-col gap-1 sm:flex-row sm:flex-wrap sm:items-baseline sm:justify-between sm:gap-x-6">
          <p id="fix-picker-label" className={cn(look.label, "text-foreground")}>
            Ghost shows the fix
          </p>
          <p className="text-xs text-muted-foreground">
            {coached
              ? "Fixes the coach didn't flag are real ghost edits at a small demo size, for comparison."
              : "Without the coach's call, every fix uses a small fixed demo size."}
          </p>
        </div>
        <div className="grid gap-2 sm:grid-cols-[repeat(auto-fit,minmax(10.5rem,1fr))]">
          {fixes.map((fix) => {
            const on = fix.id === selected;
            const off = fix.unavailable !== null;
            const flagged = fix.id !== coachPick && faults.some((f) => f.fix === fix.id);
            return (
              <Button
                key={fix.id}
                variant="outline"
                aria-pressed={on}
                aria-busy={on && loading}
                aria-describedby={off ? `fix-why-${fix.id}` : undefined}
                disabled={off}
                focusableWhenDisabled
                onClick={() => onSelect(fix.id)}
                className="h-auto min-w-0 flex-row flex-wrap items-center justify-between gap-x-3 gap-y-1 px-3.5 py-2.5 text-left whitespace-normal sm:flex-col sm:flex-nowrap sm:items-stretch sm:justify-start sm:gap-1.5 sm:py-3"
              >
                <span className="flex items-start gap-2.5">
                  {/* A square marker: filled cyan on the fix the ghost shows, pulsing while it's made. */}
                  <span
                    aria-hidden
                    className={cn(
                      "mt-[3px] size-[7px] shrink-0 border",
                      on ? "border-transparent" : "border-current opacity-60",
                      on && loading && "motion-safe:animate-pulse",
                    )}
                    style={on ? { backgroundColor: GHOST_COLOUR } : undefined}
                  />
                  <span className={cn("min-w-0 leading-snug", off && "line-through decoration-muted-foreground/60")}>
                    {fixName(fix.id)}
                  </span>
                </span>
                <span className="ml-auto flex min-h-4 flex-wrap items-baseline justify-end gap-x-2 gap-y-1 sm:ml-0 sm:justify-start sm:pl-[17px]">
                  {!off && (
                    <span className={cn(look.value, "text-[12px] tracking-normal normal-case", on ? "text-foreground" : "text-muted-foreground")}>
                      {formatValue(fix.amount, fix.unit)}
                    </span>
                  )}
                  {fix.id === coachPick && (
                    <Badge variant="secondary" className={on ? "text-foreground" : undefined}>
                      Coach&apos;s pick
                    </Badge>
                  )}
                  {flagged && <Badge variant="secondary">Coach flagged</Badge>}
                  {off && (
                    <Badge variant="outline" className="text-muted-foreground">
                      Unavailable
                    </Badge>
                  )}
                </span>
              </Button>
            );
          })}
        </div>
      </div>
      {unavailable.length > 0 && (
        <ul className="flex flex-col gap-1 text-xs leading-relaxed text-pretty text-muted-foreground">
          {unavailable.map((f) => (
            <li key={f.id} id={`fix-why-${f.id}`}>
              <span className="text-(--soft)">{fixName(f.id)} isn&apos;t available here.</span> {reasonText(f.unavailable ?? "")}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
