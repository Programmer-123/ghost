// Step 2 detail: every fault the coach found, as ruled rows with labelled cells (the number code
// measured, the threshold it crossed, severity, confidence and the fix), then what it didn't judge
// and why. The fault library decides; nothing here is computed.

import type { ReactNode } from "react";
import { RotateCcw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Tag } from "@/components/ghost/blocks";
import { cn } from "@/lib/utils";
import { YOU_COLOUR } from "./colours";
import { checkedEverything, tidyLabel, type CaptionState } from "./coach-caption";
import { fixName, formatValue, listWords, notCheckedFaults, type CoachCaption, type CoachFault } from "./compare";
import { look } from "./look";
import { ReasonList } from "./reason-list";

export function CoachDetails({ state }: { state: CaptionState }) {
  return (
    <section aria-labelledby="coach-details" className={cn(look.card, look.pad, "flex flex-col gap-4")}>
      <div className="flex flex-col gap-2">
        {/* The label sits in a span: the site's heading rule sets h3's face, and it isn't in a layer. */}
        <h3 id="coach-details">
          <span className={cn(look.label, "text-foreground")}>How the coach decided</span>
        </h3>
        {state.kind === "ready" && (
          <p className="text-[13px] leading-relaxed text-pretty text-(--soft)">
            Code measured the {state.caption.stroke || "swing"}
            {`. ${rankingSentence(state.caption)}`}
          </p>
        )}
      </div>
      {state.kind === "loading" && <p className={cn(look.label, "text-muted-foreground")}>Loading…</p>}
      {state.kind === "error" && (
        <div role="alert" className="flex flex-wrap items-center gap-3">
          <p className="text-sm text-muted-foreground">The coach&apos;s call didn&apos;t load: {state.message}</p>
          <Button variant="outline" size="sm" onClick={state.onRetry}>
            <RotateCcw data-icon="inline-start" />
            Try again
          </Button>
        </div>
      )}
      {state.kind === "ready" && (
        <>
          {state.caption.faults.length === 0 ? (
            <p className="border-t pt-3.5 text-sm text-pretty text-muted-foreground">
              {checkedEverything(state.caption)
                ? "Every measurement is inside its threshold."
                : "No fault found in what was checked: every measurement the coach could make is inside its threshold. What it couldn't check is below."}
            </p>
          ) : (
            <ol aria-label="Faults, worst first" className="ghost-rows flex flex-col">
              {state.caption.faults.map((fault, i) => (
                <FaultRow key={fault.id} fault={fault} rank={i + 1} shown={fault.fix === state.caption.ghostFix} />
              ))}
            </ol>
          )}
          {state.caption.ghostNote && <p className="text-xs leading-relaxed text-pretty text-muted-foreground">{state.caption.ghostNote}</p>}
          <NotJudgedList caption={state.caption} />
        </>
      )}
    </section>
  );
}

/**
 * One fault: its rank and name, then each number in its own labelled cell, as the coach's file gives
 * them. `shown`: the ghost shows this fault's fix.
 */
function FaultRow({ fault, rank, shown }: { fault: CoachFault; rank: number; shown: boolean }) {
  return (
    <li className="flex flex-col gap-3 py-4 lg:grid lg:grid-cols-[minmax(0,1fr)_auto] lg:items-center lg:gap-8">
      <p className="flex items-baseline gap-3">
        <span className={cn(look.value, "w-7 shrink-0 text-xs text-muted-foreground")}>#{rank}</span>
        <span className="text-[15px] leading-snug text-balance" style={{ color: YOU_COLOUR }}>
          {tidyLabel(fault.label)}
        </span>
      </p>
      <dl className="grid grid-cols-2 gap-x-6 gap-y-3 pl-10 sm:flex sm:flex-wrap sm:gap-x-8 lg:justify-end lg:pl-0">
        <Cell label="Measured">
          <span className={cn(look.value, "text-foreground")}>{formatValue(fault.value, fault.unit)}</span>
        </Cell>
        {fault.threshold !== null && (
          <Cell label="Fault past">
            <span className={look.value}>{formatValue(fault.threshold, fault.unit)}</span>
          </Cell>
        )}
        {fault.severity !== null && (
          <Cell label="Severity">
            <span className={look.value}>{fault.severity}</span>
          </Cell>
        )}
        <Cell label="Confidence">{fault.confidence}</Cell>
        <Cell label="Fix" wide>
          <span className="flex flex-wrap items-baseline gap-x-2.5 gap-y-1">
            <span>{fixName(fault.fix).toLowerCase()}</span>
            {shown && <Tag tone="ghost">the ghost shows this</Tag>}
          </span>
        </Cell>
      </dl>
    </li>
  );
}

function Cell({ label, wide = false, children }: { label: string; wide?: boolean; children: ReactNode }) {
  return (
    <div className={cn("flex min-w-0 flex-col gap-1", wide && "col-span-2")}>
      <dt className={cn(look.label, "text-[9.5px] text-muted-foreground")}>{label}</dt>
      <dd className="text-[13.5px] text-(--soft)">{children}</dd>
    </div>
  );
}

/**
 * How the list is ordered. The fault library ranks by severity (coaching priority breaks ties),
 * so the wrist-sensor wording shows only when rolled_wrist is the coach's top fault.
 */
function rankingSentence(caption: CoachCaption): string {
  return caption.fault?.id === "rolled_wrist"
    ? "A wrist-sensor fault leads; the rest are ranked worst first."
    : "The fault library ranks every number past its threshold, worst first, and the top one is the call.";
}

/**
 * Checks the coach skipped instead of judging them from a guessed joint, then every fault it
 * couldn't check (e.g. rolled_wrist without a wrist sensor), both as the coach listed them.
 * Shown, never hidden.
 */
function NotJudgedList({ caption }: { caption: CoachCaption }) {
  if (checkedEverything(caption)) return null;
  return (
    <div className="mt-2 flex flex-col">
      <ReasonList label="Not judged" items={caption.notJudged} />
      {caption.notMeasured.length > 0 && (
        <p className="flex flex-col gap-1 border-b py-3 text-[13px] leading-relaxed sm:grid sm:grid-cols-[9.5rem_minmax(0,1fr)] sm:gap-4 [&:first-child]:border-t">
          <span className={cn(look.label, "text-muted-foreground sm:pt-0.5")}>
            Not checked<span className="sr-only">:</span>
          </span>
          <span className="text-pretty">
            <span className="text-foreground">{listWords(notCheckedFaults(caption))}.</span>{" "}
            <span className="text-muted-foreground">Not checked on this swing: a measurement it needs is missing.</span>
          </span>
        </p>
      )}
    </div>
  );
}
