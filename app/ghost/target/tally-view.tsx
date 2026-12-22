"use client";

// The hand count on the on-court screen: two big buttons a partner can hit without looking hard, the count so far,
// and, when the set is full, its hit rate next to the last set at the same target. Orange is what the player did.
// Every number here is COUNTED BY HAND, never measured, and says so.

import { RotateCcw, Undo2 } from "lucide-react";
import { Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { YOU_COLOUR } from "../colours";
import { CHANGE_WORDS, changeOf, inOf, percent, type Round } from "./tally";

/** In and Out, and how far through the set they are. */
export function TallyBar({ round, goal, question, how = "Your partner taps", onMark, onUndo, onStop }: { round?: Round; goal: number; question: string; /** Who taps, or how. */ how?: string; onMark: (hit: boolean) => void; onUndo: () => void; onStop: () => void }) {
  const n = round?.marks.length ?? 0;
  return (
    <div className="flex w-full shrink-0 flex-col gap-2.5 [touch-action:manipulation]">
      {/* Here from the start and read out whole, or a screen reader misses the first ball and then says bare numbers. */}
      <p aria-live="polite" aria-atomic="true" className="sr-only">
        {round && `${inOf(round)} in, ${n} of ${goal}`}
      </p>
      <div className="flex min-h-11 flex-wrap items-center justify-between gap-x-3">
        {round ? (
          <>
            <p className={cn(mono.value, "text-[15px]")}>
              <span style={{ color: YOU_COLOUR }}>{inOf(round)} in</span> · {n} of {goal}
            </p>
            {/* As bright as a word gets: this row is read on court, in daylight, at arm's length. */}
            <div className="-mr-2.5 flex">
              <Button variant="ghost" onClick={onUndo} className="px-2.5! text-[12px]! text-foreground!">
                <Undo2 aria-hidden /> Undo
              </Button>
              <Button variant="ghost" onClick={onStop} className="px-2.5! text-[12px]! text-foreground!">
                Finish
              </Button>
            </div>
          </>
        ) : (
          <p className="text-[15px] leading-snug">
            {question} <span className="text-(--soft)">
              {how}, {goal} balls.
            </span>
          </p>
        )}
      </div>
      <div className="grid grid-cols-2 gap-3">
        <Button onClick={() => onMark(true)} className="h-[clamp(72px,13svh,112px)] text-[22px]!">
          In
        </Button>
        <Button variant="outline" onClick={() => onMark(false)} className="h-[clamp(72px,13svh,112px)] text-[22px]! text-foreground!">
          Out
        </Button>
      </div>
    </div>
  );
}

/** One set's hit rate, big, with a square for each ball. */
function Rate({ round, label, now = false }: { round: Round; label: string; now?: boolean }) {
  return (
    <div className="flex min-w-0 flex-1 flex-col gap-2">
      <span className={cn(mono.label, "text-muted-foreground")}>{label}</span>
      <span className="ghost-swing-display text-[clamp(52px,15vmin,120px)] leading-none" style={{ color: now ? YOU_COLOUR : undefined, opacity: now ? 1 : 0.65 }}>
        {percent(round)}%
      </span>
      <span className={cn(mono.value, "text-[15px] text-(--soft)")}>
        {inOf(round)} of {round.marks.length} in
      </span>
      <div aria-hidden className="grid max-w-64 grid-cols-10 gap-1 [@media(max-height:480px)]:hidden">
        {[...round.marks].map((m, i) => (
          <span key={i} className="aspect-square border" style={{ borderColor: YOU_COLOUR, background: m === "i" ? YOU_COLOUR : "none", opacity: (m === "i" ? 1 : 0.45) * (now ? 1 : 0.6) }} />
        ))}
      </div>
    </div>
  );
}

/** The end of a set. */
export function TallyResult({ round, last, onAgain, onUndo }: { round: Round; last?: Round; onAgain: () => void; onUndo: () => void }) {
  return (
    <div role="status" className="flex h-full w-full flex-col justify-between gap-4">
      <div className="flex flex-col gap-5">
        <div className="flex gap-6">
          <Rate round={round} label="This set" now />
          {last && <Rate round={last} label={`Last set, ${dayOf(last.at)}`} />}
        </div>
        <p className="max-w-prose text-[17px] leading-relaxed">{CHANGE_WORDS[changeOf(round, last)]}</p>
        <Tag>COUNTED BY HAND</Tag>
      </div>
      <div className="flex flex-col gap-2">
        <Button onClick={onAgain} className="h-14 w-full text-[13px]">
          <RotateCcw aria-hidden /> Go again
        </Button>
        <Button variant="ghost" onClick={onUndo} className="self-start">
          <Undo2 aria-hidden /> Undo last ball
        </Button>
      </div>
    </div>
  );
}

export const dayOf = (at: number) => new Date(at).toLocaleDateString("en-GB", { day: "numeric", month: "short" });
