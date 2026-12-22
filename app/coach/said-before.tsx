"use client";

// The coach's own cues for this shot, one tap each, above the list everybody gets. A tap fills in the same two boxes,
// which are still theirs to change before anything is sent.

import { useState } from "react";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { Label } from "./bits";
import { FEW_SAID, type Said } from "./said";

export function SaidBefore({ said, cue, onPick }: { said: readonly Said[]; /** What the box says now. */ cue: string; onPick: (s: Said) => void }) {
  const [all, setAll] = useState(false);
  const shown = all ? said : said.slice(0, FEW_SAID);
  return (
    <div role="group" aria-label="You've said before" className="flex flex-col gap-2.5">
      <Label>You&apos;ve said before</Label>
      <div className="flex flex-col border">
        {shown.map((s) => {
          const on = s.cue === cue;
          return (
            <button key={s.cue} type="button" aria-pressed={on} onClick={() => onPick(s)} className="flex min-h-12 items-center justify-between gap-3 border-t px-3.5 py-2.5 text-left text-[15px] text-(--soft) transition-colors first:border-t-0 hover:text-foreground aria-pressed:bg-(--accent) aria-pressed:text-foreground">
              <span className="flex min-w-0 flex-col gap-1 wrap-anywhere">
                {s.cue}
                {s.to > 1 && <Label>To {s.to} players</Label>}
              </span>
              <span aria-hidden className={cn("size-2 shrink-0 border", on ? "border-(--ghost) bg-(--ghost)" : "border-(--line-strong)")} />
            </button>
          );
        })}
      </div>
      {shown.length < said.length && (
        <Button variant="outline" onClick={() => setAll(true)} className="self-start">
          Show all {said.length}
        </Button>
      )}
    </div>
  );
}
