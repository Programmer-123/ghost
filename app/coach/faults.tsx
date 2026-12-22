"use client";

// "What do you see?": the faults a coach might spot in this shot, one tap each. Picking one fills in something to say
// and how to practise it, both theirs to reword. It folds away once something is picked, so what they'll
// say is right there under their thumb.

import { useEffect, useMemo, useRef, useState } from "react";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { Label } from "./bits";
import { cardsOf, libraryOf, pick, type Card } from "./cues";
import type { Plan } from "./plan";

/** Rows to show before "Show all". */
const FEW = 5;
/** A list longer than this gets a box to search it with. */
const LONG = 9;

/** The cards for a shot: null until they are read. A list that won't load leaves the ones that are always here. */
export function useCards(aim: Plan["aim"], miss?: string): readonly Card[] | null {
  const library = libraryOf(aim);
  const [read, setRead] = useState<{ library: string; cards: Awaited<ReturnType<typeof cardsOf>> } | null>(null);
  useEffect(() => {
    if (!library) return;
    let here = true;
    cardsOf(library).catch(() => []).then((cards) => here && setRead({ library, cards }));
    return () => {
      here = false;
    };
  }, [library]);
  const key = JSON.stringify(aim);
  // eslint-disable-next-line react-hooks/exhaustive-deps -- `aim` is made afresh on every draw; `key` says when it changes
  return useMemo(() => (!library ? [] : read?.library === library ? pick(read.cards, aim, miss) : null), [library, read, key, miss]);
}

type Props = {
  cards: readonly Card[];
  /** The one picked, if one was. */
  chosen: Card | undefined;
  onPick: (c: Card) => void;
  /** Folded away to start with. */
  tucked: boolean;
  /** What the balls being fixed do, in words: "goes long". */
  does?: string;
};

export function Faults({ cards, chosen, onPick, tucked, does }: Props) {
  const [open, setOpen] = useState(!tucked && !chosen);
  const [all, setAll] = useState(false);
  const [find, setFind] = useState("");
  const again = useRef<HTMLButtonElement>(null);
  const picked = useRef(false);
  useEffect(() => {
    if (!open && picked.current) again.current?.focus({ preventScroll: true }); // the row that had the focus has gone
    picked.current = false;
  }, [open]);

  if (!open) {
    return (
      <div className="flex items-center justify-between gap-4 border px-3.5 py-2.5">
        <span className="flex min-w-0 flex-col gap-1">
          <Label>What you see</Label>
          <span className="text-[15px] leading-snug">{chosen ? chosen.fault : "Pick from a list, or write your own."}</span>
        </span>
        <Button ref={again} variant="outline" onClick={() => setOpen(true)} className="shrink-0">
          {chosen ? "Change" : "Pick one"}
        </Button>
      </div>
    );
  }
  const wanted = find.toLowerCase().split(/\s+/).filter(Boolean);
  const says = (s: string) => wanted.every((w) => s.toLowerCase().includes(w));
  // What they typed is likelier to be the fault itself than a word in its small print.
  const found = wanted.length ? [...cards.filter((c) => says(c.fault)), ...cards.filter((c) => !says(c.fault) && says(`${c.fault} ${c.cue} ${c.when}`))] : cards;
  const shown = all || wanted.length ? found : found.slice(0, FEW);
  return (
    <div role="group" aria-label="What do you see?" className="flex flex-col">
      <div className="flex flex-col gap-2.5 pb-3">
        <Label>What do you see?</Label>
        {cards.length > LONG && (
          <input type="search" value={find} onChange={(e) => setFind(e.target.value)} aria-label="Search what you might see" placeholder="Search: grip, late, wrist" autoComplete="off" className="ghost-field h-12! px-3.5! text-[16px]!" />
        )}
      </div>
      <div className={cn("flex flex-col border", !shown.length && "hidden")}>
        {shown.map((c) => (
          <button
            key={c.id}
            type="button"
            aria-pressed={c.id === chosen?.id}
            onClick={() => {
              onPick(c);
              picked.current = true;
              setOpen(false);
              setFind("");
            }}
            className="flex min-h-12 items-center justify-between gap-3 border-t px-3.5 py-2.5 text-left text-[15px] text-(--soft) transition-colors first:border-t-0 hover:text-foreground aria-pressed:bg-(--accent) aria-pressed:text-foreground"
          >
            <span className="flex min-w-0 flex-col gap-1">
              {c.fault}
              {c.shot && <Label>{c.shot}</Label>}
              {does && c.forMiss && <Label className="text-(--you)!">For a ball that {does}</Label>}
            </span>
            <span aria-hidden className={cn("size-2 shrink-0 border", c.id === chosen?.id ? "border-(--ghost) bg-(--ghost)" : "border-(--line-strong)")} />
          </button>
        ))}
      </div>
      {found.length === 0 && (
        <p role="status" className="border px-3.5 py-3.5 text-[15px] text-(--soft)">
          Nothing like that here. Write your own below.
        </p>
      )}
      {shown.length < found.length && (
        <Button variant="outline" onClick={() => setAll(true)} className="mt-2.5 self-start">
          Show all {found.length}
        </Button>
      )}
    </div>
  );
}
