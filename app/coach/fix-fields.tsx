"use client";

// The one fix, wherever a coach sets it: on the form, or in a reply to a video. Most shots have a list to start from;
// the words are always theirs.

import { useEffect, useState, type ReactNode } from "react";
import { cn } from "@/lib/utils";
import { Label } from "./bits";
import { isFeed, type Card } from "./cues";
import { Faults, useCards } from "./faults";
import { LIMITS, type Plan } from "./plan";
import type { Said } from "./said";
import { SaidBefore } from "./said-before";

export const FIELD = "h-12! px-3.5! text-[16px]!"; // 16 px, or an iPhone zooms the page when the field is tapped
const AREA = "ghost-field h-auto! resize-none px-3.5! py-3! text-[16px]! leading-snug! aria-invalid:border-destructive!";

export function Part({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="flex min-w-0 flex-col gap-3.5">
      <h2 className="text-[21px] leading-tight">{title}</h2>
      {children}
    </section>
  );
}

export function Field({ id, label, className, children }: { id: string; label: string; className?: string; children: ReactNode }) {
  return (
    <div className={cn("flex min-w-0 flex-col gap-2", className)}>
      <label htmlFor={id}>
        <Label>{label}</Label>
      </label>
      {children}
    </div>
  );
}

/** What is missing from a field, under it, once somebody has tried to save without it. */
export const needWords = (missing: string | null, id: string, words: string) =>
  missing === id && (
    <span id={`${id}-need`} role="alert" className="text-[13.5px] text-destructive">
      {words}
    </span>
  );

type Fix = Pick<Plan, "fix" | "cue" | "drill">;
type Props = {
  /** The shot, which says what there is to pick from. */
  aim: Plan["aim"];
  fix: Fix;
  onFix: (f: Partial<Fix>) => void;
  ids: { cue: string; drill: string };
  missing: string | null;
  /** The list folded away, where there is a video to look at instead. */
  tucked?: boolean;
  /** The fix can wait for their video. */
  optional?: boolean;
  /** What most of the missed ones did: the cues for that come first. */
  miss?: { is: string; does: string };
  /** What they have said about this shot to other players. */
  said?: readonly Said[];
};

export function FixFields({ aim, fix, onFix, ids, missing, tucked = false, optional = false, miss, said = [] }: Props) {
  const cards = useCards(aim, miss?.is);
  const [last, setLast] = useState<Card | null>(null);
  // The card they picked, until they pick another or change the shot. Opened again later, it is the one whose words these are.
  const chosen = cards?.find((c) => c.id === last?.id) ?? cards?.find((c) => c.cue === fix.cue);
  // A drill that came with another card or cue goes with it. One the coach typed stays, unless the new one brings its own.
  const typed = Boolean(fix.drill.trim()) && !isFeed(fix.drill) && ![...(cards ?? []), ...said].some((o) => o.drill === fix.drill);
  const choose = (c: Card) => {
    setLast(c);
    onFix({ fix: c.fix, cue: c.cue, drill: c.drill || (typed ? fix.drill : c.feed) });
  };
  const again = (s: Said) => {
    setLast(null);
    onFix({ fix: s.fix, cue: s.cue, drill: s.drill || (typed ? fix.drill : "") });
  };
  // Another shot: words picked for the last one, and not touched since, go with it.
  const stale = Boolean(last && cards?.length && !cards.some((c) => c.id === last.id) && fix.cue === last.cue);
  useEffect(() => {
    if (stale && last) onFix({ fix: null, cue: "", ...(isFeed(fix.drill) || fix.drill === last.drill ? { drill: "" } : {}) });
    // eslint-disable-next-line react-hooks/exhaustive-deps -- once, when the shot changes under it
  }, [stale]);
  // A card that fits every shot stays, but the balls to hit are the new shot's.
  const feed = chosen?.feed && fix.cue === chosen.cue && isFeed(fix.drill) && fix.drill !== chosen.feed ? chosen.feed : "";
  useEffect(() => {
    if (feed) onFix({ drill: feed });
    // eslint-disable-next-line react-hooks/exhaustive-deps -- once, when the shot changes under it
  }, [feed]);
  return (
    <>
      {optional && <p className="text-[14px] leading-relaxed text-(--soft)">Leave this empty to decide once you&apos;ve seen their video.</p>}
      {said.length > 0 && <SaidBefore said={said} cue={fix.cue} onPick={again} />}
      {cards && cards.length > 0 && <Faults cards={cards} chosen={chosen} onPick={choose} tucked={tucked || Boolean(fix.cue)} does={miss?.does} />}
      <Field id={ids.cue} label="What you'll say to them">
        <textarea id={ids.cue} rows={rowsFor(fix.cue, 2)} value={fix.cue} maxLength={LIMITS.cue} placeholder="One short cue, in your words" className={AREA} onChange={(e) => onFix({ cue: e.target.value })} {...(missing === ids.cue ? { "aria-invalid": true, "aria-describedby": `${ids.cue}-need` } : {})} />
        {needWords(missing, ids.cue, "Write the one thing to work on.")}
        {chosen?.when && fix.cue === chosen.cue && <span className="text-[14px] leading-relaxed text-(--soft)">When it fits: {lower(chosen.when)}</span>}
      </Field>
      <Field id={ids.drill} label="How to practise it (optional)">
        <textarea id={ids.drill} rows={rowsFor(fix.drill, 3)} value={fix.drill} maxLength={LIMITS.drill} className={AREA} onChange={(e) => onFix({ drill: e.target.value })} />
      </Field>
    </>
  );
}
/** Tall enough to read what a card put there: about 26 letters fit on a line of a phone. */
const rowsFor = (words: string, least: number) => Math.min(7, Math.max(least, Math.ceil(words.length / 26)));
const lower = (s: string) => `${s[0].toLowerCase()}${s.slice(1)}${/[.!?]$/.test(s) ? "" : "."}`;
