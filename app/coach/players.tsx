"use client";

// The coach's players, whoever needs something first at the top.

import { Plus } from "lucide-react";
import { Tag, type Tone } from "@/components/ghost/blocks";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { look } from "../ghost/look";
import { DISPLAY, Label, LinkButton, MadeUp, RowLink } from "./bits";
import { KeepCopy } from "./keep-copy";
import { firstOf, lastOf, needsYou, rate, sortPlans, stateOf, type Plan, type State, type Store } from "./plan";
import { headline, totalOf } from "./record";
import { STATE_WORDS, lineFor, shotWords, who } from "./words";

const TONE: Record<State, Tone> = { fix: "plain", retest: "plain", quiet: "plain", start: "plain", practising: "muted", waiting: "muted", done: "muted" };

/** A player's row: who, what they're on, where they are, and the number then and now. */
export function PlayerRow({ plan, now, href }: { plan: Plan; now: number; href?: string }) {
  const state = stateOf(plan, now);
  const [first, last] = [firstOf(plan), lastOf(plan)];
  const moved = first && last && first !== last;
  const inside = (
    <span className="flex items-center justify-between gap-4">
      <span className="flex min-w-0 flex-col gap-1.5">
        <span className="flex items-baseline gap-2.5">
          <span className={cn(DISPLAY, "min-w-0 truncate text-[25px] leading-[1.15]")}>{who(plan)}</span>
          {plan.sample && <Tag tone="mock">MOCK</Tag>}
        </span>
        <span className="truncate text-[13.5px] text-(--soft)">{shotWords(plan)}</span>
        <span className="flex flex-wrap items-baseline gap-x-2.5 gap-y-1 pt-0.5 text-[13px] text-muted-foreground">
          <Tag tone={TONE[state]}>{STATE_WORDS[state]}</Tag>
          {lineFor(plan, now)}
        </span>
      </span>
      {first && last && (
        <span className={cn(look.value, "shrink-0 text-right text-[19px] leading-none")}>
          {moved && <span className="text-muted-foreground">{rate(first)} → </span>}
          <span className="text-(--you)">{rate(last)}%</span>
        </span>
      )}
    </span>
  );
  return href ? <RowLink href={href}>{inside}</RowLink> : <div className="border-t py-4 last:border-b">{inside}</div>;
}

export function Players({ store, now, onStore, onClearSamples }: { store: Store; now: number; onStore: (s: Store) => void; onClearSamples: () => void }) {
  const plans = sortPlans(store.plans, now);
  const waiting = plans.filter((p) => needsYou(stateOf(p, now))).length;
  const made = plans.some((p) => p.sample);
  const total = totalOf(store.plans, now);
  return (
    <div className="mx-auto w-full max-w-[1240px] flex-1 px-(--ghost-gutter) pt-6 pb-10">
      <div className="flex max-w-[860px] flex-col gap-8">
        <header className="flex flex-wrap items-end justify-between gap-5">
          <div className="flex flex-col gap-2">
            <Label>{plans.length === 1 ? "1 player" : `${plans.length} players`}</Label>
            <h1 className={cn(DISPLAY, "text-[clamp(40px,11vw,60px)] leading-none")}>{plans.length === 0 ? "No players yet." : waiting === 0 ? "All on track." : waiting === 1 ? "1 needs you." : `${waiting} need you.`}</h1>
          </div>
          <LinkButton href="#/new" className="h-14 px-6! max-sm:w-full">
            <Plus aria-hidden /> Set up a player
          </LinkButton>
        </header>
        <div className="flex flex-col">
          {plans.map((p) => (
            <PlayerRow key={p.id} plan={p} now={now} href={`#/p/${p.id}`} />
          ))}
        </div>
        {total.rows.length > 0 && (
          <section className="flex flex-col">
            <span className="flex items-baseline gap-2.5 pb-3">
              <Label>Your results</Label>
              {total.mock && <Tag tone="mock">MOCK</Tag>}
            </span>
            <RowLink href="#/record">
              <span className="flex items-center justify-between gap-4">
                <span className={cn(DISPLAY, "min-w-0 text-[25px] leading-[1.15] text-balance")}>{headline(total)}</span>
                <span className={cn(look.value, "shrink-0 text-right text-[19px] leading-none")}>
                  <span className="text-muted-foreground">{total.before} → </span>
                  <span className="text-(--you)">{total.after}%</span>
                </span>
              </span>
            </RowLink>
          </section>
        )}
        {made && (
          <div className="flex flex-col items-start gap-3">
            <MadeUp className="w-full" />
            <Button variant="ghost" onClick={onClearSamples} className="px-0!">
              Clear them
            </Button>
          </div>
        )}
        {!made && plans.length > 0 && <KeepCopy store={store} onStore={onStore} />}
      </div>
    </div>
  );
}
