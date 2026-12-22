"use client";

// The coach's players, whoever needs something first at the top.

import { Plus } from "lucide-react";
import { Tag, type Tone } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { AddLink } from "../install/add";
import { PasteLink } from "../install/paste-link";
import { useApple, useInside } from "../install/phone";
import { DISPLAY, Label, LinkButton, MadeUp, RowLink } from "./bits";
import { CopyDue, KeepCopy } from "./keep-copy";
import { firstOf, lastOf, membersOf, needsYou, peopleOf, rate, sortPlans, stateOf, teamsOf, type Plan, type State, type Store } from "./plan";
import { asSet } from "./practice";
import { headline, totalOf } from "./record";
import { STATE_WORDS, joinedAt, lineFor, shotWords, who } from "./words";

const TONE: Record<State, Tone> = { fix: "plain", retest: "plain", look: "plain", quiet: "plain", start: "plain", practising: "muted", waiting: "muted", done: "muted" };

/** A player's row: who, what they're on, where they are, and the number then and now. */
export function PlayerRow({ plan, now, href, fresh = false, twin = false }: { plan: Plan; now: number; href?: string; /** Their count has just come in. */ fresh?: boolean; /** Somebody else here has the same name. */ twin?: boolean }) {
  const state = stateOf(plan, now);
  const [first, last] = [firstOf(plan), lastOf({ ...plan, counts: plan.counts.filter(asSet) })]; // only counts that compare
  const moved = first && last && first !== last;
  const inside = (
    <span className="flex items-center justify-between gap-4">
      <span className="flex min-w-0 flex-col gap-1.5">
        <span className="flex items-baseline gap-2.5">
          <span className={cn(DISPLAY, "min-w-0 truncate text-[25px] leading-[1.15]")}>{who(plan)}</span>
          {plan.sample && <Tag tone="mock">MOCK</Tag>}
          {fresh && <Tag tone="you">JUST IN</Tag>}
        </span>
        <span className="truncate text-[13.5px] text-(--soft)">{twin ? `Joined ${joinedAt(plan)}. Not the only ${who(plan)}.` : shotWords(plan)}</span>
        <span className="flex flex-wrap items-baseline gap-x-2.5 gap-y-1 pt-0.5 text-[13px] text-muted-foreground">
          <Tag tone={TONE[state]}>{STATE_WORDS[state]}</Tag>
          {lineFor(plan, now)}
        </span>
      </span>
      {first && last && (
        <span className={cn(mono.value, "shrink-0 text-right text-[19px] leading-none")}>
          {moved && <span className="text-muted-foreground">{rate(first)} → </span>}
          <span className="text-(--you)">{rate(last)}%</span>
        </span>
      )}
    </span>
  );
  return href ? <RowLink href={href}>{inside}</RowLink> : <div className="border-t py-4 last:border-b">{inside}</div>;
}

export function Players({ store, now, onStore, onClearSamples }: { store: Store; now: number; onStore: (s: Store) => void; onClearSamples: () => void }) {
  const teams = teamsOf(store);
  const plans = sortPlans(store.plans.filter((p) => !p.team), now); // a team's players are listed in it
  const waiting = store.plans.filter((p) => needsYou(stateOf(p, now))).length;
  const made = plans.some((p) => p.sample);
  const total = totalOf(store.plans, now);
  const players = peopleOf(store.plans);
  const [inside, apple] = [useInside(), useApple()];
  return (
    <div className="mx-auto w-full max-w-[1240px] flex-1 px-(--ghost-gutter) pt-6 pb-10">
      <div className="flex max-w-[860px] flex-col gap-8">
        <header className="flex flex-wrap items-end justify-between gap-5">
          <div className="flex flex-col gap-2">
            <Label>{players === 1 ? "1 player" : `${players} players`}</Label>
            <h1 className={cn(DISPLAY, "text-[clamp(40px,11vw,60px)] leading-none")}>{store.plans.length === 0 ? "No players yet." : waiting === 0 ? "All on track." : waiting === 1 ? "1 needs you." : `${waiting} need you.`}</h1>
          </div>
          <div className="flex gap-2.5 max-sm:w-full">
            <LinkButton href="#/new" className="h-14 px-6! max-sm:flex-1 max-sm:px-3!">
              <Plus aria-hidden /> Player
            </LinkButton>
            <LinkButton href="#/new-team" variant="outline" className="h-14 px-6! max-sm:flex-1 max-sm:px-3!">
              <Plus aria-hidden /> Team
            </LinkButton>
          </div>
        </header>
        <CopyDue store={store} now={now} />
        {inside && apple && <PasteLink label="Paste a count you were sent" />}
        {teams.length > 0 && (
          <div className="flex flex-col">
            {teams.map((t) => {
              const members = membersOf(store, t.id);
              const people = peopleOf(members);
              const need = members.filter((p) => needsYou(stateOf(p, now))).length;
              return (
                <RowLink key={t.id} href={`#/team/${t.id}`}>
                  <span className="flex min-w-0 flex-col gap-1.5">
                    <span className={cn(DISPLAY, "truncate text-[25px] leading-[1.15]")}>{t.team.name}</span>
                    <span className="truncate text-[13.5px] text-(--soft)">{shotWords(t)}</span>
                    <span className="flex flex-wrap items-baseline gap-x-2.5 gap-y-1 pt-0.5 text-[13px] text-muted-foreground">
                      <Tag tone={need ? "plain" : "muted"}>Team</Tag>
                      {members.length === 0 ? "Send them the link" : `${people === 1 ? "1 player" : `${people} players`}${need ? `, ${need} ${need === 1 ? "needs" : "need"} you` : ""}`}
                    </span>
                  </span>
                </RowLink>
              );
            })}
          </div>
        )}
        {plans.length > 0 && (
          <div className="flex flex-col">
            {plans.map((p) => (
              <PlayerRow key={p.id} plan={p} now={now} href={`#/p/${p.id}`} />
            ))}
          </div>
        )}
        {total.rows.length > 0 && (
          <section className="flex flex-col">
            <span className="flex items-baseline gap-2.5 pb-3">
              <Label>Your results</Label>
              {total.mock && <Tag tone="mock">MOCK</Tag>}
            </span>
            <RowLink href="#/record">
              <span className="flex items-center justify-between gap-4">
                <span className={cn(DISPLAY, "min-w-0 text-[25px] leading-[1.15] text-balance")}>{headline(total)}</span>
                <span className={cn(mono.value, "shrink-0 text-right text-[19px] leading-none")}>
                  <span className="text-muted-foreground">{total.before} → </span>
                  <span className="text-(--you)">{total.after}%</span>
                </span>
              </span>
            </RowLink>
          </section>
        )}
        <RowLink href="#/swing">
          <span className="text-[17px]">Compare two swings</span>
        </RowLink>
        <AddLink className="-mt-4" />
        {made && (
          <div className="flex flex-col items-start gap-3">
            <MadeUp className="w-full" />
            <Button variant="ghost" onClick={onClearSamples} className="px-0!">
              Clear them
            </Button>
          </div>
        )}
        {!made && store.plans.length + teams.length > 0 && <KeepCopy store={store} onStore={onStore} />}
      </div>
    </div>
  );
}
