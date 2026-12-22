"use client";

// A captain's list, opened from the reminder in their calendar on a phone that has forgotten some of it. See
// list-link.ts. Nothing is put on a phone until its owner says so, since a link can come from anyone, and the captain
// says who: somebody may have asked to be taken off since it was made.

import { useState } from "react";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { ByHand, DISPLAY, Label } from "./bits";
import type { List, Offer } from "./list-link";
import { lastOf, type Plan } from "./plan";
import { Tick } from "./session-setup";
import { capital, coachName, day, shotWords, targetWords, who } from "./words";

const counts = (n: number) => (n === 1 ? "1 count" : `${n} counts`);
const lateIn = (all: readonly Offer[]) => all.reduce((n, o) => n + o.late, 0);

/** What the button does with the ones that are ticked. */
function bringWords(picked: readonly Offer[], all: readonly Offer[]): string {
  const back = picked.filter((o) => !o.late);
  const [n, of, late] = [back.length, all.filter((o) => !o.late).length, lateIn(picked)];
  const people = n === 1 ? `Bring ${who(back[0].plan)} back` : n < of ? `Bring ${n} back` : n === 2 ? "Bring both back" : `Bring all ${n} back`;
  return n === 0 ? `Add ${counts(late)}` : late ? `${people}, add ${counts(late)}` : people;
}

/** What this phone hasn't got. */
function headline(all: readonly Offer[], here: boolean, removed: boolean): string {
  const [n, late] = [all.filter((o) => !o.late).length, lateIn(all)];
  if (!here) return `${removed ? "You removed this team from this phone." : "This phone has forgotten your team."} ${n === 1 ? "The player" : n === 2 ? "Both players" : `All ${n} players`} in this reminder can come back, counts and all.`;
  return `${[n ? (n === 1 ? "1 player" : `${n} players`) : "", late ? counts(late) : ""].filter(Boolean).join(" and ")} in this reminder ${n + late === 1 ? "isn't" : "aren't"} on this phone.`;
}

export function ListBack({ list, offers, here, removed, onBring, onOpen }: { list: List; /** What it has that this phone doesn't. */ offers: readonly Offer[]; /** This phone has the team. */ here: boolean; /** The captain took the team off it. */ removed: boolean; onBring: (picked: Offer[]) => void; onOpen: () => void }) {
  const { team } = list;
  const [turned, setTurned] = useState<readonly string[]>([]); // the ticks that were tapped: everyone starts on but those who were removed
  const isOn = (o: Offer) => o.removed === turned.includes(o.plan.id);
  const picked = offers.filter(isOn);
  const turn = (id: string) => setTurned(turned.includes(id) ? turned.filter((t) => t !== id) : [...turned, id]);
  const all = () => setTurned(offers.filter((o) => (picked.length > 0) !== o.removed).map((o) => o.plan.id));
  return (
    <div className="mx-auto flex w-full max-w-[640px] flex-1 flex-col gap-8 px-(--ghost-gutter) pt-6 pb-12">
      <header className="flex flex-col gap-4">
        <Label>For {coachName(team)}</Label>
        <h1 className={cn(DISPLAY, "text-[clamp(44px,12.4vw,76px)] leading-[0.98] text-balance wrap-anywhere")}>{team.team.name}</h1>
        <p className="text-[16px] leading-relaxed text-pretty text-(--soft)">
          {capital(shotWords(team))}. {targetWords(team)}.
        </p>
      </header>
      <section aria-label="Who comes back" className="flex flex-col gap-4">
        <h2 className="text-[21px] leading-snug text-pretty">{headline(offers, here, removed)}</h2>
        <p className="text-[15px] leading-relaxed text-pretty text-(--soft)">
          This list is from <span className="whitespace-nowrap">{day(list.at)}.</span> A count made since then isn&apos;t in it.
        </p>
        <div className="flex flex-col">
          {offers.length > 1 && (
            <Button type="button" variant="ghost" onClick={all} className="self-end px-0!">
              {picked.length ? "Untick all" : "Tick all"}
            </Button>
          )}
          <ul className="flex flex-col border-t">
            {offers.map((o) => (
              <li key={o.plan.id} className="border-b">
                <label className="relative flex min-h-14 cursor-pointer items-center gap-3 py-2">
                  <Tick checked={isOn(o)} onChange={() => turn(o.plan.id)} />
                  <span className="flex min-w-0 flex-1 flex-col text-muted-foreground peer-checked:text-foreground">
                    <span className="text-[17px] leading-snug wrap-anywhere">{who(o.plan)}</span>
                    {(o.removed || o.late > 0) && <span className="text-[13px] leading-snug text-(--soft)">{o.removed ? "You removed them" : `${counts(o.late)} to add`}</span>}
                  </span>
                  <Last plan={o.plan} />
                </label>
              </li>
            ))}
          </ul>
        </div>
        {offers.some((o) => o.plan.counts.length > 0) && (
          <span>
            <ByHand />
          </span>
        )}
      </section>
      <div className="flex flex-col gap-3 sm:max-w-sm">
        {here && !picked.length ? (
          <Button type="button" onClick={onOpen} className="h-14">
            Open your list
          </Button>
        ) : (
          <Button type="button" onClick={() => picked.length > 0 && onBring(picked)} aria-disabled={!picked.length} className="h-auto! min-h-14! py-2 whitespace-normal! wrap-anywhere aria-disabled:pointer-events-none aria-disabled:opacity-[.38]">
            {picked.length ? bringWords(picked, offers) : "Tick who comes back"}
          </Button>
        )}
        {here && picked.length > 0 && (
          <Button type="button" variant="outline" onClick={onOpen} className="h-14">
            Open the list as it is
          </Button>
        )}
      </div>
    </div>
  );
}

/** Their newest count and its day, which is how a captain knows it's the right list. */
function Last({ plan }: { plan: Plan }) {
  const last = lastOf(plan);
  if (!last) return <span className="shrink-0 text-[14px] text-(--soft)">Not counted yet</span>;
  return (
    <span className="flex shrink-0 items-baseline gap-3 text-[14px] text-(--soft)">
      {day(last.at)}
      <span className={cn(mono.value, "text-[16px] text-(--you)")}>
        {last.hit}/{last.of}
      </span>
    </span>
  );
}
