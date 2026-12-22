"use client";

// A captain's list, opened from the reminder in their calendar on a phone that has forgotten some of it. See
// list-link.ts. Nothing is put on a phone until its owner says so, since a link can come from anyone.

import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { ByHand, DISPLAY, Label } from "./bits";
import type { List } from "./list-link";
import { lastOf, type Plan } from "./plan";
import { capital, coachName, day, shotWords, targetWords, who } from "./words";

export function ListBack({ list, gone, some, removed, onBring, onOpen }: { list: List; /** Those this phone doesn't have. */ gone: readonly Plan[]; /** It has the others. */ some: boolean; /** The captain took the team off it. */ removed: boolean; onBring: () => void; onOpen: () => void }) {
  const { team } = list;
  const n = gone.length;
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
        <h2 className="text-[21px] leading-snug text-pretty">{some ? `${n === 1 ? "1 player isn't" : `${n} players aren't`} on this phone any more.` : `${removed ? "You removed this team from this phone." : "This phone has forgotten your team."} ${n === 1 ? "The player" : n === 2 ? "Both players" : `All ${n} players`} in this reminder can come back, counts and all.`}</h2>
        <ul className="flex flex-col">
          {gone.map((p) => (
            <li key={p.id} className="flex min-h-12 items-baseline justify-between gap-4 border-t py-3 text-[17px] last:border-b">
              <span className="min-w-0 wrap-anywhere">{who(p)}</span>
              <Last plan={p} />
            </li>
          ))}
        </ul>
        {gone.some((p) => p.counts.length > 0) && (
          <span>
            <ByHand />
          </span>
        )}
      </section>
      <div className="flex flex-col gap-3 sm:max-w-sm">
        <Button type="button" onClick={onBring} className="h-14">
          {n === 1 ? `Bring ${who(gone[0])} back` : n === 2 ? "Bring both back" : `Bring all ${n} back`}
        </Button>
        {some && (
          <Button type="button" variant="outline" onClick={onOpen} className="h-14">
            Open the list without {n === 1 ? who(gone[0]) : "them"}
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
