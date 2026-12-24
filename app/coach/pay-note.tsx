"use client";

// One sentence and a link to the prices, above the players of a coach who has more than the free ones and doesn't pay.
// It never shows while nothing is for sale, to a player, or for a team's players, and nothing is locked either way.
// What it needs to know comes from site/pay/paying.ts.

import { useEffect, useState } from "react";
import { Button } from "@/components/ghost/controls";
import { askingFrom, notNow, shouldAsk } from "@/site/pay/paying";
import { LinkButton } from "./bits";
import { peopleOf, type Store } from "./plan";

const ASKING = askingFrom(process.env.COACH_ASK);

export function PayNote({ store }: { store: Store }) {
  const players = peopleOf(store.plans.filter((p) => !p.team && !p.sample));
  const [asked, setAsked] = useState(0); // the number of players they are being asked about
  useEffect(() => {
    let here = true;
    void shouldAsk(ASKING, players).then((yes) => here && setAsked(yes ? players : 0));
    return () => {
      here = false;
    };
  }, [players]);
  if (!ASKING || asked !== players || !players) return null;
  const { free, prices } = ASKING;
  return (
    <section aria-label="Paying for Regroove" className="flex flex-col gap-4 border-l border-(--line-strong) pl-4">
      <p className="max-w-[44em] text-[15px] leading-relaxed text-pretty text-(--soft)">
        You have {players} players{store.plans.some((p) => p.team) && " outside your teams"}.{free > 0 && ` ${free === 1 ? "The first is" : `The first ${free} are`} free.`} For as many as you like, it&apos;s {prices.join(" or ")}. Your players stay where they are either way.
      </p>
      <div className="flex flex-wrap gap-2.5">
        <LinkButton href="pay/" variant="outline">
          See the prices
        </LinkButton>
        <Button
          type="button"
          variant="ghost"
          onClick={() => {
            notNow(players);
            setAsked(0);
          }}
        >
          Not now
        </Button>
      </div>
    </section>
  );
}
