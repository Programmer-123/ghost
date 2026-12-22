"use client";

// What the Home Screen version opens on for somebody with no players of their own: what they're working on, or, the first
// time on an iPhone, why it's empty and how to fill it.

import { useEffect } from "react";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { BringBack } from "../coach/keep-copy";
import { DISPLAY, LinkButton, RowLink } from "../coach/bits";
import { encode, lastOf, rate, type Plan, type Store } from "../coach/plan";
import { swap } from "../coach/use-page";
import { capital, shotWords } from "../coach/words";
import { standing } from "../front/pick-up";
import { pageHref } from "../front/pages";
import { KEEPING } from "../keep/on";
import { fromIcon, liveOf, readIcon } from "./carry";
import { PasteLink } from "./paste-link";
import { useApple, useDevice } from "./phone";

/** Their page, without the counts: this phone has them, and a link that holds them says the coach has been sent them. */
const own = (p: Plan) => `plan=${encode({ ...p, counts: [] })}`;

/** The icon was tapped. Puts what it brought with what's here, and goes to what they're working on. */
export function FromIcon({ icon, mine, onMine }: { icon: string; mine: Store; onMine: (s: Store) => void }) {
  useEffect(() => {
    const next = fromIcon(mine, readIcon(icon));
    if (next !== mine) onMine(next);
    const live = liveOf(next);
    swap(live.length === 1 ? own(live[0]) : "");
  }, [icon, mine, onMine]);
  return null;
}

export function AppHome({ store, mine, onStore }: { store: Store; mine: Store; onStore: (s: (was: Store) => Store) => void }) {
  const [apple, what] = [useApple(), useDevice()];
  const plans = liveOf(mine);
  return (
    <div className="mx-auto grid w-full max-w-[1240px] flex-1 grid-cols-[minmax(0,1fr)] content-start gap-10 px-(--ghost-gutter) pt-6 pb-12 lg:grid-cols-2 lg:gap-x-20">
      <div className="flex min-w-0 flex-col gap-6">
        <h1 className={cn(DISPLAY, "text-[clamp(44px,12.4vw,76px)] leading-[0.98] text-balance")}>{plans.length ? "Your practice." : "It starts empty."}</h1>
        {plans.length > 0 ? (
          <div className="flex flex-col">
            {plans.map((p) => {
              const last = lastOf(p) ?? p.counts.at(-1);
              return (
                <RowLink key={p.id} href={`#${own(p)}`}>
                  <span className="flex items-center justify-between gap-4">
                    <span className="flex min-w-0 flex-col gap-1.5">
                      <span className={cn(DISPLAY, "truncate text-[25px] leading-[1.15]")}>{capital(shotWords(p))}</span>
                      <span className="truncate text-[13.5px] text-(--soft)">{capital(standing(p))}</span>
                    </span>
                    {last && <span className={cn(mono.value, "shrink-0 text-[19px] leading-none text-(--you)")}>{rate(last)}%</span>}
                  </span>
                </RowLink>
              );
            })}
          </div>
        ) : (
          <p className="max-w-[31em] text-[17px] leading-relaxed text-pretty text-(--soft)">Your {what} keeps this apart from Safari, so nothing you did there is here yet. It&apos;s all still in Safari.</p>
        )}
      </div>
      <div className="flex min-w-0 flex-col gap-9">
        {apple && (
          <section className="flex flex-col gap-4">
            <h2 className="text-[21px] leading-tight">{plans.length ? "Been sent a new link?" : "Has a coach or a team sent you a link?"}</h2>
            <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">Copy the message from your chat, whole, and paste it here.</p>
            <PasteLink label="Paste a link" quiet={plans.length > 0} />
          </section>
        )}
        {plans.length === 0 && (
          <section className="flex flex-col gap-4 border-t pt-7">
            <h2 className="text-[21px] leading-tight">Are you the coach?</h2>
            <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">{KEEPING ? "Sign in, and the players you've saved are here. If you haven't saved them yet, open Players in Safari and do that first." : "In Safari, open Players and make a copy. Then bring it back here."}</p>
            {KEEPING && (
              <LinkButton variant="outline" href="#/account" className="self-start max-sm:w-full">
                Sign in
              </LinkButton>
            )}
            <BringBack store={store} onStore={onStore} />
            <LinkButton variant="ghost" href="#/new" className="self-start px-0!">
              Or set up your first player
            </LinkButton>
          </section>
        )}
        <div className="flex flex-col">
          <RowLink href="#/film">
            <span className="text-[17px]">Count a video</span>
          </RowLink>
          <RowLink href="#/swing">
            <span className="text-[17px]">Compare two swings</span>
          </RowLink>
          {plans.length > 0 && (
            <RowLink href="#/coach">
              <span className="text-[17px]">I coach</span>
            </RowLink>
          )}
          <RowLink href={pageHref("front")}>
            <span className="text-[17px]">What Regroove is</span>
          </RowLink>
        </div>
      </div>
    </div>
  );
}
