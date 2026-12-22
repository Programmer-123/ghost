"use client";

// The page for a player: count on their own from a video, get a coach to set the fix, or bring their team in.

import { Tag } from "@/components/ghost/blocks";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { KitPlan } from "../film/kit";
import { BRAND } from "../coach/brand";
import { LinkButton, RowLink, SendBox } from "../coach/bits";
import { TEST_BALLS, type Plan, type Store } from "../coach/plan";
import { PickUp } from "./front";
import { HEADING, LEAD, TITLE, WORDS, WRAP } from "./look";
import { pageHref, pageUrl } from "./pages";
import { Pages, useBase } from "./share";

const HOW: [string, string][] = [
  ["Pick", "One shot, one target, and one thing to work on if you have one."],
  ["Count", `${TEST_BALLS} balls, In or Out. Tap as you go, or film it: ${BRAND} listens for the hits and you mark them after. Too loud, or too soft to hear? Tap as the video plays.`],
  ["Again", `Two weeks later, the same ${TEST_BALLS}. See if it moved, or if it could just be luck.`],
];

export function Play({ mine, seen }: { mine: Store; seen: Plan | null }) {
  const base = useBase();
  return (
    <div className="flex flex-col">
      <PickUp mine={mine} seen={seen} />
      <section className={cn(WRAP, "grid grid-cols-[minmax(0,1fr)] gap-10 pt-6 pb-16 lg:min-h-[calc(100svh-64px)] lg:grid-cols-[1.08fr_1fr] lg:items-center lg:gap-20 lg:py-10")}>
        <div className="flex min-w-0 flex-col gap-6">
          <h1 className={TITLE}>Make your practice count.</h1>
          <p className={LEAD}>Most practice feels useful. Count one shot now and again in two weeks, and see if it moved.</p>
          <div className="flex flex-col gap-2.5 pt-1 sm:flex-row">
            <LinkButton href="#/my-shot" className="h-14 px-7!">
              Pick my shot
            </LinkButton>
            <LinkButton variant="outline" href="#/film" className="h-14 px-7!">
              Just count a video
            </LinkButton>
          </div>
        </div>
        <div className="grid min-w-0 items-center gap-8 sm:grid-cols-[1fr_1.2fr] sm:gap-10">
          <KitPlan sport="squash" phones={1} className="max-w-[230px]" />
          <dl className="flex flex-col">
            {HOW.map(([k, v]) => (
              <div key={k} className="flex flex-col gap-1.5 border-t py-4 last:border-b">
                <dt className={cn(mono.label, "text-muted-foreground")}>{k}</dt>
                <dd className="text-[15px] leading-relaxed text-pretty">{v}</dd>
              </div>
            ))}
          </dl>
        </div>
      </section>

      <section className={cn(WRAP, "grid grid-cols-[minmax(0,1fr)] gap-8 pb-16 lg:grid-cols-[1fr_1.4fr] lg:gap-20 lg:pb-24")}>
        <div className="flex flex-col gap-3">
          <h2 className={HEADING}>Better with your coach.</h2>
          <p className={WORDS}>They watch your video, send you one thing to work on, and see your counts come in. Then you count again together. Send them this.</p>
        </div>
        <SendBox text={`Could we try this? You set me one fix, I count the shot while I practise, and we count it again in two weeks. No app, no login. ${pageUrl("coach", base)}`} label="Send it to my coach" />
      </section>

      <section className={cn(WRAP, "grid grid-cols-[minmax(0,1fr)] gap-8 pb-16 lg:grid-cols-[1fr_1.4fr] lg:gap-20 lg:pb-24")}>
        <div className="flex flex-col gap-3">
          <Tag className="self-start">NEW · BEING TESTED</Tag>
          <h2 className={HEADING}>See what changed in your swing.</h2>
        </div>
        <div className="flex flex-col gap-6">
          <p className={WORDS}>Open a video from before and one from after. Up to 12 hits in each are measured on your phone, and the two swings are laid over each other. Only changes bigger than your own swings vary are called.</p>
          <div className="flex flex-col">
            <RowLink href="#/swing">
              <span className="text-[17px]">Compare two swings</span>
            </RowLink>
            <RowLink href="#/ghosting">
              <span className="text-[17px]">Have your phone call your ghosting</span>
            </RowLink>
            <RowLink href={pageHref("team")}>
              <span className="text-[17px]">Do it with your team</span>
            </RowLink>
          </div>
        </div>
      </section>
      <Pages on="play" />
    </div>
  );
}
