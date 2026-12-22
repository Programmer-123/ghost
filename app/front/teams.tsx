"use client";

// The page for whoever runs a team: one link, everyone counts the same shot, and the captain sees whether the team
// moved. The chart is the page's own, with made-up players, and says so.

import { Tag } from "@/components/ghost/blocks";
import { cn } from "@/lib/utils";
import { POSTING } from "../keep/on";
import { DISPLAY, LinkButton } from "../coach/bits";
import { TEST_BALLS } from "../coach/plan";
import { LINE_WORDS, clearWords, headline, totalOf, whoWords } from "../coach/record";
import { Slopes } from "../coach/record-page";
import { samplePlans } from "../coach/sample";
import { HEADING, LEAD, TITLE, WORDS, WRAP } from "./look";
import { Pages, Send } from "./share";

const NOW = 1_800_000_000_000; // any fixed time will do: the made-up counts show no dates
const TOTAL = totalOf(samplePlans(NOW), NOW);

const STEPS: [string, string][] = [
  ["Pick the shot", "What everyone counts, and what's in. One fix for the whole team, if you want one."],
  ["Send the link", `In the group chat, or as a code on the noticeboard. They put in a name and count ${TEST_BALLS}, tapped or filmed.`],
  ["Count again", `${POSTING ? "Sign in, and their counts come to you by themselves. You all" : "They send you their counts, and you"} count again in two weeks. The page adds them up.`],
];

export function Teams() {
  return (
    <div className="flex flex-col">
      <section className={cn(WRAP, "grid grid-cols-[minmax(0,1fr)] gap-12 pt-6 pb-16 lg:min-h-[calc(100svh-64px)] lg:grid-cols-[1.08fr_1fr] lg:items-center lg:gap-20 lg:py-10")}>
        <div className="flex min-w-0 flex-col gap-6">
          <h1 className={TITLE}>One link for the whole team.</h1>
          <p className={LEAD}>Everyone counts the same shot on their own phone. Count again in two weeks, and see if the team moved.</p>
          <LinkButton href="#/new-team" className="h-14 px-7! sm:self-start">
            Set up a team
          </LinkButton>
        </div>
        <figure className="ghost-hud relative flex min-w-0 flex-col gap-8 p-6 sm:p-9">
          <figcaption className="flex items-start justify-between gap-4">
            <span className={cn(DISPLAY, "text-[30px] leading-[1.05] text-balance")}>{headline(TOTAL)}</span>
            <Tag tone="mock">MOCK</Tag>
          </figcaption>
          <Slopes total={TOTAL} />
          <p className="border-t pt-5 text-[15px] leading-relaxed text-(--soft)">
            <span className="text-foreground">{clearWords(TOTAL)}</span> {LINE_WORDS} {whoWords(TOTAL)}
          </p>
        </figure>
      </section>

      <section className={cn(WRAP, "pb-16 lg:pb-24")}>
        <ol className="grid border-t lg:grid-cols-3">
          {STEPS.map(([title, words], i) => (
            <li key={title} className="flex flex-col gap-2.5 border-b py-7 lg:border-b-0 lg:py-9 lg:not-first:border-l lg:not-first:pl-8 lg:not-last:pr-8">
              <span aria-hidden className={cn(DISPLAY, "text-[34px] leading-none text-(--faint)")}>
                {i + 1}
              </span>
              <h2 className="pt-1 text-[21px] leading-tight">{title}</h2>
              <p className={WORDS}>{words}</p>
            </li>
          ))}
        </ol>
      </section>

      <section className={cn(WRAP, "grid grid-cols-[minmax(0,1fr)] gap-6 pb-16 lg:grid-cols-[1fr_1.4fr] lg:gap-20 lg:pb-24")}>
        <h2 className={HEADING}>Nothing to sign up for.</h2>
        <div className="flex flex-col gap-6">
          <p className={WORDS}>Any phone, no app, no login. A player&apos;s video stays on their own phone. Their count goes only {POSTING ? "to you, or where they send it themselves" : "where they send it: to you, or to the whole chat"}.</p>
          <LinkButton href="#/new-team" variant="outline" className="h-14 self-start px-7! max-sm:w-full">
            Set up a team
          </LinkButton>
        </div>
      </section>

      <Send to="team" title="Not the captain? Send it to them." />
      <Pages on="team" />
    </div>
  );
}
