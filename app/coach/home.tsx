"use client";

// The page for a coach: the two things it gives them (a picture to send back, and a lesson report), how it works, and a
// way to look round with made-up players. Every count shown here is made up and says so. The picture is the page's own
// reply on a real swing: aryan's, 11 December 2026, shown with their OK.

import type { ReactNode } from "react";
import { Tag } from "@/components/ghost/blocks";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { KitPlan } from "../film/kit";
import { TITLE } from "../front/look";
import { SAMPLE_NAME } from "../game/sample";
import { Pages, Send } from "../front/share";
import { BRAND } from "./brand";
import { ByHand, DISPLAY, LinkButton, MadeUp } from "./bits";
import { PRACTICE_BALLS, TEST_BALLS, sortPlans } from "./plan";
import { PlayerRow } from "./players";
import { LINE_WORDS, clearWords, headline, totalOf, whoWords } from "./record";
import { Slopes } from "./record-page";
import { EXAMPLE_REPLY, EXAMPLE_REPORT, samplePlans } from "./sample";

const NOW = 1_800_000_000_000; // any fixed time will do: the made-up players only show days ago
const PLANS = samplePlans(NOW);

const TOTAL = totalOf(PLANS, NOW);

const STEPS: [string, string][] = [
  ["Set the one fix", `In a lesson, or from a video they send you. Draw on the frame, add one cue, and count their first ${TEST_BALLS} balls.`],
  ["They practise it", `They open your link, count ${PRACTICE_BALLS} balls twice a week and send you the number. No app and no login.`],
  ["Count again", `Two weeks later, the same ${TEST_BALLS} balls. Send the player, or a parent, a report with the before and after.`],
];

const KITS: [string, string][] = [
  ["1 phone", `Leant on a bag or in a friend's hand. ${BRAND} listens for the hits and you mark them In or Out. In a loud hall, or for soft shots, tap them as the video plays.`],
  ["2 or more", `Every side of the same ball, side by side. ${BRAND} lines the videos up by their sound.`],
  ["Watch", "Optional. An Apple Watch adds how fast the wrist turned on each ball."],
];

export function Home({ onLookRound, bringBack }: { /** Left out once they have players of their own, which made-up ones would replace. */ onLookRound?: () => void; bringBack: ReactNode }) {
  return (
    <div className="flex flex-col">
      <section className="mx-auto grid w-full grid-cols-[minmax(0,1fr)] max-w-[1240px] gap-12 px-(--ghost-gutter) pt-8 pb-14 lg:min-h-[calc(100svh-64px)] lg:grid-cols-[1.05fr_1fr] lg:items-center lg:gap-20 lg:py-10">
        <div className="flex flex-col gap-6">
          <h1 className={TITLE}>Show your players if it&apos;s working.</h1>
          <p className="max-w-[31em] text-[17px] leading-relaxed text-pretty text-(--soft)">
            {BRAND} is a page on your phone that counts a player&apos;s shot before and after one fix. Set the fix in a lesson or from their video, count again in two weeks, and you both see if the number moved.
          </p>
          <div className="flex flex-col gap-2.5 pt-1 sm:flex-row">
            <LinkButton href="#/new" className="h-14 px-7!">
              Set up a player
            </LinkButton>
            <LinkButton variant="outline" href="#/players" onClick={onLookRound} className="h-14 px-7!">
              {onLookRound ? "Look round first" : "Your players"}
            </LinkButton>
          </div>
        </div>
        <figure className="relative w-full max-w-[420px] border lg:w-[min(100%,calc((100svh-130px)*0.62))] lg:max-w-none lg:justify-self-end">
          {/* eslint-disable-next-line @next/next/no-img-element -- the static site has no server to resize it */}
          <img src={EXAMPLE_REPLY} width={900} height={1380} alt="A squash player at the moment of the hit, standing tall over a low ball. An orange line follows the front leg, which is nearly straight, a cyan arrow points down, and the words under it say: Bend your knees. Get down to it." className="h-auto w-full" />
          <figcaption className="absolute top-3 left-3 bg-black px-2.5 py-1.5">
            <Tag>EXAMPLE REPLY</Tag>
          </figcaption>
        </figure>
      </section>

      <section className="mx-auto w-full max-w-[1240px] px-(--ghost-gutter) pb-16">
        <ol className="grid border-t lg:grid-cols-3">
          {STEPS.map(([title, words], i) => (
            <li key={title} className="flex flex-col gap-2.5 border-b py-7 lg:border-b-0 lg:py-9 lg:not-first:border-l lg:not-first:pl-8 lg:not-last:pr-8">
              <span aria-hidden className={cn(DISPLAY, "text-[34px] leading-none text-(--faint)")}>
                {i + 1}
              </span>
              <h2 className="pt-1 text-[21px] leading-tight">{title}</h2>
              <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">{words}</p>
            </li>
          ))}
        </ol>
      </section>

      <section className="mx-auto flex w-full max-w-[1240px] flex-col gap-6 px-(--ghost-gutter) pb-16 lg:pb-24">
        <div className="flex max-w-[640px] flex-col gap-3">
          <Tag className="self-start">NEW · TENNIS</Tag>
          <h2 className={cn(DISPLAY, "text-[clamp(34px,9vw,48px)] leading-[1.05] text-balance")}>Find out what&apos;s losing them points.</h2>
          <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">
            You, or a parent at the side of the court, tap how each point ended. After the match you see which part of their game cost the most. Pick one fix, and the next match shows whether it costs them less.
          </p>
        </div>
        <div className="flex flex-col gap-2.5 sm:flex-row">
          <LinkButton href="#/match/new" className="h-14 px-7!">
            Tap a match in
          </LinkButton>
          {onLookRound && (
            <LinkButton variant="outline" href={`#/game/${SAMPLE_NAME}`} onClick={onLookRound} className="h-14 px-7!">
              See a made-up player&apos;s game
            </LinkButton>
          )}
        </div>
      </section>

      <section className="mx-auto grid w-full grid-cols-[minmax(0,1fr)] max-w-[1240px] gap-8 px-(--ghost-gutter) pb-16 lg:grid-cols-[1fr_1.4fr] lg:items-center lg:gap-20 lg:pb-24">
        <div className="flex flex-col items-start gap-6">
          <div className="flex flex-col gap-3">
            <h2 className={cn(DISPLAY, "text-[clamp(34px,9vw,48px)] leading-[1.05] text-balance")}>Then send them the lesson.</h2>
            <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">
              Your one cue in your own words, their swing before and after, the count, and what to practise until next time. Your phone makes it into a PDF, ready for WhatsApp.
            </p>
          </div>
          <LinkButton variant="outline" href={EXAMPLE_REPORT.pdf} target="_blank" className="h-14 px-7! max-sm:w-full">
            Open the whole example
          </LinkButton>
        </div>
        {/* A phone has room for one page. */}
        <figure className="grid min-w-0 items-start gap-4 sm:grid-cols-2">
          {/* eslint-disable-next-line @next/next/no-img-element -- the static site has no server to resize it */}
          <img src={EXAMPLE_REPORT.pages[0]} width={900} height={1843} loading="lazy" alt="Page 1 of a made-up player's lesson report, marked MOCK. What we worked on: Bend your front knee. Get down to it. Then the coach's own words: went well, watch for, next time. Under them the swing drawn before, in orange, and after, in cyan." className="h-auto w-full border" />
          {/* eslint-disable-next-line @next/next/no-img-element -- as above */}
          <img src={EXAMPLE_REPORT.pages[1]} width={900} height={954} loading="lazy" alt="Page 2, marked MOCK. The count, 14 of 40 then 25 of 40, and a chart of every count between." className="hidden h-auto w-full border sm:block" />
        </figure>
      </section>

      <section className="mx-auto flex w-full max-w-[1240px] flex-col gap-6 px-(--ghost-gutter) pb-16 lg:pb-24">
        <div className="flex max-w-[640px] flex-col gap-3">
          <Tag className="self-start">NEW · BEING TESTED</Tag>
          <h2 className={cn(DISPLAY, "text-[clamp(34px,9vw,48px)] leading-[1.05] text-balance")}>See what changed in the swing.</h2>
          <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">
            Open their video from before and one from after. Up to 12 hits in each are measured on your phone, and the two swings are laid over each other. Only changes bigger than their own swings vary are called.
          </p>
        </div>
        <LinkButton variant="outline" href="#/swing" className="h-14 self-start px-7! max-sm:w-full">
          Compare two swings
        </LinkButton>
        <a href="#/shots" className="ghost-inlineLink self-start">
          Or find just the backhands in a long practice video
        </a>
      </section>

      <section className="mx-auto flex w-full max-w-[1240px] flex-col gap-6 px-(--ghost-gutter) pb-16 lg:pb-24">
        <div className="flex max-w-[640px] flex-col gap-3">
          <Tag className="self-start">NEW · BEING TESTED</Tag>
          <h2 className={cn(DISPLAY, "text-[clamp(34px,9vw,48px)] leading-[1.05] text-balance")}>Send them a movement drill.</h2>
          <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">
            Pick the positions, the pace and the rest. Their phone calls each one out loud, for ghosting in squash or shadow footwork in tennis.
          </p>
        </div>
        <LinkButton variant="outline" href="#/ghosting" className="h-14 self-start px-7! max-sm:w-full">
          Set a drill
        </LinkButton>
      </section>

      <section className="mx-auto flex w-full max-w-[1240px] flex-col gap-6 px-(--ghost-gutter) pb-16 lg:pb-24">
        <div className="flex max-w-[640px] flex-col gap-3">
          <Tag className="self-start">NEW · BEING TESTED</Tag>
          <h2 className={cn(DISPLAY, "text-[clamp(34px,9vw,48px)] leading-[1.05] text-balance")}>Your cue, when you&apos;re not there.</h2>
          <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">
            Set one thing. The player stands their phone up and swings, and it says your words when they need them. Then it goes quiet, to see if they can do it alone.
          </p>
        </div>
        <LinkButton variant="outline" href="#/live" className="h-14 self-start px-7! max-sm:w-full">
          Set a live cue
        </LinkButton>
      </section>

      <section className="mx-auto grid w-full grid-cols-[minmax(0,1fr)] max-w-[1240px] gap-10 px-(--ghost-gutter) pb-16 lg:grid-cols-[1fr_1.4fr] lg:items-center lg:gap-20 lg:pb-24">
        <div className="flex flex-col gap-6">
          <div className="flex flex-col gap-3">
            <h2 className={cn(DISPLAY, "text-[clamp(34px,9vw,48px)] leading-[1.05] text-balance")}>One link for a whole team.</h2>
            <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">Put it in the group chat or on the noticeboard. Everyone counts the same shot, and films it on whatever they&apos;ve got.</p>
          </div>
          <div className="flex flex-col gap-2.5 sm:flex-row lg:flex-col lg:items-start xl:flex-row">
            <LinkButton href="#/new-team" className="h-14 px-7!">
              Set up a team
            </LinkButton>
            <LinkButton variant="outline" href="#/film" className="h-14 px-7!">
              Try it on a video
            </LinkButton>
          </div>
        </div>
        <div className="grid min-w-0 items-center gap-8 sm:grid-cols-[1fr_1.2fr] sm:gap-10">
          <KitPlan sport="squash" phones={3} className="max-w-[260px]" />
          <dl className="flex flex-col">
            {KITS.map(([k, v]) => (
              <div key={k} className="flex flex-col gap-1.5 border-t py-4 last:border-b">
                <dt className={cn(mono.label, "text-muted-foreground")}>{k}</dt>
                <dd className="text-[15px] leading-relaxed text-pretty">{v}</dd>
              </div>
            ))}
          </dl>
        </div>
      </section>

      <section className="mx-auto grid w-full grid-cols-[minmax(0,1fr)] max-w-[1240px] gap-8 px-(--ghost-gutter) pb-16 lg:grid-cols-[1fr_1.4fr] lg:items-center lg:gap-20 lg:pb-24">
        <div className="flex flex-col gap-3">
          <h2 className={cn(DISPLAY, "text-[clamp(34px,9vw,48px)] leading-[1.05] text-balance")}>Show new players the total.</h2>
          <p className="text-[15.5px] leading-relaxed text-(--soft)">Everyone who counts again goes into one picture to post, up or down. No names on it.</p>
        </div>
        <figure className="ghost-hud relative flex flex-col gap-8 p-6 sm:p-9">
          <figcaption className="flex items-start justify-between gap-4">
            <span className={cn(DISPLAY, "text-[30px] leading-[1.05] text-balance")}>{headline(TOTAL)}</span>
            <Tag tone="mock">MOCK</Tag>
          </figcaption>
          <Slopes total={TOTAL} />
          <p className="border-t pt-5 text-[15px] leading-relaxed text-(--soft)"><span className="text-foreground">{clearWords(TOTAL)}</span> {LINE_WORDS} {whoWords(TOTAL)}</p>
        </figure>
      </section>

      <section className="mx-auto grid w-full grid-cols-[minmax(0,1fr)] max-w-[1240px] gap-8 px-(--ghost-gutter) pb-16 lg:grid-cols-[1fr_1.4fr] lg:gap-20">
        <div className="flex flex-col gap-3">
          <h2 className={cn(DISPLAY, "text-[clamp(34px,9vw,48px)] leading-[1.05] text-balance")}>See who needs you this week.</h2>
          <p className="text-[15.5px] leading-relaxed text-(--soft)">Whose count is in, who is due a re-test, and who has gone quiet.</p>
        </div>
        <div className="flex flex-col gap-4">
          <div className="flex flex-col">
            {sortPlans(PLANS, NOW).map((p) => (
              <PlayerRow key={p.id} plan={p} now={NOW} />
            ))}
          </div>
          <MadeUp />
        </div>
      </section>

      <section className="mx-auto flex w-full max-w-[1240px] flex-col gap-4 px-(--ghost-gutter) pb-16">
        <div className="flex flex-col gap-3 border-t pt-7">
          <ByHand />
          <p className="max-w-[44em] text-[15px] leading-relaxed text-(--soft)">
            {BRAND} can find the hits in a video by their sound, though not in every hall, and not every soft shot. You or your player say which went In or Out, so every count is yours, in any sport where a shot is in or out. The names and counts stay on your phones and in the links you send each other, and a video never leaves the phone you open it on. There is no account and nothing is uploaded.
          </p>
          <LinkButton href="#/new" className="mt-3 h-14 self-start px-7! max-sm:w-full">
            Set up a player
          </LinkButton>
        </div>
        <div className="mt-8 flex flex-col gap-4 border-t pt-7">
          <p className="max-w-[44em] text-[15px] leading-relaxed text-(--soft)">Had players here before? Open the last link one of them sent you, or the copy you saved.</p>
          {bringBack}
        </div>
      </section>
      <Send to="coach" title="Know another coach?" />
      <Pages on="coach" />
    </div>
  );
}
