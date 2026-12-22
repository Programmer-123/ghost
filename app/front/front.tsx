"use client";

// What someone sees who has never heard of Regroove: what it is in a sentence, an example to try, and a door each for a
// coach, a player and a team. Everything said here is true of the site today.

import { ArrowDown, Plus } from "lucide-react";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { BRAND } from "../coach/brand";
import { KEEPING, POSTING } from "../keep/on";
import { LinkButton, RowLink } from "../coach/bits";
import { TEST_BALLS, type Plan, type Store } from "../coach/plan";
import { capital, shotWords } from "../coach/words";
import { HEADING, LEAD, TITLE, WRAP } from "./look";
import { KEPT_HREF, pageHref, type PageId } from "./pages";
import { pickUps, standing } from "./pick-up";
import { Pages, Send } from "./share";
import { Try } from "./try-it";

const DOORS: [PageId, string, string][] = [
  ["coach", "I coach", "Show your players if it's working."],
  ["play", "I play", "Count one shot now, and again in two weeks."],
  ["team", "I run a team", "One link, and everyone counts."],
];

const ASKED: [q: string, a: string, more?: [words: string, href: string] | null][] = [
  ["What is it, exactly?", `A web page that keeps score of one shot. You say what counts as in, count ${TEST_BALLS}, work on one thing, and count ${TEST_BALLS} again.`],
  ["Who decides what went in?", `You do. Tap In or Out as you hit. Or film it: ${BRAND} listens for the hits, and you say In or Out. In a loud hall, or for soft shots, you mark them as the video plays. It doesn't follow the ball, and it never guesses a number.`],
  ["How does it know what's luck?", `Hit ${TEST_BALLS} balls twice and the count moves a little by itself. ${BRAND} only calls it up when a gap that size is rarely luck. That says the shot changed. It can't prove why.`],
  ["Which sports?", "Any shot you can call in or out. Squash targets are drawn on a court. For tennis, golf and the rest, you write the target in your own words."],
  ["Where do videos and names go?", "A video never leaves the phone you open it on. Names and counts stay in your browser and in the links you send each other." + (POSTING ? " A coach can save theirs to use on another phone, and then their players' counts go to them by themselves. It's all locked so that only they can read it." : KEEPING ? " A coach can save theirs to use on another phone, locked so that only they can read them." : ""), KEPT_HREF ? [KEEPING ? "Privacy" : "What stays on your phone", KEPT_HREF] : null],
  ["Does it work with no signal?", "Yes, once you've opened it with some. It counts and saves on the phone, and you send the count when you're back in range.", ["Put it on your Home Screen", "#/app"]],
  ["What does it cost?", "Nothing. It's being tested, and it's free to use while it is. " + (KEEPING ? "You don't have to sign up for anything." : "There's nothing to sign up for.")],
  ["Who's behind it?", "Made by aryan, a squash player at Imperial College London."], // aryan's choice of words, 22 December 2026
  ["What do I need?", "A phone. A second phone or an Apple Watch adds more, but you can start without either."],
];

/** What this phone already has: a coach's players, and a player's own plans. */
export function PickUp({ mine, seen, waiting = null }: { mine: Store; /** The plan opened last. */ seen: Plan | null; /** How many players need this coach. Null on a phone that isn't a coach's. */ waiting?: number | null }) {
  const plans = pickUps(mine, seen);
  if (plans.length === 0 && waiting === null) return null;
  const row = "min-h-14! py-2.5!";
  return (
    <section aria-label="Pick up where you left off" className={cn(WRAP, "pt-2 pb-4")}>
      <div className="flex flex-col">
        {waiting !== null && (
          <RowLink href="#/players" className={row}>
            <span className="text-[16px]">
              Your players {waiting > 0 && <span className="text-(--soft)">{waiting === 1 ? "1 needs you" : `${waiting} need you`}</span>}
            </span>
          </RowLink>
        )}
        {plans.map(({ plan: p, href }) => (
          <RowLink key={p.id} href={href} className={row}>
            <span className="text-[16px]">
              {capital(shotWords(p))} <span className="text-(--soft)">{standing(p)}</span>
            </span>
          </RowLink>
        ))}
      </div>
    </section>
  );
}

const TRY = "try";
export const toTry = () => document.getElementById(TRY)?.scrollIntoView({ block: "start" });

export function Front({ mine, seen, waiting }: { mine: Store; seen: Plan | null; waiting: number | null }) {
  return (
    <div className="flex flex-col">
      <PickUp mine={mine} seen={seen} waiting={waiting} />
      <div className={cn(WRAP, "grid grid-cols-[minmax(0,1fr)] gap-10 pt-5 pb-16 lg:min-h-[calc(100svh-64px)] lg:grid-cols-[1.08fr_1fr] lg:items-center lg:gap-20 lg:py-8")}>
        <section className="flex min-w-0 flex-col gap-5 lg:gap-7">
          <h1 className={TITLE}>Is your practice working?</h1>
          <p className={LEAD}>
            {BRAND} is a page on your phone that counts one shot before and after you work on it. It tells you if the number moved, or if it could just be luck.
          </p>
          <Button onClick={toTry} className="h-14 px-7! sm:self-start lg:hidden">
            Try it, 30 seconds <ArrowDown aria-hidden />
          </Button>
          <nav aria-label="Who are you?" className="flex flex-col">
            {DOORS.map(([page, who, why]) => (
              <RowLink key={page} href={pageHref(page)} className="min-h-16! py-2.5!">
                <span className="flex flex-col gap-0.5">
                  <span className="text-[20px] leading-tight">{who}</span>
                  <span className="text-[14.5px] text-(--soft)">{why}</span>
                </span>
              </RowLink>
            ))}
          </nav>
        </section>
        <div id={TRY} className="mx-auto w-full max-w-[560px] lg:mr-0 lg:w-[min(100%,calc((100svh-420px)*1.2))] lg:min-w-[440px]">
          <Try
            after={
              <div className="grid grid-cols-3 gap-2">
                {(["coach", "play", "team"] as const).map((page, i) => (
                  <LinkButton key={page} variant={i ? "outline" : "default"} href={pageHref(page)} className="h-13 min-w-0 px-1! text-[10px]! leading-snug tracking-[0.06em]! text-center whitespace-normal! text-balance">
                    {DOORS[i][1]}
                  </LinkButton>
                ))}
              </div>
            }
          />
        </div>
      </div>

      <section className={cn(WRAP, "grid grid-cols-[minmax(0,1fr)] gap-8 pb-16 lg:grid-cols-[1fr_1.4fr] lg:gap-20 lg:pb-24")}>
        <h2 className={HEADING}>Before you ask.</h2>
        <div className="flex flex-col">
          {ASKED.map(([q, a, more]) => (
            <details key={q} className="group border-t last:border-b">
              <summary className="flex min-h-15 cursor-pointer list-none items-center justify-between gap-4 text-[17.5px] [&::-webkit-details-marker]:hidden">
                {q}
                <Plus aria-hidden className="size-4 shrink-0 text-muted-foreground transition-transform group-open:rotate-45" />
              </summary>
              <p className="max-w-[42em] pb-5 text-[15.5px] leading-relaxed text-pretty text-(--soft)">
                {a}
                {more && (
                  <>
                    {" "}
                    <a href={more[1]} className="text-foreground underline underline-offset-4">{more[0]}</a>
                  </>
                )}
              </p>
            </details>
          ))}
        </div>
      </section>

      <Send />
      <Pages on="front" />
    </div>
  );
}
