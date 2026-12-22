"use client";

// What someone sees who has never heard of Regroove: what it is in a sentence, an example to try, and a door each for a
// coach, a player and a team. Everything said here is true of the site today.

import { ArrowDown, Plus } from "lucide-react";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { BRAND } from "../coach/brand";
import { LinkButton, RowLink } from "../coach/bits";
import { TEST_BALLS, encode, lastOf, nextRetest, type Plan, type Store } from "../coach/plan";
import { capital, coachName, day, shotWords } from "../coach/words";
import { HEADING, LEAD, TITLE, WRAP } from "./look";
import { KEPT_HREF, pageHref, type PageId } from "./pages";
import { Pages, Send } from "./share";
import { Try } from "./try-it";

const DOORS: [PageId, string, string][] = [
  ["coach", "I coach", "Show your players if it's working."],
  ["play", "I play", "Count one shot now, and again in two weeks."],
  ["team", "I run a team", "One link, and everyone counts."],
];

const ASKED: [q: string, a: string, more?: string | null][] = [
  ["What is it, exactly?", `A web page that keeps score of one shot. You say what counts as in, count ${TEST_BALLS}, work on one thing, and count ${TEST_BALLS} again.`],
  ["Who decides what went in?", `You do. Tap In or Out as you hit. Or film it: ${BRAND} finds the hits by their sound, and you say In or Out. It doesn't follow the ball, and it never guesses a number.`],
  ["How does it know what's luck?", `Hit ${TEST_BALLS} balls twice and the count moves a little by itself. ${BRAND} only calls it up when a gap that size is rarely luck. That says the shot changed. It can't prove why.`],
  ["Which sports?", "Any shot you can call in or out. Squash targets are drawn on a court. For tennis, golf and the rest, you write the target in your own words."],
  ["Where do videos and names go?", "A video never leaves the phone you open it on. Names and counts stay in your browser and in the links you send each other.", KEPT_HREF],
  ["What does it cost?", "Nothing. It's being tested, and it's free to use while it is. There's nothing to sign up for."],
  ["Who's behind it?", "Made by aryan, a squash player at Imperial College London."], // aryan's choice of words, 22 December 2026
  ["What do I need?", "A phone. A second phone or an Apple Watch adds more, but you can start without either."],
];

/** Where a plan came from or, when it's their own, where it's got to. */
function standing(p: Plan): string {
  if (!p.solo) return `from ${p.team ? p.team.name : coachName(p)}`;
  const [last, due] = [lastOf(p), nextRetest(p)];
  return last ? `${last.hit} of ${last.of}${due === null ? "" : `, count again ${day(due)}`}` : "not counted yet";
}

/** A player's own plans on this phone, so the plain address takes them back to it. */
export function PickUp({ mine }: { mine: Store }) {
  const plans = mine.plans.filter((p) => !p.ended).slice(-3).reverse();
  if (plans.length === 0) return null;
  return (
    <section aria-label="Pick up where you left off" className={cn(WRAP, "pt-2 pb-4")}>
      <div className="flex flex-col">
        {plans.map((p) => (
          // Without the counts: this phone has them, and a link that holds them says the coach has been sent them.
          <RowLink key={p.id} href={`#plan=${encode({ ...p, counts: [] })}`} className="min-h-14! py-2.5!">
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

export function Front({ mine }: { mine: Store }) {
  return (
    <div className="flex flex-col">
      <PickUp mine={mine} />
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
        <div id={TRY} className="mx-auto w-full max-w-[560px] scroll-mt-3 lg:mr-0 lg:w-[min(100%,calc((100svh-420px)*1.2))] lg:min-w-[440px]">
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
                    <a href={more} className="text-foreground underline underline-offset-4">What stays on your phone</a>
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
