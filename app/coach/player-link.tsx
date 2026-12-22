"use client";

// What the player opens from their coach's link: the cue, where to aim, and a button to count their balls. A player on
// their own starts one step earlier, with how to film the swings their coach will answer. Their counts are kept on
// their own phone and go back to the coach as another link; their video goes in the chat, and never through this page.

import { Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { aboutOf, filmingPath, spotOf } from "../filming/spots";
import { WherePlan, Words } from "../filming/where";
import { BRAND } from "./brand";
import { Aim, ByHand, CountRows, CountsChart, Cue, DISPLAY, Label, LinkButton, MadeUp, PlanWords, SendBox } from "./bits";
import { PRACTICE_BALLS, TEST_BALLS, ballsFor, encode, filmsToo, firstOf, lastOf, nextRetest, practiceOf, theirNext, type Kind, type Plan } from "./plan";
import { useLink } from "./use-page";
import { FILM_SWINGS, FILM_WORDS, capital, coachName, countMessage, day, retestName } from "./words";

type Props = {
  /** The plan with this phone's own counts in it. */
  plan: Plan;
  /** How many of its counts came in the link. */
  sent: number;
  now: number;
  onStart: (kind: Kind) => void;
  /** Counting it from their own video instead of tapping as they go. */
  onFilm: (kind: Kind) => void;
};

export function PlayerLink({ plan, sent, now, onStart, onFilm }: Props) {
  const link = useLink();
  const next = theirNext(plan, now);
  const test = next === "first" || next === "retest";
  const latest = plan.remote ? lastOf(plan) : practiceOf(plan).at(-1);
  const due = nextRetest(plan);
  const waiting = plan.counts.length - sent;
  const coach = coachName(plan);
  return (
    <>
      <div className="mx-auto grid w-full max-w-[1240px] flex-1 grid-cols-[minmax(0,1fr)] content-start gap-10 px-(--ghost-gutter) pt-6 pb-12 lg:grid-cols-2 lg:gap-x-20">
        <div className="flex min-w-0 flex-col gap-6">
          <div className="flex flex-col gap-4">
            <Label>
              {plan.player ? `${plan.player}, from ` : "From "}
              {coach}
            </Label>
            {plan.cue ? (
              <>
                <h1 className="sr-only">Your one thing to work on</h1>
                <Cue plan={plan} className="text-[clamp(42px,12vw,68px)]!" />
              </>
            ) : (
              <h1 className={cn(DISPLAY, "text-[clamp(44px,12.4vw,72px)] leading-none text-balance")}>{next === "first" ? `Film ${FILM_SWINGS}. Count ${TEST_BALLS}.` : waiting > 0 ? `Send it to ${coach}.` : `Over to ${coach}.`}</h1>
            )}
            {!plan.cue && (
              <p className="text-[16px] leading-relaxed text-pretty text-(--soft)">
                {next === "first" ? `${capital(coach)} will watch your video and send you the one thing to work on.` : waiting > 0 ? "Your count first, then your video. They'll send you back one thing to work on." : "They'll watch your video and send you one thing to work on. Open the new link when it comes."}
              </p>
            )}
          </div>
          {plan.sample && <MadeUp />}
          {latest && waiting > 0 && (
            <section className="flex flex-col gap-4">
              {plan.cue && <h2 className={cn(DISPLAY, "text-[30px] leading-tight")}>Send it to {coach}.</h2>}
              <SendBox text={countMessage(plan, latest, link("counts", encode(plan)))} label="Send my count" />
              {plan.cue && filmsToo(plan) && latest.kind !== "practice" && <p className="text-[14px] leading-relaxed text-(--soft)">Then send your video in the same chat.</p>}
            </section>
          )}
          {test && filmsToo(plan) && <HowToFilm plan={plan} again={next === "retest"} />}
          <Aim plan={plan} />
          <PlanWords plan={plan} />
        </div>
        <div className="flex min-w-0 flex-col gap-8">
          {next && (
            <section className="flex flex-col gap-5">
              <h2 className="text-[21px] leading-tight">
                {next === "retest" ? `Time to count ${TEST_BALLS} again.` : test ? (filmsToo(plan) ? `Then count ${TEST_BALLS} balls.` : `Count your first ${TEST_BALLS} balls.`) : `${PRACTICE_BALLS} balls, twice a week.`}
                {!test && due !== null && <span className="text-(--soft)">{plan.remote ? ` ${retestName(plan)} around ${day(due)}.` : ` ${retestName(plan)} with ${coach} around ${day(due)}.`}</span>}
              </h2>
              <p className="text-[15.5px] leading-relaxed text-(--soft)">Tap In or Out for each ball as you go, or give your phone to whoever is hitting with you. Or film it, on one phone or several, and mark the balls after.{test && filmsToo(plan) && " That's a second clip."} Don&apos;t skip the bad ones: the number only helps if it&apos;s honest.</p>
              {firstOf(plan) && <CountsChart plan={plan} now={now} />}
            </section>
          )}
          {plan.counts.length > 0 && (
            <section className="flex flex-col gap-5">
              <CountRows plan={plan} />
              <ByHand />
            </section>
          )}
          <p className="text-[13px] leading-relaxed text-muted-foreground">Your counts stay on this phone until you send them. {plan.team ? "Your team's link brings you back here, on this phone." : "Keep the link: it brings you back here."}</p>
        </div>
      </div>
      {next && (
        <div className="sticky bottom-0 z-10 border-t bg-black px-(--ghost-gutter) pt-3 pb-[max(12px,env(safe-area-inset-bottom))]">
          <div className="flex gap-2.5 sm:max-w-md">
            <Button onClick={() => onStart(next)} className="h-14 min-w-0 flex-1 text-[12px]!">
              Count {ballsFor(next)} balls
            </Button>
            <Button variant="outline" onClick={() => onFilm(next)} className="h-14 min-w-0 flex-1 text-[12px]!">
              Count from video
            </Button>
          </div>
        </div>
      )}
    </>
  );
}

/** What the coach needs from the video, and a check that it can be read before it's sent. */
function HowToFilm({ plan, again }: { plan: Plan; again: boolean }) {
  const about = aboutOf(plan), spot = spotOf(about);
  const rows: [string, string][] = [["Where", spot.where], ["How far", `${spot.steps} away, so you fill about half the height of the picture, feet and all.`], ...FILM_WORDS.slice(0, again ? 1 : 2)];
  return (
    <section className="flex flex-col gap-3">
      <h2 className="text-[21px] leading-tight">{again ? `Film ${FILM_SWINGS} again first, from the same spot.` : `First, film ${FILM_SWINGS} swings.`}</h2>
      <WherePlan about={about} court={plan.aim.on === "court" ? { aim: plan.aim, hand: plan.hand } : undefined} className="my-2 max-w-[230px]" />
      <Words rows={rows} />
      <LinkButton variant="outline" href={`#${filmingPath(about)}`} className="self-start">
        Check my video
      </LinkButton>
    </section>
  );
}

/** A link that can't be read: cut short by an app, or not one of ours. */
export function BadLink() {
  return (
    <div className="mx-auto flex w-full max-w-[640px] flex-1 flex-col justify-center gap-5 px-(--ghost-gutter) py-16">
      <Tag tone="error">LINK NOT READ</Tag>
      <h1 className={cn(DISPLAY, "text-[clamp(36px,10vw,56px)] leading-[1.02]")}>This link is cut short.</h1>
      <p className="text-[16px] leading-relaxed text-(--soft)">Some apps shorten long links. Ask for it again, and open it straight from the message.</p>
      <LinkButton variant="outline" href="#" className="self-start">
        What is {BRAND}?
      </LinkButton>
    </div>
  );
}
