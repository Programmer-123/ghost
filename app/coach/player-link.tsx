"use client";

// What the player opens from their coach's link: the cue, where to aim, and a button to count their balls. A player on
// their own starts one step earlier, with how to film the swings their coach will answer. Their counts are kept on
// their own phone and go back to the coach as another link; their video goes in the chat, and never through this page.

import { useId, useState } from "react";
import { ArrowRight, Trash2 } from "lucide-react";
import { Summary, Tag } from "@/components/ghost/blocks";
import { Button, Input } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { aboutOf, filmingPath, spotOf } from "../filming/spots";
import { WherePlan, Words } from "../filming/where";
import { POSTING } from "../keep/on";
import { Sending, useUnsent } from "../keep/send";
import { BRAND } from "./brand";
import { AddLink } from "../install/add";
import { useApple, useInside } from "../install/phone";
import { Aim, BeforeAfter, ByHand, CountRows, CountsChart, Cue, DISPLAY, Label, LinkButton, MadeUp, PlanWords, SendBox } from "./bits";
import { Reach, canReach } from "./by";
import { FIELD, Field } from "./fix-fields";
import { LIMITS, PRACTICE_BALLS, TEST_BALLS, clean, encode, filmsToo, firstOf, justCounts, lastOf, nextRetest, practiceOf, stateOf, theirNext, type Kind, type Plan } from "./plan";
import { practiceNow } from "./practice";
import { NextPractice } from "./practice-view";
import { countMessage } from "./practice-words";
import { useLink } from "./use-page";
import { FILM_SWINGS, FILM_WORDS, VERDICT_WORDS, askMessage, capital, coachName, countWords, day, outcome, ownMessage, retestName, shotWords } from "./words";

type Props = {
  /** The plan with this phone's own counts in it. */
  plan: Plan;
  /** The plan as it came. */
  link: Plan;
  /** How many of its counts came in the link. */
  sent: number;
  /** Balls already tapped in a set of each kind that was left half done. */
  tapped: (kind: Kind) => number;
  now: number;
  onStart: (kind: Kind) => void;
  /** Counting it from their own video instead of tapping as they go. */
  onFilm: (kind: Kind) => void;
  /** This phone holds the team's list as well: a captain who plays. */
  captain?: boolean;
  /** Takes them off this phone. Missing until it has kept something of theirs. */
  onForget?: () => void;
  /** Their plans and counts, for a Home Screen icon to open (../install/carry). */
  icon: string;
};

/** How long their counts stay, in small print, and where they go when they go by themselves. */
function keeping(plan: Plan, inside: boolean, apple: boolean, itself: boolean): string {
  const [until, send] = plan.solo ? ["", ""] : [" until you send them", " So send each one when it's done."];
  const forgets = plan.solo ? "" : "an iPhone forgets a page you haven't opened for a week"; // a player with no coach is told that above, with a way round it
  const back = inside ? "" : plan.team ? " Your team's link brings you back here, on this phone." : " Keep the link: it brings you back here.";
  return POSTING && itself
    ? `Each count you finish goes to ${coachName(plan)} by itself, locked so that nobody else can read it, us included. It stays on this phone too${!inside ? `, but ${forgets}` : apple ? ", until you delete the icon" : ""}.${back}`
    : inside
      ? `Your counts stay on this phone${until}${apple ? ", and deleting the icon deletes them" : ""}.${send}`
      : `Your counts stay on this phone${until}${forgets && `, and ${forgets}`}.${send}${back}`;
}

export function PlayerLink({ plan, link: came, sent, tapped, now, onStart, onFilm, captain = false, onForget, icon }: Props) {
  const link = useLink();
  const unsent = useUnsent(plan, came);
  const [inside, apple] = [useInside(), useApple()];
  const next = theirNext(plan, now);
  const test = next === "first" || next === "retest";
  const latest = plan.remote ? lastOf(plan) : practiceOf(plan).at(-1);
  const due = nextRetest(plan);
  const itself = !captain && unsent !== null; // their counts go to their coach by themselves
  const waiting = itself ? unsent : plan.counts.length - sent;
  const coach = coachName(plan);
  const only = justCounts(plan);
  // They count this one with their coach, so the first thing to do is fix a time.
  const ring = !plan.remote && stateOf(plan, now) === "retest" && canReach(plan);
  const step = next === "practice" ? practiceNow(plan) : null;
  // With no cue to put at the top: what to do now, and what it's for.
  const [title, why] = only
    ? next === "first"
      ? [`Count ${TEST_BALLS}.`, plan.solo ? "How many go in? That's the number to beat." : `How many go in? ${capital(coach)} gets the number when you ${itself ? "finish" : "send it"}.`]
      : next === "retest"
        ? [`Count ${TEST_BALLS} again.`, "Same shot, same target. See if it moved."]
        : plan.solo && outcome(plan)?.means === "up"
          ? ["It moved.", due === null ? "Pick your next shot whenever you like." : `Count ${TEST_BALLS} again around ${day(due)}, to see if it stuck.`]
          : ["Now move it.", `${due === null ? "" : `You count ${TEST_BALLS} again around ${day(due)}. `}Practise in between, and count ${PRACTICE_BALLS} whenever you want to know how it's going.`]
    : next === "first"
      ? [`Film ${FILM_SWINGS}. Count ${TEST_BALLS}.`, `${capital(coach)} will watch your video and send you the one thing to work on.`]
      : waiting > 0 && !itself // the count says how it's getting on, further down
        ? [`Send it to ${coach}.`, "Your count first, then your video. They'll send you back one thing to work on."]
        : [`Over to ${coach}.`, "They'll watch your video and send you one thing to work on. Open the new link when it comes."];
  return (
    <>
      <div className="mx-auto grid w-full max-w-[1240px] flex-1 grid-cols-[minmax(0,1fr)] content-start gap-10 px-(--ghost-gutter) pt-6 pb-12 lg:grid-cols-2 lg:gap-x-20">
        <div className="flex min-w-0 flex-col gap-6">
          <div className="flex flex-col gap-4">
            <Label>
              {plan.solo ? `Your ${shotWords(plan)}` : `${plan.player ? `${plan.player}, from ` : "From "}${coach}`}
            </Label>
            {plan.cue ? (
              <>
                <h1 className="sr-only">Your one thing to work on</h1>
                <Cue plan={plan} className="text-[clamp(42px,12vw,68px)]!" />
              </>
            ) : (
              <h1 className={cn(DISPLAY, "text-[clamp(44px,12.4vw,72px)] leading-none text-balance")}>{title}</h1>
            )}
            {!plan.cue && <p className="text-[16px] leading-relaxed text-pretty text-(--soft)">{why}</p>}
          </div>
          {plan.sample && <MadeUp />}
          {ring && (
            <section className="flex flex-col gap-4 border-t pt-6">
              <h2 className="text-[21px] leading-tight">{retestName(plan)} with {coach} is due.</h2>
              <Reach plan={plan} />
            </section>
          )}
          {plan.solo && <Moved plan={plan} />}
          {latest && itself && (
            <Sending plan={plan} link={came} coach={coach} message={countMessage(plan, latest, link("counts", encode(plan)))} to={plan.by?.phone} after={filmsToo(plan) && latest.kind !== "practice" ? `Then send ${coach} your video in your usual chat.` : undefined} />
          )}
          {!plan.solo && latest && !itself && waiting > 0 && next !== "retest" && ( // the re-test's link will hold every count before it
            <section className="flex flex-col gap-4">
              {(plan.cue || only) && <h2 className={cn(DISPLAY, "text-[30px] leading-tight")}>{captain ? "Put it on the team's list." : `Send it to ${coach}.`}</h2>}
              {captain ? (
                <OntoTheList plan={plan} />
              ) : (
                <>
                  <SendBox text={countMessage(plan, latest, link("counts", encode(plan)))} label="Send my count" to={plan.by?.phone} />
                  {plan.team && <WhereToSend coach={coach} known={Boolean(plan.by?.phone)} again />}
                </>
              )}
              {plan.cue && filmsToo(plan) && latest.kind !== "practice" && <p className="text-[14px] leading-relaxed text-(--soft)">Then send your video in the same chat.</p>}
            </section>
          )}
          {test && filmsToo(plan) && <HowToFilm plan={plan} again={next === "retest"} />}
          {step ? (
            <>
              <NextPractice plan={plan} now={step} />
              <section className="flex flex-col gap-3">
                <Label>What the re-test is</Label>
                <PlanWords plan={{ ...plan, drill: "" }} />
              </section>
            </>
          ) : (
            <>
              <Aim plan={plan} />
              <PlanWords plan={plan} />
            </>
          )}
          {plan.solo && latest && <AskCoach plan={plan} />}
        </div>
        <div className="flex min-w-0 flex-col gap-8">
          {next && (
            <section className="flex flex-col gap-5">
              <h2 className="text-[21px] leading-tight">
                {next === "retest" ? `Time to count ${TEST_BALLS} again.` : test ? (filmsToo(plan) ? `Then count ${TEST_BALLS} balls.` : `Count your first ${TEST_BALLS} balls.`) : step ? `Count ${PRACTICE_BALLS} at the end.` : only ? `${PRACTICE_BALLS} balls, whenever you like.` : `${PRACTICE_BALLS} balls, twice a week.`}
                {!test && due !== null && (
                  <>
                    {" "}
                    <span className="inline-block text-(--soft)">{plan.remote ? `${retestName(plan)} around ${day(due)}.` : `${retestName(plan)} with ${coach} around ${day(due)}.`}</span>
                  </>
                )}
              </h2>
              <p className="text-[15.5px] leading-relaxed text-(--soft)">Tap In or Out for each ball as you go, or give your phone to whoever is hitting with you. Or film it, on one phone or several, and mark the balls after.{test && filmsToo(plan) && " That's a second clip."} Don&apos;t skip the bad ones: the number only helps if it&apos;s honest.{itself && ` When you finish, it goes to ${coach}.`}</p>
              {firstOf(plan) && <CountsChart plan={plan} now={now} />}
            </section>
          )}
          {plan.counts.length > 0 && (
            <section className="flex flex-col gap-5">
              <CountRows plan={plan} />
              <ByHand />
            </section>
          )}
          {!ring && !captain && canReach(plan) && (
            <section className="flex flex-col gap-4">
              <Label>Your coach</Label>
              <Reach plan={plan} />
            </section>
          )}
          {plan.solo && waiting > 0 && !inside && (
            <section className="flex flex-col gap-4">
              <h2 className="text-[21px] leading-tight">Don&apos;t lose it.</h2>
              <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">An iPhone forgets a page you haven&apos;t opened for a week. Send yourself this link: it has your counts in it.</p>
              <SendBox text={ownMessage(plan, link("plan", encode(plan)))} label="Send it to myself" />
            </section>
          )}
          <div className="flex flex-col gap-1">
            <p className="text-[13px] leading-relaxed text-muted-foreground">{keeping(plan, inside, apple, itself)}</p>
            <AddLink icon={icon} />
            {onForget && <Forget coach={plan.solo ? null : coach} unsent={waiting} onForget={onForget} />}
          </div>
        </div>
      </div>
      {next && (
        <div className="sticky bottom-0 z-10 border-t bg-black px-(--ghost-gutter) pt-3 pb-[max(12px,env(safe-area-inset-bottom))]">
          <div className="flex gap-2.5 sm:max-w-md">
            <Button onClick={() => onStart(next)} className={STICKY}>
              {countWords(next, tapped(next))}
            </Button>
            <Button variant="outline" onClick={() => onFilm(next)} className={STICKY}>
              Count from video
            </Button>
          </div>
        </div>
      )}
    </>
  );
}

/** A player on their own has nobody to send them the result, so it's here. */
function Moved({ plan }: { plan: Plan }) {
  const o = outcome(plan);
  if (!o) return null;
  return (
    <section aria-label="Before and after" className="flex flex-col gap-5 border-t pt-6">
      <BeforeAfter plan={plan} />
      <p className="text-[16.5px] leading-relaxed text-pretty">{VERDICT_WORDS[o.means]}</p>
      <LinkButton variant="outline" href={`#result=${encode(plan)}`} className="self-start">
        See it on one card
      </LinkButton>
    </section>
  );
}

/** From a player's own count to a coach's list: the link opens the count, and the coach can take them on from there. */
function AskCoach({ plan }: { plan: Plan }) {
  const link = useLink();
  const id = useId();
  const [name, setName] = useState(plan.player);
  const player = clean(name, LIMITS.name);
  const last = lastOf(plan);
  if (!last) return null;
  return (
    <details className="border-t">
      <Summary>Ask a coach what to fix</Summary>
      <div className="flex flex-col gap-4 pt-1 pb-4">
        <Field id={id} label="Your first name">
          <Input id={id} value={name} maxLength={LIMITS.name} autoComplete="given-name" autoCapitalize="words" className={FIELD} onChange={(e) => setName(e.target.value)} />
        </Field>
        {player && <SendBox text={askMessage({ ...plan, player }, last, link("counts", encode({ ...plan, player })))} label="Send it to a coach" />}
      </div>
    </details>
  );
}

/** One of the two buttons at the foot of the screen. On a small phone its words take two lines and stay inside it. */
const STICKY = "h-14 min-w-0 flex-1 px-2! text-[12px]! leading-snug whitespace-normal! text-balance";

/** Their name and counts off this phone, on a second tap. */
function Forget({ coach, unsent, onForget }: { /** Null for a player on their own. */ coach: string | null; unsent: number; onForget: () => void }) {
  const [sure, setSure] = useState(false);
  return (
    <>
      <Button variant="ghost" className="self-start px-0!" onBlur={() => setSure(false)} onClick={() => (sure ? onForget() : setSure(true))}>
        <Trash2 aria-hidden /> {sure ? "Tap again to remove" : coach === null ? "Remove this shot" : "Remove me from this phone"}
      </Button>
      <p role="status" className="text-[14px] leading-relaxed text-(--soft)">
        {sure && (coach === null ? "This shot and its counts go from here. A link you've sent, to yourself or a coach, still has them." : unsent > 0 ? `Your name and counts go from here. ${capital(coach)} won't have the ones you haven't sent.` : `Your name and counts go from here. Any you've sent stay with ${coach}.`)}
      </p>
    </>
  );
}

/** What a player sees once they have taken themselves, or a shot of their own, off this phone. */
export function Gone({ shot }: { shot: boolean }) {
  return (
    <div className="mx-auto flex w-full max-w-[640px] flex-1 flex-col justify-center gap-5 px-(--ghost-gutter) py-16">
      <h1 className={cn(DISPLAY, "text-[clamp(36px,10vw,56px)] leading-[1.02]")}>{shot ? "That shot's off this phone." : "You're off this phone."}</h1>
      <p className="text-[16px] leading-relaxed text-(--soft)">
        {shot ? "Its counts are gone from it too. Any you sent are still in your chat, and with whoever you sent them to." : "Your name and your counts are gone from it. Any you sent are still in your chat, and with your coach or captain. Ask them to remove you too, if you want that."}
      </p>
      <LinkButton variant="outline" href="#" className="self-start">
        {shot ? "Carry on" : `What is ${BRAND}?`}
      </LinkButton>
    </div>
  );
}

/** For a captain who plays: their own count, straight onto the list this phone keeps, with nobody to send it to. */
export const OntoTheList = ({ plan }: { plan: Plan }) => (
  <LinkButton href={`#counts=${encode(plan)}`} className="h-14">
    Add my count
  </LinkButton>
);

/** Where a team's count goes, for a player who scanned the code and has no chat with the captain. */
export const WhereToSend = ({ coach, known = false, again = false }: { coach: string; /** The button opens their chat. */ known?: boolean; /** They may have sent it before: the page can't know. */ again?: boolean }) => (
  <p className="text-[14px] leading-relaxed text-(--soft)">
    {!known && <>Straight to {coach}, or in the team&apos;s chat if you don&apos;t have their number.</>}
    {again && " Sent it already? Carry on."}
  </p>
);

/** What the coach needs from the video: one spot for this shot, the same one both times. */
function HowToFilm({ plan, again }: { plan: Plan; again: boolean }) {
  const about = aboutOf(plan), spot = spotOf(about);
  const rows: [string, string][] = [["Where", spot.where], ["How far", `${spot.steps} away, so you fill about half the height of the picture, feet and all.`], ...FILM_WORDS.slice(0, again ? 1 : 2)];
  return (
    <section className="flex flex-col gap-3">
      <h2 className="text-[21px] leading-tight">{again ? `Film ${FILM_SWINGS} again first, from the same spot.` : `First, film ${FILM_SWINGS} swings.`}</h2>
      <WherePlan about={about} court={plan.aim.on === "court" ? { aim: plan.aim, hand: plan.hand } : undefined} className="my-2 max-w-[230px]" />
      <Words rows={rows} />
      <a href={`#${filmingPath(about)}`} className="ghost-inlineLink self-start">
        What the phone should see <ArrowRight aria-hidden className="size-4" />
      </a>
      <p className="text-[14px] leading-relaxed text-(--soft)">Under 18? Ask a parent before you film or send a video.</p>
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
