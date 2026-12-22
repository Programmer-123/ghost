"use client";

// One player, for the coach: what to do next first, then every count, then the plan as the player sees it.

import { useState, type ReactNode } from "react";
import { ArrowRight, CalendarCheck, FileText, Grid3x3, Pencil, PersonStanding, Share2, Trash2, Video } from "lucide-react";
import { Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { Aim, BeforeAfter, ByHand, CountRows, CountsChart, Cue, DISPLAY, Label, LinkButton, MadeUp, PlanWords, SendBox } from "./bits";
import { Back } from "./menu";
import { PRACTICE_BALLS, TEST_BALLS, adding, encode, filmsToo, firstOf, justCounts, stateOf, tapped, type Count, type Kind, type Lesson, type Plan, type Store } from "./plan";
import { PracticeSteps } from "./practice-view";
import { AnotherSet } from "./sets";
import { useLink } from "./use-page";
import { STATE_WORDS, VERDICT_WORDS, countWords, day, lineFor, nextWords, nudge, outcome, planMessage, plannedFor, retestName, shotWords, who } from "./words";

export function PlayerScreen({ plan, store, now, news, onPlan, onDrop, onDropCount }: { plan: Plan; /** Where a set left half done is kept. */ store: Store; now: number; /** Counts that have just come in from their link. */ news: number; onPlan: (p: Plan) => void; onDrop: () => void; /** One count taken out. */ onDropCount: (c: Count) => void }) {
  const [sure, setSure] = useState(false);
  const link = useLink();
  const state = stateOf(plan, now);
  const o = outcome(plan);
  const add = adding(plan, now);
  const result = o && (state === "waiting" || state === "done" || state === "more"); // the result is what the top of the page is about
  const here = `#/p/${plan.id}`;
  const url = link("plan", encode(plan));
  const begin = (kind: Kind, words: string, more = false) => {
    const n = tapped(store, plan.id, kind, more);
    return n ? countWords(kind, n) : words;
  };
  const another = <AnotherSet plan={plan} now={now} url={url} words={add ? begin(add, countWords(add, 0, true), true) : ""} />;
  return (
    <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-10 px-(--ghost-gutter) pt-2 pb-12">
      <header className="flex flex-col gap-3">
        <Back href={plan.team ? `#/team/${plan.team.id}` : "#/players"}>{plan.team ? plan.team.name : "Players"}</Back>
        {news > 0 && (
          <p role="status">
            <Tag tone="you">{news === 1 ? "1 NEW COUNT" : `${news} NEW COUNTS`}</Tag>
          </p>
        )}
        <h1 className={cn(DISPLAY, "text-[clamp(48px,14vw,84px)] leading-[0.95] wrap-anywhere")}>{who(plan)}</h1>
        <p className="flex flex-wrap items-baseline gap-x-3 gap-y-1.5 text-[15px] text-(--soft)">
          {shotWords(plan)} <Tag tone="plain">{STATE_WORDS[state]}</Tag>
        </p>
        {plan.sample && <MadeUp className="mt-2" />}
      </header>

      <div className="grid grid-cols-[minmax(0,1fr)] gap-12 lg:grid-cols-2 lg:gap-x-20">
        <div className="flex min-w-0 flex-col gap-10">
          <section aria-label="What to do next" className="flex flex-col gap-5">
            {state === "fix" && (
              <>
                <Next title={`What's the one fix for ${who(plan)}?`}>{lineFor(plan, now)}. Open their video, stop on the moment that matters, and draw on it.</Next>
                <LinkButton href={`${here}/reply`} className="h-14">
                  Open their video
                </LinkButton>
                <LinkButton variant="outline" href={`${here}/edit`}>
                  Just write it
                </LinkButton>
              </>
            )}
            {state === "start" && plan.remote && (
              <>
                <Next title={`Send ${who(plan)} the link.`}>{plan.noVideo ? `It counts their first ${TEST_BALLS}, and they send you the number.` : `It shows them how to film, and counts their first ${TEST_BALLS}. Both come back to you.`}</Next>
                <SendBox text={nudge(plan, now, url)} label={`Send it to ${who(plan)}`} />
                {filmsToo(plan) && <p className="text-[14px] leading-relaxed text-(--soft)">Under 18? Send it to their parent, and wait for a yes before anyone films.</p>}
              </>
            )}
            {state === "start" && !plan.remote && (
              <>
                <Next title={`Count the first ${TEST_BALLS} together.`}>You tap In or Out for each ball. It gives you both a number to move.</Next>
                <LinkButton href={`${here}/count/first`} className="h-14">
                  {begin("first", "Start counting")}
                </LinkButton>
              </>
            )}
            {(state === "practising" || state === "quiet") && (
              <>
                <Next title={state === "quiet" ? `${who(plan)} has gone quiet.` : "Practising."}>{lineFor(plan, now)}.</Next>
                <SendBox text={state === "quiet" ? nudge(plan, now, url) : planMessage(plan, url)} label={`Message ${who(plan)}`} quiet={state !== "quiet"} />
                {justCounts(plan) && (
                  <LinkButton variant="outline" href={`${here}/edit`} className="self-start">
                    Give them one thing to work on
                  </LinkButton>
                )}
              </>
            )}
            {state === "look" && <Next title={`Pick what ${who(plan)} does next.`}>Their counts have gone as far as they can on their own.</Next>}
            {state === "retest" && (
              <>
                <Next title="Time to count again.">{lineFor(plan, now)}. Same shot, same target, same feed, {TEST_BALLS} balls.{plannedFor(plan)}</Next>
                {plan.remote ? (
                  <SendBox text={nudge(plan, now, url)} label={`Ask ${who(plan)}`} />
                ) : (
                  <>
                    <LinkButton href={`${here}/count/retest`} className="h-14">
                      {begin("retest", `Count ${TEST_BALLS} now`)}
                    </LinkButton>
                    <SendBox text={nudge(plan, now, url)} label="Book it in" quiet />
                  </>
                )}
              </>
            )}
            {state === "second" && (
              <>
                <Next title="One set in, one to go.">You wanted two sets, so that a smaller jump shows. Hold the fix back until both are in.</Next>
                {another}
                {plan.remote ? (
                  <LinkButton variant="outline" href={`${here}/reply`} className="self-start">
                    Open their video now
                  </LinkButton>
                ) : (
                  <Button variant="outline" onClick={() => onPlan({ ...plan, twice: undefined })} className="self-start">
                    Start now with one set
                  </Button>
                )}
              </>
            )}
            {result && (
              <>
                <BeforeAfter plan={plan} />
                <Next title={VERDICT_WORDS[o.means]}>{state === "waiting" ? `${nextWords(plan, o.means, now)} ${lineFor(plan, now)}.` : nextWords(plan, o.means, now)}</Next>
                {state === "more" && another}
                <div className="flex flex-col gap-2.5 sm:flex-row">
                  <LinkButton variant={state === "more" ? "outline" : "default"} href={`${here}/report`} className="h-14 sm:px-7!">
                    Write the lesson report
                  </LinkButton>
                  <LinkButton variant="outline" href={`#/new/${plan.id}`} className="h-14 sm:px-7!">
                    Set the next fix
                  </LinkButton>
                </div>
              </>
            )}
          </section>

          {plan.cue && firstOf(plan) && !plan.ended && state !== "done" && state !== "second" && <PracticeSteps plan={plan} onPlan={onPlan} />}

          {plan.counts.length > 0 && (
            <section className="flex flex-col gap-5">
              <CountsChart plan={plan} now={now} />
              <CountRows plan={plan} onDrop={onDropCount} />
              <ByHand />
            </section>
          )}
          {plan.lessons && <Lessons id={plan.id} lessons={plan.lessons} />}
        </div>

        <section className="flex min-w-0 flex-col gap-5">
          <Label>{plan.cue ? `What ${who(plan)} is working on` : "What they're aiming at"}</Label>
          <Cue plan={plan} />
          <Aim plan={plan} className="max-w-[520px]" />
          <PlanWords plan={plan} />
        </section>
      </div>

      <section className="flex flex-col gap-3">
        <Label>{`More for ${who(plan)}`}</Label>
        <ul className="grid gap-x-20 border-b lg:grid-cols-2 lg:border-b-0">
          {!result && (
            <Tool href={`${here}/report`} icon={<FileText />} title="Lesson report">
              Your cue, their count and what to practise, as a PDF
            </Tool>
          )}
          {plan.cue && !plan.ended && (
            <Tool href={`${here}/reply`} icon={<Video />} title="Reply to a video">
              Stop it on a frame, draw on it, send it back
            </Tool>
          )}
          {o && (
            <Tool href={`${here}/result`} icon={<Share2 />} title="A picture to post">
              Before and after, with their name or without
            </Tool>
          )}
          <Tool href={`${here}/swing`} icon={<PersonStanding />} title="Body check">
            Compare a swing from before with one from after. Being tested
          </Tool>
          {plan.remote && (state === "start" || state === "retest") && (
            <Tool href={`${here}/count/${state === "start" ? "first" : "retest"}`} icon={<Grid3x3 />} title={begin(state === "start" ? "first" : "retest", `Count ${TEST_BALLS} with them`)}>
              If you&apos;re on court together
            </Tool>
          )}
          {plan.remote && add && (
            <Tool href={`${here}/count/${add}/more`} icon={<Grid3x3 />} title={begin(add, `${countWords(add, 0, true)} with them`, true)}>
              If you&apos;re on court together
            </Tool>
          )}
          {(state === "practising" || state === "look" || state === "quiet" || state === "waiting" || state === "more") && (
            <>
              <Tool href={`${here}/count/practice`} icon={<Grid3x3 />} title={begin("practice", `Count ${PRACTICE_BALLS} with them`)}>
                A practice count, if you&apos;re on court together
              </Tool>
              <Tool href={`${here}/count/retest`} icon={<CalendarCheck />} title={`${retestName(plan)} early`}>
                {TEST_BALLS} balls now, before it&apos;s due
              </Tool>
            </>
          )}
        </ul>
        <div className="flex flex-wrap items-center gap-x-8 gap-y-1 pt-2">
          <LinkButton variant="ghost" href={`${here}/edit`} className="px-0!">
            <Pencil aria-hidden /> Change the words
          </LinkButton>
          <Button variant="ghost" className="px-0!" onBlur={() => setSure(false)} onClick={() => (sure ? onDrop() : setSure(true))}>
            <Trash2 aria-hidden /> {sure ? "Tap again to remove" : `Remove ${who(plan)}`}
          </Button>
        </div>
      </section>
    </div>
  );
}

/** Something else a coach can do with this player, and what comes of it. */
function Tool({ href, icon, title, children }: { href: string; icon: ReactNode; title: string; children: ReactNode }) {
  return (
    <li className="border-t">
      <a href={href} className="group flex min-h-[72px] items-center gap-4 py-3.5 transition-colors hover:bg-(--accent) [&_svg]:size-[18px] [&_svg]:shrink-0 [&_svg]:stroke-[1.25] [&_svg]:text-muted-foreground [&_svg]:transition-colors hover:[&_svg]:text-foreground">
        <span aria-hidden className="flex w-6 justify-center">{icon}</span>
        <span className="flex min-w-0 flex-1 flex-col gap-1">
          <span className="text-[17px] leading-tight">{title}</span>
          <span className="text-[14px] leading-snug text-pretty text-(--soft)">{children}</span>
        </span>
        <ArrowRight aria-hidden />
      </a>
    </li>
  );
}

/** What the coach wrote after each lesson, the newest first. */
function Lessons({ id, lessons }: { id: string; lessons: readonly Lesson[] }) {
  return (
    <section className="flex flex-col gap-3">
      <Label>Lessons</Label>
      <ul className="flex flex-col">
        {[...lessons].reverse().map((l) => (
          <li key={l.at} className="flex flex-col gap-1.5 border-t py-3.5 text-[14.5px] leading-relaxed last:border-b">
            <span className="flex items-center justify-between gap-3 text-(--soft)">
              {day(l.at)}
              <a href={`#/p/${id}/report/${l.at}`} className="ghost-inlineLink">
                Open<span className="sr-only"> the report from {day(l.at)}</span>
              </a>
            </span>
            {l.note && <span className="text-pretty whitespace-pre-line">{l.note}</span>}
            {l.next && <span className="text-pretty text-(--soft)">{l.next}</span>}
          </li>
        ))}
      </ul>
    </section>
  );
}

function Next({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-2">
      <h2 className="text-[clamp(24px,6.4vw,30px)] leading-[1.15] text-balance">{title}</h2>
      <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">{children}</p>
    </div>
  );
}
