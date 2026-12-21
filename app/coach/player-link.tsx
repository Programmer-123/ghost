"use client";

// What the player opens from their coach's link: the cue, where to aim, and a button to count their 20 balls. Their
// counts are kept on their own phone and go back to the coach as another link.

import { Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { Aim, ByHand, CountRows, CountsChart, Cue, DISPLAY, Label, LinkButton, MadeUp, PlanWords, SendBox } from "./bits";
import { PRACTICE_BALLS, encode, firstOf, nextRetest, practiceOf, type Plan } from "./plan";
import { useLink } from "./use-page";
import { coachName, countMessage, day, retestName } from "./words";

export function PlayerLink({ plan, sent, now, onStart }: { /** The plan with this phone's own counts in it. */ plan: Plan; /** How many of its counts came in the link. */ sent: number; now: number; onStart: () => void }) {
  const link = useLink();
  const latest = practiceOf(plan).at(-1);
  const due = nextRetest(plan);
  const waiting = plan.counts.length - sent;
  return (
    <>
      <div className="mx-auto grid w-full max-w-[1240px] flex-1 grid-cols-[minmax(0,1fr)] content-start gap-10 px-(--ghost-gutter) pt-6 pb-12 lg:grid-cols-2 lg:gap-x-20">
        <div className="flex min-w-0 flex-col gap-6">
          <div className="flex flex-col gap-4">
            <Label>
              {plan.player ? `${plan.player}, from ` : "From "}
              {coachName(plan)}
            </Label>
            <h1 className="sr-only">Your one thing to work on</h1>
            <Cue plan={plan} className="text-[clamp(42px,12vw,68px)]!" />
          </div>
          {plan.sample && <MadeUp />}
          <Aim plan={plan} />
          <PlanWords plan={plan} />
        </div>
        <div className="flex min-w-0 flex-col gap-8">
          {latest && waiting > 0 && (
            <section className="flex flex-col gap-4">
              <h2 className={cn(DISPLAY, "text-[30px] leading-tight")}>Send it to {coachName(plan)}.</h2>
              <SendBox text={countMessage(plan, latest, link("counts", encode(plan)))} label="Send my count" />
            </section>
          )}
          <section className="flex flex-col gap-5">
            <h2 className="text-[21px] leading-tight">
              {PRACTICE_BALLS} balls, twice a week.
              {due !== null && <span className="text-(--soft)">{` ${retestName(plan)} with ${coachName(plan)} around ${day(due)}.`}</span>}
            </h2>
            <p className="text-[15.5px] leading-relaxed text-(--soft)">Prop your phone up or give it to whoever is hitting with you. Tap In or Out for each ball. Don&apos;t skip the bad ones: the number only helps if it&apos;s honest.</p>
            {firstOf(plan) && <CountsChart plan={plan} now={now} />}
            <CountRows plan={plan} />
            {plan.counts.length > 0 && <ByHand />}
          </section>
          <p className="text-[13px] leading-relaxed text-muted-foreground">Your counts stay on this phone until you send them. Keep the link: it brings you back here.</p>
        </div>
      </div>
      <div className="sticky bottom-0 z-10 border-t bg-black px-(--ghost-gutter) pt-3 pb-[max(12px,env(safe-area-inset-bottom))]">
        <Button onClick={onStart} className="h-14 w-full text-[12px]! sm:max-w-sm">
          Count {PRACTICE_BALLS} balls
        </Button>
      </div>
    </>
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
        What is Ghost?
      </LinkButton>
    </div>
  );
}
