"use client";

// Counts of more than one set: how big a jump the coach wants to be able to see, picked before the first count, and the
// next set when one is wanted. It has to be picked before, because a coach who looks at the first set and then decides
// makes luck look like progress more often (README.md, "Settling a close one").

import { useId } from "react";
import { Segment, Segments } from "@/components/ghost/blocks";
import { LinkButton, SendBox } from "./bits";
import { TEST_BALLS, adding, canTwice, type Count, type Plan } from "./plan";
import { SPOTS } from "./settle";
import { nudge, who } from "./words";

/** One set of 40 for the first count, or two on two days. Nothing where there is no choice to make. */
export function FirstSets({ plan, carried, onTwice }: { plan: Parameters<typeof canTwice>[0] & Pick<Plan, "twice">; /** Sets this fix already starts with, from the last one's re-test. */ carried: readonly Count[]; onTwice: (twice: boolean) => void }) {
  const id = useId();
  if (!canTwice(plan) || carried.length > 1) return null;
  const twice = Boolean(plan.twice);
  return (
    <div className="flex flex-col gap-3">
      <Segments aria-label="How many sets the first count is" aria-describedby={id} className="[&>*]:flex-1">
        <Segment pressed={!twice} onClick={() => onTwice(false)}>
          {carried.length ? "That one set" : `One set of ${TEST_BALLS}`}
        </Segment>
        <Segment pressed={twice} onClick={() => onTwice(true)}>
          Two sets, two days
        </Segment>
      </Segments>
      <p id={id} className="text-[14px] leading-relaxed text-(--soft)">
        {twice
          ? `Spots a smaller jump: about ${SPOTS.two} more in out of ${TEST_BALLS}, 8 times in 10. The second set is on another day, before they start on the fix.`
          : `Only spots a big jump: about ${SPOTS.one} more in out of ${TEST_BALLS}, 8 times in 10.`}
      </p>
    </div>
  );
}

/** The next set of a count that wants one: counted now, or booked for the day it can be. */
export function AnotherSet({ plan, now, url, words }: { plan: Plan; now: number; url: string; /** On the button that counts it. */ words: string }) {
  const kind = adding(plan, now);
  const ask = nudge(plan, now, url);
  if (plan.remote) return <SendBox text={ask} label={`Ask ${who(plan)}`} />;
  return (
    <>
      {kind ? (
        <LinkButton href={`#/p/${plan.id}/count/${kind}/more`} className="h-14">
          {words}
        </LinkButton>
      ) : (
        <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">Today&apos;s set is in. The next one is for another day, so that one good or bad day doesn&apos;t decide it.</p>
      )}
      <SendBox text={ask} label="Book it in" quiet={kind !== null} />
    </>
  );
}
