"use client";

// How many balls a player counts. The coach settles it before the first one: a coach who looks at a count and then
// decides whether to have another makes luck look like progress (README.md, "Settling a close one"). And the next set,
// when the plan has one to come.

import { useId } from "react";
import { Segment, Segments } from "@/components/ghost/blocks";
import { LinkButton, SendBox } from "./bits";
import { Part } from "./fix-fields";
import { TEST_BALLS, adding, type Plan } from "./plan";
import { SPOTS } from "./settle";
import { PLANNED_WORDS, nudge, who } from "./words";

/** How many balls, settled before anyone counts: one set for the first count or two on two days, and what the re-test
 *  can come to. `sets` is null where there is no choice to make. */
export function HowMany({ sets, carried = false, onTwice }: { sets: 1 | 2 | null; /** The first set is the last fix's re-test. */ carried?: boolean; onTwice: (twice: boolean) => void }) {
  const id = useId();
  return (
    <Part title="How many balls">
      {sets && (
        <>
          <Segments aria-label="How many sets the first count is" aria-describedby={id} className="[&>*]:flex-1">
            <Segment pressed={sets === 1} onClick={() => onTwice(false)}>
              {carried ? "That one set" : `One set of ${TEST_BALLS}`}
            </Segment>
            <Segment pressed={sets === 2} onClick={() => onTwice(true)}>
              Two sets, two days
            </Segment>
          </Segments>
          <p id={id} className="text-[14px] leading-relaxed text-(--soft)">
            {sets === 2
              ? `Spots a smaller jump: about ${SPOTS.two} more in out of ${TEST_BALLS}, 8 times in 10. The second set is on another day, before they start on the fix.`
              : `Only spots a big jump: about ${SPOTS.one} more in out of ${TEST_BALLS}, 8 times in 10.`}
          </p>
        </>
      )}
      <p className="text-[14px] leading-relaxed text-(--soft)">
        The re-test is one set. {PLANNED_WORDS}
      </p>
    </Part>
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
