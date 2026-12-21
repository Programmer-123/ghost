"use client";

// What a coach sees before they have a player: what the page gives them (the before and after), how it works, and a
// way to look round with made-up players. Everything shown as a result here is made up and says so.

import { Tag } from "@/components/ghost/blocks";
import { cn } from "@/lib/utils";
import { BeforeAfter, ByHand, Cue, DISPLAY, Label, LinkButton, MadeUp } from "./bits";
import { PRACTICE_BALLS, TEST_BALLS, planOf, sortPlans } from "./plan";
import { PlayerRow } from "./players";
import { SAMPLE_RESULT, samplePlans } from "./sample";
import { VERDICT_WORDS, outcome, shotWords } from "./words";

const NOW = 1_800_000_000_000; // any fixed time will do: the made-up players only show days ago
const PLANS = samplePlans(NOW);
const PROOF = planOf({ coach: "", plans: PLANS, open: null }, SAMPLE_RESULT)!;

const STEPS: [string, string][] = [
  ["At the end of a lesson", `Pick the shot, the target and the one fix. Count their first ${TEST_BALLS} balls together.`],
  ["Between lessons", `They open your link, count ${PRACTICE_BALLS} balls twice a week and send you the number. No app and no login.`],
  ["Two weeks later", `Count ${TEST_BALLS} again. Send the before and after to the player, or to a parent.`],
];

export function Home({ onLookRound }: { onLookRound: () => void }) {
  const means = outcome(PROOF)!.means;
  return (
    <div className="flex flex-col">
      <section className="mx-auto grid w-full max-w-[1240px] gap-12 px-(--ghost-gutter) pt-8 pb-14 lg:min-h-[calc(100svh-64px)] lg:grid-cols-[1.05fr_1fr] lg:items-center lg:gap-20 lg:py-10">
        <div className="flex flex-col gap-6">
          <h1 className={cn(DISPLAY, "text-[clamp(46px,13.4vw,60px)] leading-[1.0] text-balance lg:text-[clamp(60px,6vw,88px)]")}>Show your players it&apos;s working.</h1>
          <p className="max-w-[30em] text-[17px] leading-relaxed text-pretty text-(--soft)">
            Set one fix at the end of a lesson. Two weeks later, count again. You both see if the number moved.
          </p>
          <div className="flex flex-col gap-2.5 pt-1 sm:flex-row">
            <LinkButton href="#/new" className="h-14 px-7!">
              Set up a player
            </LinkButton>
            <LinkButton variant="outline" href="#/players" onClick={onLookRound} className="h-14 px-7!">
              Look round first
            </LinkButton>
          </div>
        </div>
        <figure className="ghost-hud relative flex flex-col gap-7 p-6 sm:p-9">
          <figcaption className="flex items-start justify-between gap-4">
            <span className="flex flex-col gap-1.5">
              <span className={cn(DISPLAY, "text-[30px] leading-none")}>{PROOF.player}</span>
              <Label>{shotWords(PROOF)}</Label>
            </span>
            <Tag tone="mock">MOCK</Tag>
          </figcaption>
          <BeforeAfter plan={PROOF} dates={false} />
          <p className="text-[15px] leading-relaxed text-(--soft)">{VERDICT_WORDS[means]}</p>
          <div className="border-t pt-5">
            <Cue plan={PROOF} className="text-[26px]! sm:text-[30px]!" />
          </div>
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

      <section className="mx-auto grid w-full max-w-[1240px] gap-8 px-(--ghost-gutter) pb-16 lg:grid-cols-[1fr_1.4fr] lg:gap-20">
        <div className="flex flex-col gap-3">
          <h2 className={cn(DISPLAY, "text-[clamp(34px,9vw,48px)] leading-[1.05] text-balance")}>See who needs you this week.</h2>
          <p className="text-[15.5px] leading-relaxed text-(--soft)">Who is due a re-test, who has gone quiet, and who is putting the work in.</p>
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
            You and your player tap in every ball yourselves, in any sport where a shot is in or out. The names and counts stay on your phones and in the links you send each other: there is no account and nothing is uploaded.
          </p>
          <LinkButton href="#/new" className="mt-3 h-14 self-start px-7! max-sm:w-full">
            Set up a player
          </LinkButton>
        </div>
      </section>
    </div>
  );
}
