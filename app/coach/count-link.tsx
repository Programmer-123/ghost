"use client";

// A player's count, opened by somebody whose phone doesn't keep that player: a friend in the team's chat, most often.
// It shows the count and what they can do about it. Only the person it was sent to adds it, by saying that's who they are.

import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { useApple, useInside } from "../install/phone";
import { Big, ByHand, DISPLAY, Label, LinkButton, MadeUp } from "./bits";
import { Reach } from "./by";
import { TEST_BALLS, encode, lastOf, teamFrom, type Plan } from "./plan";
import { countedAt, countedHow } from "./practice-words";
import { KIND_WORDS, capital, coachName, day, shotWords, targetWords, who } from "./words";

export function CountLink({ plan, own, removed = false, onAdd }: { plan: Plan; /** This phone's own copy, when it is the player's. */ own?: Plan; /** Its coach took this player off this phone. */ removed?: boolean; onAdd: () => void }) {
  const last = lastOf(plan);
  const how = last && countedHow(plan, last);
  const coach = coachName(plan);
  const team = plan.team ? { ...plan, team: plan.team } : null;
  const apart = [useApple(), !useInside()].every(Boolean); // a Home Screen version here would have its own players
  return (
    <div className="mx-auto grid w-full max-w-[1240px] flex-1 grid-cols-[minmax(0,1fr)] content-start gap-10 px-(--ghost-gutter) pt-6 pb-12 lg:grid-cols-2 lg:gap-x-20">
      <div className="flex min-w-0 flex-col gap-7">
        <div className="flex flex-col gap-4">
          <Label>{plan.solo ? "Sent to a coach" : plan.team ? `${plan.team.name}, for ${coach}` : `For ${coach}`}</Label>
          <h1 className={cn(DISPLAY, "text-[clamp(44px,12.4vw,76px)] leading-[0.98] text-balance wrap-anywhere")}>{last ? `${who(plan)}'s count.` : `${who(plan)} hasn't counted yet.`}</h1>
          <p className="text-[16px] leading-relaxed text-pretty text-(--soft)">
            {last ? countedAt(plan, last) : `${capital(shotWords(plan))}. ${targetWords(plan)}.`}
          </p>
        </div>
        {plan.sample && <MadeUp />}
        {last && (
          <>
            <Big count={last} label={how ? `${KIND_WORDS[last.kind]}, ${how}` : KIND_WORDS[last.kind]} when={day(last.at)} />
            <span>
              <ByHand />
            </span>
            {/* A phone that has cleared the page since gets their counts back from the link they sent. */}
            {!own && !plan.sample && plan.player && (
              <LinkButton variant="ghost" href={`#plan=${encode(plan)}`} className="self-start px-0!">
                I&apos;m {plan.player}. Open my page
              </LinkButton>
            )}
          </>
        )}
      </div>

      <div className="flex min-w-0 flex-col gap-9">
        {own ? (
          <section className="flex flex-col gap-4">
            <h2 className="text-[clamp(24px,6.4vw,30px)] leading-[1.15] text-balance">This one is yours.</h2>
            <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">{plan.solo ? "It's the one to send to a coach." : `It opens on ${coach}'s phone.`} Your own counts are on your page.</p>
            <LinkButton href={`#plan=${encode({ ...own, counts: [] })}`} className="h-14 sm:max-w-sm">
              Open your page
            </LinkButton>
            <Reach plan={own.by ? own : plan} />
          </section>
        ) : (
          team && !removed && (
            <section className="flex flex-col gap-4">
              <h2 className="text-[clamp(24px,6.4vw,30px)] leading-[1.15] text-balance">Your turn?</h2>
              <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">Same shot, same target, {TEST_BALLS} balls. Any phone, no app, no login.</p>
              <LinkButton href={`#team=${encode(teamFrom(team))}`} className="h-14 sm:max-w-sm">
                Count yours
              </LinkButton>
            </section>
          )
        )}
        {removed && (
          <section className="flex flex-col gap-4">
            <h2 className="text-[clamp(24px,6.4vw,30px)] leading-[1.15] text-balance">You removed {who(plan)}.</h2>
            <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">So this link hasn&apos;t put them back. Do you want them on this phone again, with the counts in it?</p>
            <Button variant="outline" onClick={onAdd} className="h-14 sm:max-w-sm">
              Put {who(plan)} back
            </Button>
            <LinkButton variant="ghost" href="#/players" className="self-start px-0!">
              No, leave them off
            </LinkButton>
          </section>
        )}
        {!own && !removed && (
          <section className={cn("flex flex-col gap-4", team && "border-t pt-7")}>
            <h2 className={team ? "text-[21px] leading-tight" : "text-[clamp(24px,6.4vw,30px)] leading-[1.15] text-balance"}>Are you {plan.coach || "their coach"}?</h2>
            <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">
              {plan.solo ? (
                `Add ${who(plan)} to your players here, then send them one thing to work on. They count again, and you both see if it moved.`
              ) : (
                <>
                  Open this on the phone or laptop that has your {team ? "team" : "players"}, and it goes in by itself. Here, it starts a new list with {who(plan)} on it.
                </>
              )}
            </p>
            <Button variant={team ? "outline" : "default"} onClick={onAdd} className="h-14 sm:max-w-sm">
              Yes, add {who(plan)} here
            </Button>
            {apart && <p className="text-[14px] leading-relaxed text-pretty text-(--soft)">Keep your players on your Home Screen? Copy the message from your chat and paste it there instead.</p>}
          </section>
        )}
      </div>
    </div>
  );
}
