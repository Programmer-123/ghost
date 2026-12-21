"use client";

// The before and after: what the coach sends to the player or a parent. The same card is the coach's screen, with the
// buttons that send it, and the page the link opens. It says the count moved, never that the fix is what moved it.

import { useState } from "react";
import { ArrowLeft, Image as ImageIcon } from "lucide-react";
import { Segment, Segments } from "@/components/ghost/blocks";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { look } from "../ghost/look";
import { BeforeAfter, ByHand, Cue, DISPLAY, Label, LinkButton, MadeUp, SendBox } from "./bits";
import { sendPicture } from "./picture";
import { encode, nameless, otherOf, practiceOf, type Plan } from "./plan";
import { useLink } from "./use-page";
import { VERDICT_WORDS, capital, outcome, resultMessage, shotWords, targetWords } from "./words";

/** The card itself. */
function Card({ plan }: { plan: Plan }) {
  const o = outcome(plan);
  if (!o) return null;
  const between = practiceOf(plan).length;
  const other = otherOf(plan);
  return (
    <article className="ghost-hud relative flex flex-col gap-8 p-6 sm:p-10">
      <header className="flex flex-col gap-2.5">
        {plan.coach && <Label>{plan.player ? `From ${plan.coach}` : `Coached by ${plan.coach}`}</Label>}
        <h1 className={cn(DISPLAY, "leading-[0.98] text-balance wrap-anywhere", plan.player ? "text-[clamp(48px,14vw,84px)]" : "text-[clamp(38px,10.5vw,64px)]")}>{plan.player || capital(shotWords(plan))}</h1>
        {plan.player && <p className="text-[16px] text-(--soft)">{capital(shotWords(plan))}</p>}
      </header>
      <BeforeAfter plan={plan} />
      <p className="text-[16.5px] leading-relaxed text-pretty">
        {VERDICT_WORDS[o.means]}
        {between > 0 && <span className="text-(--soft)">{` ${between === 1 ? "1 practice count" : `${between} practice counts`} in between.`}</span>}
      </p>
      <div className="flex flex-col gap-3 border-t pt-6">
        <Label>Worked on</Label>
        <Cue plan={plan} />
      </div>
      {other && (
        <div className="flex items-baseline justify-between gap-4 border-t pt-4 text-[14.5px]">
          <span className="text-(--soft)">Not coached: {plan.other}</span>
          <span className={cn(look.value, "shrink-0")}>
            {other.before.hit}/{other.before.of} → {other.after.hit}/{other.after.of}
          </span>
        </div>
      )}
      <footer className="flex flex-col gap-3 border-t pt-4">
        <p className="text-[13.5px] leading-relaxed text-muted-foreground">Same target both times. {targetWords(plan)}.</p>
        <ByHand />
        {plan.sample && <MadeUp />}
      </footer>
    </article>
  );
}

/** The coach's screen: the card, whether the player's name is on it, and the ways to send it. */
export function CardScreen({ plan }: { plan: Plan }) {
  const [named, setNamed] = useState(true);
  const [busy, setBusy] = useState(false);
  const link = useLink();
  const shown = named ? plan : nameless(plan);
  const picture = async () => {
    setBusy(true);
    await sendPicture(shown).finally(() => setBusy(false));
  };
  return (
    <div className="mx-auto grid w-full max-w-[1240px] flex-1 grid-cols-[minmax(0,1fr)] content-start gap-8 px-(--ghost-gutter) pt-2 pb-12 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)] lg:gap-x-20">
      <a href={`#/p/${plan.id}`} className="ghost-inlineLink self-start justify-self-start lg:col-span-2">
        <ArrowLeft aria-hidden className="size-4" /> {plan.player || "Back"}
      </a>
      <Card plan={shown} />
      <div className="flex flex-col gap-8">
        <section className="flex flex-col gap-3">
          <Label>Their name on it</Label>
          <Segments aria-label="Show the player's name" className="[&>*]:flex-1">
            <Segment pressed={named} onClick={() => setNamed(true)}>
              Show
            </Segment>
            <Segment pressed={!named} onClick={() => setNamed(false)}>
              Leave off
            </Segment>
          </Segments>
          <p className="text-[14px] leading-relaxed text-(--soft)">Leave it off before you post it anywhere, unless they, or a parent, said yes.</p>
        </section>
        <section className="flex flex-col gap-3">
          <Label>Send the link</Label>
          <SendBox text={resultMessage(shown, link("result", encode(shown)))} label="Send it" />
        </section>
        <section className="flex flex-col items-start gap-3">
          <Label>Or a picture to post</Label>
          <Button variant="outline" onClick={picture} disabled={busy} className="h-14 max-sm:w-full sm:px-7!">
            <ImageIcon aria-hidden /> {busy ? "Making it" : "Save as a picture"}
          </Button>
        </section>
      </div>
    </div>
  );
}

/** What the link opens. */
export function ResultLink({ plan }: { plan: Plan }) {
  return (
    <div className="mx-auto flex w-full max-w-[760px] flex-1 flex-col gap-8 px-(--ghost-gutter) pt-4 pb-14">
      <Card plan={plan} />
      <div className="flex flex-wrap items-center justify-between gap-4">
        <p className="text-[15px] text-(--soft)">Do you coach?</p>
        <LinkButton variant="outline" href="#">
          See how it works
        </LinkButton>
      </div>
    </div>
  );
}
