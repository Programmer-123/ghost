"use client";

// The before and after: what the coach sends to the player or a parent. The same card is the coach's screen, with the
// buttons that send it, and the page the link opens. It says the count moved, never that the fix is what moved it.

import { useCallback, useMemo } from "react";
import { ArrowLeft, Plus, Send, X } from "lucide-react";
import { Segment, Segments } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { pageHref } from "../front/pages";
import { BeforeAfter, ByHand, Cue, DISPLAY, Label, LinkButton, MadeUp, SendBox } from "./bits";
import { BRAND_FILE } from "./brand";
import { FirstDetails, Line } from "./by";
import { drawResult, fileOf, sendFile } from "./picture";
import { between as practiceBetween, encode, nameless, otherOf, retestsOf, type Plan, type Side } from "./plan";
import { FindFrame, StillView, urlOf } from "./stage";
import { dropStill, isLatest, putStill, type Still } from "./stills";
import { go, useLink } from "./use-page";
import { usePhoto, usePicture, useStill } from "./use-stills";
import { VERDICT_WORDS, capital, outcome, resultMessage, retestName, shotWords, targetWords } from "./words";

/** How long the longest word is: a name like Bartholomew has to fit a phone in one piece. */
const longest = (text: string) => Math.max(...text.split(" ").map((w) => w.length));

/** The card itself. */
function Card({ plan }: { plan: Plan }) {
  const o = outcome(plan);
  if (!o) return null;
  const between = practiceBetween(plan).length;
  const other = otherOf(plan);
  return (
    <article className="ghost-hud relative flex flex-col gap-8 p-6 sm:p-10">
      <header className="flex flex-col gap-2.5">
        {(plan.coach || plan.by?.line) && (
          <div className="flex flex-col gap-1.5">
            {plan.coach && <Label>{plan.player ? `From ${plan.coach}` : `Coached by ${plan.coach}`}</Label>}
            <Line plan={plan} />
          </div>
        )}
        <h1 className={cn(DISPLAY, "text-balance wrap-anywhere", longest(plan.player) < 10 && plan.player ? "text-[clamp(48px,14vw,84px)]" : "text-[clamp(36px,10.5vw,64px)]", "leading-[0.98]")}>{plan.player || capital(shotWords(plan))}</h1>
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
          <span className={cn(mono.value, "shrink-0")}>
            {other.before.hit}/{other.before.of} → {other.after.hit}/{other.after.of}
          </span>
        </div>
      )}
      <footer className="flex flex-col gap-3 border-t pt-4">
        <p className="text-[13.5px] leading-relaxed text-muted-foreground">Same target both times. {targetWords(plan)}.{plan.remote && " The player counted on their own."}</p>
        <ByHand />
        {plan.sample && <MadeUp />}
      </footer>
    </article>
  );
}

/** The coach's screen: the card, whether the player's name is on it, and the ways to send it. */
export function CardScreen({ plan, pick, onPlan }: { plan: Plan; /** Choosing one of the two swings. */ pick?: Side; onPlan: (p: Plan) => void }) {
  const named = !plan.nameOff;
  const [before, setBefore] = useStill(plan.id, "before");
  const [kept, setAfter] = useStill(plan.id, "after");
  const retests = retestsOf(plan);
  // The second check is a new swing as well as a new number, so the first re-test's picture steps aside.
  const after = kept && !isLatest(kept, retests) ? null : kept;
  const link = useLink();
  // A result can be posted anywhere, so the coach's number and booking page stay off it.
  const shown = useMemo(() => ({ ...(named ? plan : nameless(plan)), by: plan.by?.line ? { line: plan.by.line } : undefined }), [plan, named]);
  const photo = usePhoto(Boolean(plan.by));
  const swings = useMemo(() => (before && after ? { before, after } : null), [before, after]);
  const make = useCallback(async () => (photo === undefined ? null : fileOf(await drawResult(shown, swings, photo), `${BRAND_FILE}-result`, Boolean(swings || photo))), [shown, swings, photo]);
  const file = usePicture(make);
  const here = `/p/${plan.id}/result`;
  const sides = { before: { still: before, set: setBefore, name: "First count" }, after: { still: after, set: setAfter, name: retestName(plan, retests.length - 1) } };

  if (pick) {
    const other = sides[pick === "before" ? "after" : "before"].still;
    return (
      <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-6 px-(--ghost-gutter) pt-2 pb-12">
        <header className="flex flex-col gap-2">
          <a href={`#${here}`} className="ghost-inlineLink self-start">
            <ArrowLeft aria-hidden className="size-4" /> Result
          </a>
          <h1 className={cn(DISPLAY, "text-[clamp(34px,9.4vw,56px)] leading-none text-balance")}>{pick === "before" ? "The swing before." : "The swing after."}</h1>
        </header>
        <FindFrame
          action="Use this frame"
          onKeep={(shot) => {
            const s = pick === "after" ? { ...shot, of: retests.at(-1)?.at } : shot;
            sides[pick].set(s);
            void putStill(plan.id, pick, s);
            go(here);
          }}
        >
          {other && (
            <div className="flex items-center gap-4">
              <StillView still={other} alt={`Their swing ${pick === "before" ? "after" : "before"}`} className="w-20 shrink-0" />
              <p className="text-[14px] leading-relaxed text-(--soft)">Match this one: the same moment, from the same side, as close in.</p>
            </div>
          )}
        </FindFrame>
      </div>
    );
  }
  return (
    <div className="mx-auto grid w-full max-w-[1240px] flex-1 grid-cols-[minmax(0,1fr)] content-start gap-8 px-(--ghost-gutter) pt-2 pb-12 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)] lg:gap-x-20">
      <a href={`#/p/${plan.id}`} className="ghost-inlineLink self-start justify-self-start lg:col-span-2">
        <ArrowLeft aria-hidden className="size-4" /> {plan.player || "Back"}
      </a>
      <Card plan={shown} />
      <div className="flex flex-col gap-10">
        <section className="flex flex-col gap-3">
          <Label>Their name on it</Label>
          <Segments aria-label="Show the player's name" className="[&>*]:flex-1">
            <Segment pressed={named} onClick={() => onPlan({ ...plan, nameOff: undefined })}>
              Show
            </Segment>
            <Segment pressed={!named} onClick={() => onPlan({ ...plan, nameOff: true })}>
              Leave off
            </Segment>
          </Segments>
        </section>
        <section className="flex flex-col gap-3">
          <Label>Send the link</Label>
          <SendBox text={resultMessage(shown, link("result", encode(shown)))} label="Send it" />
        </section>
        <section className="flex flex-col gap-4">
          <Label>Or a picture to post</Label>
          <div className="grid max-w-[360px] grid-cols-2 gap-2.5">
            {(["before", "after"] as const).map((side) => (
              <SwingSlot
                key={side}
                side={side}
                href={`#${here}/${side}`}
                still={sides[side].still}
                name={sides[side].name}
                onDrop={() => {
                  sides[side].set(null);
                  void dropStill(plan.id, side);
                }}
              />
            ))}
          </div>
          <p className="text-[14px] leading-relaxed text-(--soft)">{swings ? "Kept on this phone only. Removing the player removes them." : "Add both swings to show them side by side, or post the numbers alone."}</p>
          {file && (
            // eslint-disable-next-line @next/next/no-img-element -- drawn on this phone, which no server can resize
            <img src={urlOf(file)} alt="The picture you'll send: the first count beside the re-test" className="w-full max-w-[360px] border" />
          )}
          <FirstDetails plan={plan} photo={photo} from="result" />
          <Button type="button" onClick={() => file && sendFile(file)} disabled={!file} className="h-14 max-sm:w-full sm:self-start sm:px-7!">
            <Send aria-hidden /> Send the picture
          </Button>
          <p className="text-[14px] leading-relaxed text-(--soft)">Only post it if they, or a parent, said yes{swings ? ": it's their swing, with or without a name" : ""}.</p>
        </section>
      </div>
    </div>
  );
}

/** One half of the picture: the swing that is in it, or a place to add one. */
function SwingSlot({ side, still, name, href, onDrop }: { side: Side; still: Still | null | undefined; name: string; href: string; onDrop: () => void }) {
  return (
    <div className="relative flex flex-col gap-2">
      <a href={href} className="block hover:opacity-85">
        {still ? (
          <StillView still={still} alt={`Their swing ${side}. Tap to change it.`} />
        ) : (
          <span className="flex aspect-4/5 flex-col items-center justify-center gap-2 border border-dashed border-(--line-strong) text-(--soft)">
            <Plus aria-hidden className="size-5" />
            <span className={mono.label}>Add {side}</span>
          </span>
        )}
      </a>
      {still && (
        <Button type="button" variant="outline" aria-label={`Take the swing ${side} off`} onClick={onDrop} className="absolute top-0 right-0 size-11 bg-black! p-0!">
          <X aria-hidden />
        </Button>
      )}
      <Label>{name}</Label>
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
        <LinkButton variant="outline" href={pageHref("coach")}>
          See how it works
        </LinkButton>
      </div>
    </div>
  );
}
