"use client";

// Where to put the phone for this sport and shot. The spot is chosen, not offered as a list, because the second video
// has to be filmed from the same place as the first.

import { useState } from "react";
import { ArrowLeft } from "lucide-react";
import { Segment, Segments, Summary, Tag } from "@/components/ghost/blocks";
import { cn } from "@/lib/utils";
import { SPORTS } from "../coach/words";
import { courtOf, readAbout, spotOf, type About } from "./spots";
import { FrameGuide, WherePlan, Words } from "./where";

const DISPLAY = "ghost-swing-display";

export function Filming({ about: words, onLeave }: { /** The rest of the page's address: "squash/right/forehand". */ about: string; onLeave: () => void }) {
  const [about, setAbout] = useState<About>(() => readAbout(words));
  const set = (part: Partial<About>) => setAbout((a) => ({ ...a, reach: "usual", ...part }));
  const spot = spotOf(about), high = about.reach === "high";
  return (
    <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-10 px-(--ghost-gutter) pt-2 pb-14">
      <header className="flex flex-col gap-4">
        <button type="button" onClick={onLeave} className="ghost-inlineLink self-start">
          <ArrowLeft aria-hidden className="size-4" /> Back
        </button>
        <h1 className={cn(DISPLAY, "text-[clamp(38px,10.6vw,64px)] leading-none text-balance")}>Where to put the phone.</h1>
        <p className="flex flex-wrap items-center gap-2 text-[14px] leading-relaxed text-(--soft)">
          <Tag>NEW · BEING TESTED</Tag> Tested on one player&apos;s squash videos so far.
        </p>
      </header>

      <div className="grid grid-cols-[minmax(0,1fr)] gap-10 lg:grid-cols-2 lg:gap-x-20">
        <div className="flex min-w-0 flex-col gap-4">
          <Segments aria-label="Sport" className="[&>*]:min-w-0! [&>*]:flex-1 [&>*]:px-2!">
            {SPORTS.map((s) => (
              <Segment key={s} pressed={about.sport === s} onClick={() => set({ sport: s })}>
                {s}
              </Segment>
            ))}
          </Segments>
          <Segments aria-label="Which hand you play with" className="[&>*]:min-w-0! [&>*]:flex-1 [&>*]:px-2!">
            {(["right", "left"] as const).map((h) => (
              <Segment key={h} pressed={about.hand === h} onClick={() => set({ hand: h, reach: about.reach })}>
                {h === "right" ? "Right-handed" : "Left-handed"}
              </Segment>
            ))}
          </Segments>
          {about.sport !== "golf" && (
            <Segments aria-label="Shot" className="[&>*]:min-w-0! [&>*]:flex-1 [&>*]:px-2!">
              {(["forehand", "backhand"] as const).map((s) => (
                <Segment key={s} pressed={!high && about.stroke === s} onClick={() => set({ stroke: s })}>
                  {s}
                </Segment>
              ))}
              {about.sport !== "squash" && (
                <Segment pressed={high} onClick={() => set({ reach: "high" })}>
                  Serve
                </Segment>
              )}
            </Segments>
          )}
          <WherePlan about={about} court={courtOf(about)} className="mt-4" />
        </div>
        <div className="flex min-w-0 flex-col gap-6">
          <Words
            rows={[
              ["Where", spot.where],
              ["How far", `${spot.steps} away, on 1x and not 0.5x. Turn the phone on its side.`],
            ]}
          />
          <FrameGuide className="max-w-[420px]" />
          <Words
            rows={[
              ["Straight", "Stand it up straight. A phone that tips to one side makes you look like you're leaning."],
              ["Only you", "Nobody else in the picture. The body check can end up measuring them instead."],
              ["Sound", "Normal video with the sound on, not slow motion. Hits are found by their sound, so film somewhere quiet."],
              ["Again", "Leave some tape or a bottle where it stood. The next video has to be from the same spot."],
            ]}
          />
        </div>
      </div>

      <details className="border-t">
        <Summary>What we tested</Summary>
        <div className="flex max-w-[68ch] flex-col gap-3 pb-4 text-[15px] leading-relaxed text-(--soft)">
          <p>We took real squash videos, spoiled them one way at a time, and read them again to see what changed.</p>
          <p>What did the harm: standing too far away, somebody else in the picture, a tipped phone, and feet or head out of the picture. What didn&apos;t: a dim hall, a phone held in a friend&apos;s hand, a slightly blurred picture, and noise from the next court.</p>
          <p>A good video doesn&apos;t make every number readable. One phone can&apos;t see everything from one place. We haven&apos;t tried tennis or golf videos yet: those spots follow the same rules, but they aren&apos;t tested.</p>
        </div>
      </details>
    </div>
  );
}
