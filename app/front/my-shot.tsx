"use client";

// A player with no coach setting their own target: one shot, what counts as in, and when to count again. It becomes a
// plan like a coach's, kept on this phone, with a mark that says nobody is waiting for it.

import { useId, useState, type FormEvent } from "react";
import { Segment, Segments } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { DISPLAY, LinkButton } from "../coach/bits";
import { Field, Part } from "../coach/fix-fields";
import { GAPS, LIMITS, START_GAP, TEST_BALLS, clean, clock, newId, type Gap, type Hand, type Plan } from "../coach/plan";
import { ShotFields, aimOf, shotDraftOf, shotGap, type ShotDraft } from "../coach/shot-fields";
import { pageHref } from "./pages";

export function MyShot({ onStart }: { onStart: (p: Plan) => void }) {
  const [d, setD] = useState<ShotDraft & { hand: Hand; cue: string; gap: Gap }>(() => ({ ...shotDraftOf(undefined), hand: "right", cue: "", gap: START_GAP }));
  const [missing, setMissing] = useState<string | null>(null);
  const ids = { shot: useId(), target: useId(), cue: useId() };
  const set = (patch: Partial<typeof d>) => {
    setD({ ...d, ...patch });
    setMissing(null);
  };
  const start = (e: FormEvent) => {
    e.preventDefault();
    const aim = aimOf(d);
    const gap = shotGap(aim, ids);
    setMissing(gap);
    if (gap) return document.getElementById(gap)?.focus();
    onStart({ id: newId(), made: clock(), coach: "", player: "", hand: d.hand, aim, fix: null, cue: clean(d.cue, LIMITS.cue), drill: "", gap: d.gap, other: "", counts: [], remote: true, noVideo: true, solo: true });
  };
  return (
    <form onSubmit={start} noValidate className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-9 px-(--ghost-gutter) pt-6">
      <div className="flex flex-col gap-4">
        <h1 className={cn(DISPLAY, "text-[clamp(44px,12.4vw,72px)] leading-none text-balance")}>Pick one shot.</h1>
        <p className="max-w-[31em] text-[16px] leading-relaxed text-pretty text-(--soft)">Count {TEST_BALLS} now and {TEST_BALLS} again later, at the same target, and see if it moved.</p>
      </div>
      <div className="grid grid-cols-[minmax(0,1fr)] gap-10 lg:grid-cols-2 lg:gap-x-20">
        <Part title="Shot and target">
          <ShotFields d={d} onShot={set} onSport={(sport) => set({ sport })} hand={d.hand} onHand={(hand) => set({ hand })} ids={ids} missing={missing} />
        </Part>
        <div className="flex min-w-0 flex-col gap-9">
          <Part title="One thing to work on">
            <Field id={ids.cue} label="In your words (optional)">
              <textarea id={ids.cue} rows={2} value={d.cue} maxLength={LIMITS.cue} placeholder="One short reminder" className="ghost-field h-auto! resize-none px-3.5! py-3! text-[16px]! leading-snug!" onChange={(e) => set({ cue: e.target.value })} />
            </Field>
            <p className="text-[14px] leading-relaxed text-pretty text-(--soft)">It&apos;s shown big while you count. Not sure what to fix? Leave it empty, and ask a coach once you have a number.</p>
          </Part>
          <Part title="Count again in">
            <Segments aria-label="Weeks until you count again" className="[&>*]:flex-1">
              {GAPS.map((w) => (
                <Segment key={w} pressed={d.gap === w} onClick={() => set({ gap: w })}>
                  {w === 1 ? "1 week" : `${w} weeks`}
                </Segment>
              ))}
            </Segments>
          </Part>
        </div>
      </div>
      <div className="sticky bottom-0 z-10 -mx-(--ghost-gutter) mt-auto flex gap-2.5 border-t bg-black px-(--ghost-gutter) pt-3 pb-[max(12px,env(safe-area-inset-bottom))]">
        <Button type="submit" className="h-14 flex-1 text-[12px]! sm:max-w-sm">
          Start
        </Button>
        <LinkButton variant="outline" href={pageHref("play")} className="h-14">
          Cancel
        </LinkButton>
      </div>
    </form>
  );
}
