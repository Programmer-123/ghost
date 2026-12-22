"use client";

// Counting a set on court: the cue, where to aim, and two big buttons for whoever is tapping. Each ball is kept as it
// is tapped, so a locked phone or a reload loses nothing.

import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { Undo2, X } from "lucide-react";
import { Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { useWakeLock } from "../ghost/target/on-court";
import { TallyBar } from "../ghost/target/tally-view";
import { Aim, Big, ByHand, DISPLAY, Label } from "./bits";
import { addCount, ballsFor, countOf, firstOf, keepOpen, marksIn, planOf, putPlan, retestsOf, type Count, type Kind, type Store } from "./plan";
import { NotKept } from "./not-kept";
import { AS_SET, practiceNow } from "./practice";
import { countedHow, stepAim, toldNow } from "./practice-words";
import { KIND_WORDS, askWords, capital, overWords, retestName, shotWords, who } from "./words";

type Props = {
  id: string;
  kind: Kind;
  other: boolean;
  /** Another set of the count before it. It has to be a full one. */
  add?: boolean;
  store: Store;
  onStore: (s: Store) => void;
  onLeave: () => void;
  /** What to do next, once the count is in. */
  after: (count: Count, store: Store) => ReactNode;
  /** A count that has just been made another way, from a video, and is already in the plan. */
  made?: Made;
};
/** A finished count, with a letter for each ball so the last one can be undone. */
export type Made = { marks: string; count: Count };

export function CountScreen({ id, kind, other, add = false, store, onStore, onLeave, after, made }: Props) {
  const titleId = useId();
  const wake = useWakeLock(true);
  const [ended, setEnded] = useState<Made | null>(made ?? null);
  const [stopping, setStopping] = useState(false);
  const title = useRef<HTMLHeadingElement>(null);
  // The count fills the screen, so nothing behind it can be reached, and a screen reader starts at what is counted.
  useEffect(() => {
    const header = document.querySelector("header");
    header?.setAttribute("inert", "");
    return () => {
      header?.removeAttribute("inert");
      document.querySelector("main")?.focus({ preventScroll: true });
    };
  }, []);
  useEffect(() => title.current?.focus({ preventScroll: true }), [ended]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onLeave();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onLeave]);

  const plan = planOf(store, id);
  const step = plan && kind === "practice" ? practiceNow(plan) : null;
  if (!plan) return null;
  const goal = ballsFor(kind);
  const set = { id, kind, ...(other ? { other: true as const } : {}), ...(add ? { add: true as const } : {}) };
  const marks = marksIn(store, set);
  const keep = (next: string, s: Store = store): Store => keepOpen(s, { ...set, marks: next });

  const finish = (all: string) => {
    if (!all) return;
    const count = countOf(all, kind, other, step?.step, add);
    onStore(keep("", putPlan(store, addCount(plan, count))));
    setEnded({ marks: all, count });
    setStopping(false);
  };
  const tap = (hit: boolean) => {
    const next = marks + (hit ? "i" : "o");
    if (next.length >= goal) finish(next);
    else onStore(keep(next));
  };
  const undoLast = () => {
    if (!ended) return onStore(keep(marks.slice(0, -1)));
    const counts = plan.counts.filter((c) => !(c.at === ended.count.at && c.kind === kind && Boolean(c.other) === other));
    onStore(keep(ended.marks.slice(0, -1), putPlan(store, { ...plan, counts })));
    setEnded(null);
  };

  const how = ended && countedHow(plan, ended.count);
  const tests = retestsOf(plan);
  // The re-test's own count is already in the plan once it has ended, and when the other shot is counted after it.
  const which = kind === "retest" ? retestName(plan, ended || other || add ? tests.length - 1 : tests.length) : KIND_WORDS[kind];
  const whole = add ? (kind === "first" ? firstOf(plan) : tests.at(-1)) : undefined;
  const name = whole ? `${which}, set ${whole.sets.length + (ended ? 0 : 1)}` : which;
  return (
    <div role="dialog" aria-modal="true" aria-labelledby={titleId} className="fixed inset-0 z-50 overflow-auto bg-black">
      <div className="mx-auto flex min-h-full w-full max-w-[640px] flex-col gap-4 p-[max(16px,env(safe-area-inset-top))_max(20px,env(safe-area-inset-right))_max(16px,env(safe-area-inset-bottom))_max(20px,env(safe-area-inset-left))]">
        <div className="flex items-start justify-between gap-4">
          <div className="flex min-w-0 flex-col gap-2">
            <span className="flex flex-wrap items-baseline gap-x-2.5">
              <Label>{plan.player ? `${name} · ${plan.player}` : name}</Label>
              {plan.sample && <Tag tone="mock">MOCK</Tag>}
            </span>
            <h1 id={titleId} ref={title} tabIndex={-1} className={cn(DISPLAY, "outline-none text-[clamp(27px,7.4vw,40px)] leading-[1.05] text-balance wrap-anywhere")}>
              {other ? capital(plan.other) : capital(shotWords(plan))}
            </h1>
          </div>
          <Button variant="outline" onClick={onLeave} aria-label="Close. The balls so far are kept." className="shrink-0 px-3!">
            <X aria-hidden />
          </Button>
        </div>
        <NotKept />

        {ended ? (
          <div className="flex flex-1 flex-col justify-between gap-8 pt-4">
            <div role="status" className="flex flex-col gap-5">
              <Big count={ended.count} label={`${who(plan)}, just now`} />
              {whole && <p className="text-[16.5px] leading-relaxed">That makes {whole.hit} of {whole.of} {overWords(whole)}.</p>}
              {how && <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">Counted {how}. The first count was at the coach&apos;s own target, so don&apos;t compare the two.</p>}
              <ByHand />
            </div>
            <div className="flex flex-col gap-3">
              {after(ended.count, store)}
              <Button variant="ghost" onClick={undoLast} className="self-start px-0!">
                <Undo2 aria-hidden /> Undo last ball
              </Button>
            </div>
          </div>
        ) : (
          <>
            {plan.cue && !other && <p className="ghost-voice text-[clamp(22px,6vw,32px)] leading-[1.15] text-(--ghost)">{plan.cue}</p>}
            {step && step.step !== AS_SET && <p className="text-[15.5px] leading-relaxed text-(--soft)">{toldNow(plan, step).how}</p>}
            <div className="flex min-h-0 flex-1 flex-col items-stretch justify-center">
              {other ? <p className="text-[16px] leading-relaxed text-(--soft)">This one is only to compare with: it shows what changes without the fix. Hit it the usual way, and agree what counts as in before you start.</p> : <Aim plan={step ? { ...plan, aim: stepAim(plan, step.step) } : plan} big />}
            </div>
            <p className="flex justify-center">
              <Tag tone="muted">{wake === "on" ? "SCREEN STAYS ON" : "SCREEN MAY SLEEP"}</Tag>
            </p>
            {/* On a small phone the cue and the court can be taller than the screen. In and Out never leave it. */}
            <div className="sticky bottom-0 -mb-[max(16px,env(safe-area-inset-bottom))] bg-black pt-1 pb-[max(16px,env(safe-area-inset-bottom))]">
              {stopping ? (
                <div className="flex flex-col gap-2.5">
                  <div className="flex min-h-11 flex-wrap items-center justify-between gap-x-3">
                    <p className="text-[15px]">
                      {add ? `An added set needs all ${goal}.` : `Stop at ${marks.length} of ${goal}?`}
                    </p>
                    <Button variant="ghost" onClick={() => (add ? onLeave() : finish(marks))} className="-mr-2.5 px-2.5! text-[12px]! text-foreground!">
                      {add ? "Leave it for now" : "Yes, finish"}
                    </Button>
                  </div>
                  {/* Where In and Out were, so a tap for the next ball only carries on. */}
                  <Button autoFocus onClick={() => setStopping(false)} className="h-[clamp(72px,13svh,112px)] text-[16px]!">
                    Keep counting
                  </Button>
                </div>
              ) : (
                <TallyBar
                  round={marks ? { at: 0, target: "", goal: 40, marks, done: false } : undefined}
                  goal={goal}
                  question={other ? "Did it go in?" : askWords(plan)}
                  how="Tap after each one"
                  onMark={tap}
                  onUndo={undoLast}
                  onStop={() => setStopping(true)}
                />
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
