"use client";

// Counting a set on court: the cue, where to aim, and two big buttons for whoever is tapping. Each ball is kept as it
// is tapped, so a locked phone or a reload loses nothing.

import { useEffect, useId, useState, type ReactNode } from "react";
import { Undo2, X } from "lucide-react";
import { Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { useWakeLock } from "../ghost/target/on-court";
import { TallyBar } from "../ghost/target/tally-view";
import { Aim, Big, ByHand, DISPLAY, Label } from "./bits";
import { NotKept } from "./not-kept";
import { addCount, ballsFor, countOf, planOf, putPlan, retestsOf, type Count, type Kind, type Store } from "./plan";
import { KIND_WORDS, askWords, capital, retestName, shotWords, who } from "./words";

type Props = {
  id: string;
  kind: Kind;
  other: boolean;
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

export function CountScreen({ id, kind, other, store, onStore, onLeave, after, made }: Props) {
  const titleId = useId();
  const wake = useWakeLock(true);
  const [ended, setEnded] = useState<Made | null>(made ?? null);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onLeave();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onLeave]);

  const plan = planOf(store, id);
  if (!plan) return null;
  const goal = ballsFor(kind);
  const mine = store.open?.id === id && store.open.kind === kind && Boolean(store.open.other) === other;
  const marks = mine && store.open ? store.open.marks : "";
  const keep = (next: string): Store => ({ ...store, open: next ? { id, kind, marks: next, ...(other ? { other: true as const } : {}) } : null });

  const finish = (all: string) => {
    if (!all) return;
    const count = countOf(all, kind, other);
    onStore({ ...putPlan(store, addCount(plan, count)), open: null });
    setEnded({ marks: all, count });
  };
  const tap = (hit: boolean) => {
    const next = marks + (hit ? "i" : "o");
    if (next.length >= goal) finish(next);
    else onStore(keep(next));
  };
  const undoLast = () => {
    if (!ended) return onStore(keep(marks.slice(0, -1)));
    const counts = plan.counts.filter((c) => !(c.at === ended.count.at && c.kind === kind && Boolean(c.other) === other));
    onStore({ ...putPlan(store, { ...plan, counts }), open: keep(ended.marks.slice(0, -1)).open });
    setEnded(null);
  };

  const tests = retestsOf(plan).length;
  // The re-test's own count is already in the plan once it has ended, and when the other shot is counted after it.
  const name = kind === "retest" ? retestName(plan, ended || other ? tests - 1 : tests) : KIND_WORDS[kind];
  return (
    <div role="dialog" aria-modal="true" aria-labelledby={titleId} className="fixed inset-0 z-50 overflow-auto bg-black">
      <div className="mx-auto flex min-h-full w-full max-w-[640px] flex-col gap-4 p-[max(16px,env(safe-area-inset-top))_max(20px,env(safe-area-inset-right))_max(16px,env(safe-area-inset-bottom))_max(20px,env(safe-area-inset-left))]">
        <div className="flex items-start justify-between gap-4">
          <div className="flex min-w-0 flex-col gap-2">
            <span className="flex flex-wrap items-baseline gap-x-2.5">
              <Label>{plan.player ? `${name} · ${plan.player}` : name}</Label>
              {plan.sample && <Tag tone="mock">MOCK</Tag>}
            </span>
            <h1 id={titleId} className={cn(DISPLAY, "text-[clamp(27px,7.4vw,40px)] leading-[1.05] text-balance wrap-anywhere")}>
              {other ? capital(plan.other) : capital(shotWords(plan))}
            </h1>
          </div>
          <Button variant="outline" onClick={onLeave} aria-label="Close. The balls so far are kept." className="shrink-0 px-3!">
            <X aria-hidden />
          </Button>
        </div>
        <NotKept />

        {ended ? (
          <div role="status" className="flex flex-1 flex-col justify-between gap-8 pt-4">
            <div className="flex flex-col gap-5">
              <Big count={ended.count} label={`${who(plan)}, just now`} />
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
            <div className="flex min-h-0 flex-1 flex-col items-stretch justify-center">
              {other ? <p className="text-[16px] leading-relaxed text-(--soft)">You aren&apos;t coaching this one, so it shows what changes without the fix. Aim it as they usually would, and agree what counts as in.</p> : <Aim plan={plan} big />}
            </div>
            <p className="flex justify-center">
              <Tag tone="muted">{wake === "on" ? "SCREEN STAYS ON" : "SCREEN MAY SLEEP"}</Tag>
            </p>
            <TallyBar
              round={marks ? { at: 0, target: "", goal: 40, marks, done: false } : undefined}
              goal={goal}
              question={other ? "Did it go in?" : askWords(plan)}
              how="Tap after each one"
              onMark={tap}
              onUndo={undoLast}
              onStop={() => finish(marks)}
            />
          </>
        )}
      </div>
    </div>
  );
}
