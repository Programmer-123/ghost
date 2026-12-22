"use client";

// On court. The phone leans somewhere and calls; the player is metres away and busy. So the call is as big as the screen
// allows, a tap anywhere pauses, and Stop is always there. If the phone sleeps or the page is hidden, it pauses.

import { useCallback, useEffect, useRef, useState } from "react";
import { Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { useWakeLock } from "../ghost/target/on-court";
import { DISPLAY, Label } from "../coach/bits";
import type { Voice } from "../live/voice";
import { CourtPlan } from "./court";
import { SPORTS, namesOf } from "./courts";
import { PACE_STEP } from "./drill";
import { begin, cutSet, easeBy, leftMs, nowAt, paceOf, pause, resume, sayReached, stop, tick, type Reached, type Run, type Sound } from "./run";
import { secs } from "./words";

const EVERY_MS = 40;
export const REACHED: [Reached, string][] = [["all", "All"], ["most", "Most"], ["few", "Some"]];

export function RunScreen({ first, voice, onDone }: { first: Run; voice: Voice; onDone: (r: Run) => void }) {
  const [run, setRun] = useState(first);
  const now = useRef(first);
  const wake = useWakeLock(true);
  const title = useRef<HTMLHeadingElement>(null);

  const take = useCallback(({ run: next, sounds }: { run: Run; sounds: Sound[] }) => {
    if (next === now.current) return;
    now.current = next;
    for (const s of sounds) voice.say(s.tone, s.words);
    setRun(next);
    if (next.phase === "done") onDone(next);
  }, [voice, onDone]);

  useEffect(() => {
    let last = performance.now();
    const timer = window.setInterval(() => {
      const t = performance.now();
      take(tick(now.current, t - last));
      last = t;
    }, EVERY_MS);
    const hide = () => document.visibilityState === "hidden" && take(pause(now.current));
    document.addEventListener("visibilitychange", hide);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", hide);
    };
  }, [take]);

  const toggle = useCallback(() => {
    const r = now.current;
    if (r.paused) voice.wake(); // a phone that was locked has to be given its sound back by a tap
    take(r.paused ? resume(r) : pause(r));
  }, [take, voice]);
  const end = useCallback(() => {
    voice.say("plain", "Stopped.");
    take({ run: stop(now.current), sounds: [] });
  }, [take, voice]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") end();
      else if (e.key === " " && !(e.target instanceof HTMLButtonElement)) {
        e.preventDefault();
        toggle();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [end, toggle]);
  // It fills the screen, so nothing behind it can be reached.
  useEffect(() => {
    const header = document.querySelector("header");
    header?.setAttribute("inert", "");
    title.current?.focus({ preventScroll: true });
    return () => header?.removeAttribute("inert");
  }, []);

  const d = run.drill;
  const spot = nowAt(run);
  const seconds = Math.ceil(leftMs(run) / 1000);
  const resting = run.phase === "rest";
  const [depth, side] = spot ? namesOf(d, spot) : ["", ""];
  const word = "text-[clamp(56px,min(23vw,14svh),220px)] leading-[0.92]";
  const slower = paceOf({ ...run, ease: easeBy(run, PACE_STEP).ease }) !== paceOf(run);
  return (
    <div role="dialog" aria-modal="true" aria-labelledby="ghosting-now" className="fixed inset-0 z-50 overflow-auto bg-black">
      <div className="mx-auto flex min-h-full w-full max-w-[760px] flex-col gap-3 p-[max(16px,env(safe-area-inset-top))_max(20px,env(safe-area-inset-right))_max(16px,env(safe-area-inset-bottom))_max(20px,env(safe-area-inset-left))]">
        <div className="flex min-h-6 items-center justify-between gap-4">
          <Label className="whitespace-nowrap">Set {Math.min(d.sets, run.set + (resting ? 2 : 1))} of {d.sets}{run.phase === "work" && ` · ${run.made} of ${run.order.length}`}</Label>
          <Tag tone="muted">{wake === "on" ? "SCREEN ON" : "SCREEN MAY SLEEP"}</Tag>
        </div>
        <div className="flex min-h-0 flex-1 flex-col gap-4 [@media(orientation:landscape)_and_(max-height:520px)]:flex-row [@media(orientation:landscape)_and_(max-height:520px)]:gap-8">
          <div className="flex min-w-0 flex-col gap-4 [@media(orientation:landscape)_and_(max-height:520px)]:flex-1">
          {/* Not a live region: the phone is already saying it out loud. */}
          <h1 id="ghosting-now" ref={title} tabIndex={-1} className={cn(DISPLAY, "outline-none")}>
            {run.paused ? (
              <span className={cn(word, "block text-[clamp(52px,19vw,150px)]!")}>Paused</span>
            ) : spot ? (
              <span className={cn(word, "block text-(--ghost) capitalize", d.say === "strokes" && "text-[clamp(48px,min(17.5vw,13svh),170px)]!")}>
                <span className="block">{depth}</span>
                <span className="block">{side}</span>
              </span>
            ) : (
              <span className={cn(word, "flex flex-col")}>
                <span className="text-[clamp(30px,8vw,56px)] leading-tight">{resting ? "Rest" : "Get ready"}</span>
                <span className="tabular-nums">{seconds}</span>
              </span>
            )}
          </h1>
          {!run.paused && spot && d.shots[spot] && <p className="text-[clamp(26px,8vw,56px)] leading-none">{d.shots[spot]}</p>}
          {!run.paused && !spot && !resting && d.cue && <p className="ghost-voice text-[clamp(26px,7vw,40px)] leading-[1.1] text-(--ghost)">{d.cue}</p>}
          </div>
          {resting && (
            <div className="flex flex-col gap-5 pt-1 [@media(orientation:landscape)_and_(max-height:520px)]:flex-1 [@media(orientation:landscape)_and_(max-height:520px)]:gap-3">
              <div className="flex flex-col gap-2.5">
                <p className="text-[17px]">Got there and back each time?</p>
                <ReachedPick value={run.log[run.set]?.reached ?? null} onPick={(r) => take({ run: sayReached(now.current, now.current.set, r), sounds: [] })} />
              </div>
              <div className="flex flex-col gap-2.5 border-t pt-4">
                <p className="text-[17px]">Next set: a call every {secs(paceOf(run))}</p>
                <div className="flex gap-2.5">
                  <Button variant="outline" disabled={!slower} onClick={() => take({ run: easeBy(now.current, PACE_STEP), sounds: [] })} className="h-14 flex-1">Slower</Button>
                  <Button variant="outline" disabled={run.ease <= 0} onClick={() => take({ run: easeBy(now.current, -PACE_STEP), sounds: [] })} className="h-14 flex-1">Back up</Button>
                </div>
              </div>
              {d.cue && <p className="ghost-voice text-[clamp(24px,6.4vw,36px)] leading-[1.15] text-(--ghost) [@media(orientation:landscape)_and_(max-height:520px)]:hidden">{d.cue}</p>}
            </div>
          )}
          {!resting && !run.paused && (
            <div className="flex min-h-0 flex-1 items-start justify-center">
              <CourtPlan drill={d} lit={run.phase === "work" ? spot : null} className={cn("h-[min(44svh,540px)] max-w-full [@media(orientation:landscape)_and_(max-height:520px)]:h-[58svh]", spot && d.shots[spot] && "h-[min(35svh,540px)]")} />
            </div>
          )}
          {run.paused && <p className="text-[17px] leading-relaxed text-(--soft)">{run.phase === "work" ? `Carry on and it counts you back in, with ${run.order.length - run.made} to go in this set.` : "Carry on when you're ready."}</p>}
        </div>
        <div className="sticky bottom-0 -mb-[max(16px,env(safe-area-inset-bottom))] flex flex-col gap-2.5 bg-black pt-2 pb-[max(16px,env(safe-area-inset-bottom))]">
          {run.paused && (run.phase === "work" || (run.phase === "ready" && run.from > 0)) && (
            <Button variant="ghost" onClick={() => take(cutSet(now.current))} className="h-11 self-start px-0!">End this set here</Button>
          )}
          <div className="grid grid-cols-[2fr_1fr] gap-2.5">
            <Button onClick={toggle} className="h-[clamp(64px,11svh,96px)] text-[15px]!">{run.paused ? "Carry on" : "Pause"}</Button>
            <Button variant="outline" onClick={end} className="h-[clamp(64px,11svh,96px)] text-[15px]! text-foreground!">Stop</Button>
          </div>
        </div>
      </div>
      <p className="sr-only" role="status">{run.paused ? "Paused" : resting ? "Rest" : SPORTS[d.sport].label}</p>
    </div>
  );
}

export function ReachedPick({ value, onPick }: { value: Reached | null; onPick: (r: Reached) => void }) {
  return (
    <div role="group" aria-label="How many you got to" className="ghost-segments [&>*]:min-h-14! [&>*]:flex-1">
      {REACHED.map(([r, words]) => (
        <button key={r} type="button" aria-pressed={value === r} onClick={() => onPick(r)} className="ghost-segment">{words}</button>
      ))}
    </div>
  );
}

export const start = (d: Run["drill"], voice: Voice): Run => {
  const { run, sounds } = begin(d);
  for (const s of sounds) voice.say(s.tone, s.words);
  return run;
};
