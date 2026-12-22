"use client";

// Ghosting: a drill is set (set-up.tsx), sent as a link, opened here, done on court (run-screen.tsx), and told back to the
// coach. The phone calls and keeps time. It doesn't watch, so what was reached is always the player's own word.

import { useCallback, useEffect, useState } from "react";
import { Volume2 } from "lucide-react";
import { Segment, Segments, Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { DISPLAY, Label, LinkButton, SendBox } from "../coach/bits";
import { go } from "../coach/use-page";
import { day } from "../coach/words";
import { linkUrl } from "../front/pages";
import { useBase } from "../front/share";
import { storedHook } from "../ghost/target/on-court";
import { Voice } from "../live/voice";
import { CourtPlan } from "./court";
import { SPORTS } from "./courts";
import { callWords, encodeDrill, type Drill } from "./drill";
import { FELT, KEPT_KEY, addDone, parseKept, type Done, type Kept } from "./kept";
import { START } from "./presets";
import { madeIn, movedFor, type Run } from "./run";
import { ReachedPick, RunScreen, start } from "./run-screen";
import { SetUp } from "./set-up";
import { BEFORE, STOP_IF, doneMessage, fromWords, minutes, planWords, sets, titleOf } from "./words";

const useKept = storedHook(KEPT_KEY, parseKept);

/** `linked` is the drill in the address. Without one, this is where a drill is set. */
export function GhostingApp({ linked }: { linked?: Drill }) {
  const [kept, setKept] = useKept();
  if (!linked) return <SetUp drill={kept.drill ?? START} onDrill={(drill) => setKept({ ...kept, drill })} />;
  return <DrillPage drill={linked} kept={kept} onKept={setKept} />;
}

function DrillPage({ drill: d, kept, onKept }: { drill: Drill; kept: Kept; onKept: (k: Kept) => void }) {
  const [voice] = useState(() => new Voice());
  const [run, setRun] = useState<Run | null>(null);
  const [done, setDone] = useState<Done | null>(null);
  const [heard, setHeard] = useState<"" | "words" | "notes">("");
  useEffect(() => () => voice.stop(), [voice]);
  const finish = useCallback((r: Run) => {
    setRun(null);
    if (madeIn(r.log) === 0) return; // stopped before the first call: nothing happened
    const one: Done = { at: Date.now(), name: titleOf(r.drill), sport: r.drill.sport, sets: r.drill.sets, log: r.log, stopped: r.stopped, felt: null };
    setDone(one);
    onKept(addDone(kept, one));
    window.scrollTo(0, 0);
  }, [kept, onKept]);
  const begin = () => {
    voice.wake();
    setDone(null);
    setRun(start(d, voice));
  };
  const test = () => {
    voice.wake();
    voice.say("tick", callWords(d, d.spots[0]));
    // A phone can take a moment to list its voices the first time it's asked.
    window.setTimeout(() => setHeard(voice.speaks ? "words" : "notes"), 400);
  };
  const change = () => {
    onKept({ ...kept, drill: d });
    go("/ghosting");
  };
  const edit = (next: Done) => {
    setDone(next);
    onKept(addDone(kept, next));
  };
  if (run) return <RunScreen first={run} voice={voice} onDone={finish} />;
  if (done) return <DoneScreen drill={d} done={done} onDone={edit} onAgain={() => setDone(null)} />;

  const court = SPORTS[d.sport];
  const past = kept.done.filter((o) => o.sport === d.sport).slice(-5).reverse();
  return (
    <>
      <div className="mx-auto grid w-full max-w-[1240px] flex-1 grid-cols-[minmax(0,1fr)] content-start gap-10 px-(--ghost-gutter) pt-6 pb-12 lg:grid-cols-2 lg:gap-x-20">
        <div className="flex min-w-0 flex-col gap-7">
          <div className="flex flex-col gap-4">
            <Label>{d.from.trim() ? `From ${fromWords(d)}` : court.label}</Label>
            <h1 className={cn(DISPLAY, "text-[clamp(40px,11.4vw,68px)] leading-none text-balance wrap-anywhere")}>{titleOf(d)}</h1>
            {d.cue && <p className="ghost-voice text-[clamp(28px,7.6vw,40px)] leading-[1.1] text-balance text-(--ghost)">{d.cue}</p>}
            <p className="max-w-[34em] text-[16px] leading-relaxed text-pretty text-(--soft)">Your phone calls a position. Go there, play the shot with no ball, and get back to {court.base.name} before the next call. The tick is their hit: split step on it.</p>
          </div>
          <CourtPlan drill={d} className="mx-auto w-full max-w-[300px]" />
          <dl className="flex flex-col">
            {planWords(d).map(([k, v]) => <Row key={k} k={k} v={v} />)}
          </dl>
        </div>
        <div className="flex min-w-0 flex-col gap-8">
          <section className="flex flex-col gap-3">
            <h2 className="text-[21px] leading-tight">Before you start</h2>
            <dl className="flex flex-col">
              {BEFORE.map(([k, v]) => <Row key={k} k={k} v={v} />)}
              <Row k="Phone" v={court.phone} />
            </dl>
            <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
              <Button variant="outline" onClick={test}><Volume2 aria-hidden /> Test the sound</Button>
              <p role="status" className="min-w-0 flex-1 basis-48 text-[14px] leading-relaxed text-(--soft)">
                {heard === "words" ? "You should have heard a tick and the words. If not, turn it up and check the silent switch." : heard === "notes" ? "This phone has no voice of its own to use. It ticks, and you read the call off the screen." : "Can you hear it from the back of the court?"}
              </p>
            </div>
          </section>
          <section className="flex flex-col gap-3 border-l border-(--line-strong) pl-4">
            <h2 className="text-[17px]">Go only as fast as you stay balanced.</h2>
            <p className="text-[15px] leading-relaxed text-pretty text-(--soft)">Too fast? Make it slower between sets. Stop while you could still do one more. {STOP_IF}</p>
          </section>
          {past.length > 0 && <Past past={past} onClear={() => onKept({ ...kept, done: [] })} />}
          <Button variant="ghost" onClick={change} className="self-start px-0!">Change this drill</Button>
        </div>
      </div>
      <div className="sticky bottom-0 z-10 border-t bg-black px-(--ghost-gutter) pt-3 pb-[max(12px,env(safe-area-inset-bottom))]">
        <Button onClick={begin} className="h-14 w-full sm:max-w-md">I&apos;m warmed up. Start</Button>
      </div>
    </>
  );
}

const Row = ({ k, v }: { k: string; v: string }) => (
  <div className="grid grid-cols-[88px_1fr] items-baseline gap-3 border-t py-3 last:border-b">
    <dt className={cn(mono.label, "text-muted-foreground")}>{k}</dt>
    <dd className="text-[15px] leading-relaxed text-pretty">{v}</dd>
  </div>
);

function Past({ past, onClear }: { past: Done[]; onClear: () => void }) {
  const [sure, setSure] = useState(false);
  return (
    <section className="flex flex-col gap-3">
      <h2 className="text-[21px] leading-tight">Done on this phone</h2>
      <ul className="flex flex-col">
        {past.map((p) => (
          <li key={p.at} className="flex items-baseline justify-between gap-3 border-t py-2.5 text-[14px] last:border-b">
            <span className="min-w-0">{p.name} <span className="text-(--soft)">· {day(p.at)}</span></span>
            <span className={cn(mono.value, "shrink-0 text-(--soft)")}>{madeIn(p.log)} calls{p.felt === null ? "" : `, ${FELT[p.felt].toLowerCase()}`}</span>
          </li>
        ))}
      </ul>
      <Button variant="ghost" className="self-start px-0!" onBlur={() => setSure(false)} onClick={() => (sure ? onClear() : setSure(true))}>{sure ? "Tap again to clear" : "Clear these"}</Button>
    </section>
  );
}

function DoneScreen({ drill: d, done, onDone, onAgain }: { drill: Drill; done: Done; onDone: (d: Done) => void; onAgain: () => void }) {
  const base = useBase();
  return (
    <div className="mx-auto flex w-full max-w-[640px] flex-1 flex-col gap-9 px-(--ghost-gutter) pt-6 pb-16">
      <div className="flex flex-col gap-4">
        <Label>{done.name}</Label>
        <h1 className={cn(DISPLAY, "text-[clamp(44px,12vw,68px)] leading-none")}>{done.stopped ? "Stopped." : "That's it."}</h1>
        <p className="text-[17px] leading-relaxed">
          {madeIn(done.log)} calls in {sets(done.log.length)}, {minutes(movedFor(done.log))} of moving.
        </p>
        <Tag className="self-start" wrap>CALLED BY THE PHONE. IT DIDN&apos;T WATCH</Tag>
        <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">{done.stopped ? `If you stopped because you felt unwell, sit down and tell someone. ${STOP_IF}` : "Keep walking until your breathing settles."}</p>
      </div>
      <section className="flex flex-col gap-4">
        <h2 className="text-[21px] leading-tight">Got there and back each time?</h2>
        {done.log.map((s, i) => (
          <div key={i} className="grid grid-cols-[64px_1fr] items-center gap-3">
            <Label>Set {i + 1}</Label>
            <ReachedPick value={s.reached} onPick={(reached) => onDone({ ...done, log: done.log.map((o, j) => (j === i ? { ...o, reached } : o)) })} />
          </div>
        ))}
      </section>
      <section className="flex flex-col gap-4">
        <h2 className="text-[21px] leading-tight">How hard was it?</h2>
        <Segments aria-label="How hard it was" vertical>
          {FELT.map((w, i) => <Segment key={w} pressed={done.felt === i} onClick={() => onDone({ ...done, felt: i })}>{w}</Segment>)}
        </Segments>
      </section>
      <section className="flex flex-col gap-4">
        <h2 className="text-[21px] leading-tight">Tell {fromWords(d)}.</h2>
        <SendBox text={doneMessage(done, linkUrl("drill", encodeDrill(d), base))} label="Send it" />
      </section>
      <div className="flex flex-wrap gap-2.5">
        <Button variant="outline" onClick={onAgain}>Back to the drill</Button>
        <LinkButton variant="outline" href="#/ghosting">Set another</LinkButton>
      </div>
    </div>
  );
}
