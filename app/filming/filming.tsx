"use client";

// Where to put the phone for this sport and shot, and whether the video that came out of it can be read. The spot is
// chosen, not offered as a list, because the second video has to be filmed from the same place as the first.

import { useEffect, useRef, useState } from "react";
import { ArrowLeft, Video, X } from "lucide-react";
import { Segment, Segments, Summary, Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { SPORTS } from "../coach/words";
import { useWakeLock } from "../ghost/target/on-court";
import { DOWNLOAD_MB, isReady } from "../swing/files";
import { Stopped, closeTracker, type Step } from "../swing/tracker";
import { Result, checkClip, stepWords, troubleOf, type Checked } from "./clip-check";
import { courtOf, readAbout, spotOf, type About } from "./spots";
import { FrameGuide, WherePlan, Words } from "./where";

const DISPLAY = "ghost-swing-display";
type State = { at: "ready" } | { at: "busy"; step: Step | null; run: AbortController } | { at: "done"; checked: Checked } | { at: "trouble"; words: string };

export function Filming({ about: words, onLeave }: { /** The rest of the page's address: "squash/right/forehand". */ about: string; onLeave: () => void }) {
  const [about, setAbout] = useState<About>(() => readAbout(words));
  const [state, setState] = useState<State>({ at: "ready" });
  const input = useRef<HTMLInputElement>(null);
  const busy = state.at === "busy", run = busy ? state.run : null;
  useEffect(() => () => run?.abort(), [run]); // leaving stops the reading
  useEffect(() => closeTracker, []); // and gives the tracker's memory back
  useWakeLock(busy); // a phone left to itself locks before the swings are read
  const set = (part: Partial<About>) => {
    setAbout((a) => ({ ...a, reach: "usual", ...part }));
    if (state.at === "done") setState({ at: "ready" }); // a verdict was about the hand and spot it was read for
  };
  const spot = spotOf(about), high = about.reach === "high";
  const open = async (file: File | undefined) => {
    if (!file) return;
    const mine = new AbortController();
    /** Only while this is still the video being read. */
    const say = (next: State) => setState((now) => (now.at === "busy" && now.run === mine ? next : now));
    setState({ at: "busy", step: null, run: mine });
    window.scrollTo(0, 0);
    try {
      const checked = await checkClip(file, about.hand, spot.fix, (step) => say({ at: "busy", step, run: mine }), mine.signal);
      say({ at: "done", checked });
    } catch (e) {
      say(e instanceof Stopped ? { at: "ready" } : { at: "trouble", words: troubleOf(e) });
    }
  };
  return (
    <>
      <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-10 px-(--ghost-gutter) pt-2 pb-14">
        <header className="flex flex-col gap-4">
          <button type="button" onClick={onLeave} className="ghost-inlineLink self-start">
            <ArrowLeft aria-hidden className="size-4" /> Back
          </button>
          <div aria-live="polite" className="contents">
            {busy && (
              <div className="grid min-h-56 place-content-center gap-3 border px-6 text-center">
                <span className={cn(mono.label, "text-muted-foreground")}>{stepWords(state.step)}</span>
                <p className="text-[14px] leading-relaxed text-(--soft)">Keep this page open. If the phone locks, it carries on when you&apos;re back.</p>
              </div>
            )}
            {state.at === "trouble" && (
              <div className="flex flex-col items-start gap-5 border p-6 sm:p-10">
                <Tag tone="error">NOT READ</Tag>
                <p className="max-w-[60ch] text-[17px] leading-relaxed text-pretty">{state.words}</p>
              </div>
            )}
            {state.at === "done" && <Result {...state.checked} />}
          </div>
          <h1 className={cn(DISPLAY, "text-[clamp(38px,10.6vw,64px)] leading-none text-balance", state.at !== "ready" && "pt-8")}>Where to put the phone.</h1>
          <p className="flex flex-wrap items-center gap-2 text-[14px] leading-relaxed text-(--soft)">
            <Tag>NEW · BEING TESTED</Tag> Tested on one player&apos;s squash videos so far.
          </p>
          <DownloadNote />
        </header>

        <div className="grid grid-cols-[minmax(0,1fr)] gap-10 lg:grid-cols-2 lg:gap-x-20">
          <div className="flex min-w-0 flex-col gap-4">
            <Segments aria-label="Sport" className="[&>*]:min-w-0! [&>*]:flex-1 [&>*]:px-2!">
              {SPORTS.map((s) => (
                <Segment key={s} pressed={about.sport === s} disabled={busy} onClick={() => set({ sport: s })}>
                  {s}
                </Segment>
              ))}
            </Segments>
            <Segments aria-label="Which hand you play with" className="[&>*]:min-w-0! [&>*]:flex-1 [&>*]:px-2!">
              {(["right", "left"] as const).map((h) => (
                <Segment key={h} pressed={about.hand === h} disabled={busy} onClick={() => set({ hand: h, reach: about.reach })}>
                  {h === "right" ? "Right-handed" : "Left-handed"}
                </Segment>
              ))}
            </Segments>
            {about.sport !== "golf" && (
              <Segments aria-label="Shot" className="[&>*]:min-w-0! [&>*]:flex-1 [&>*]:px-2!">
                {(["forehand", "backhand"] as const).map((s) => (
                  <Segment key={s} pressed={!high && about.stroke === s} disabled={busy} onClick={() => set({ stroke: s })}>
                    {s}
                  </Segment>
                ))}
                {about.sport !== "squash" && (
                  <Segment pressed={high} disabled={busy} onClick={() => set({ reach: "high" })}>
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
                ["Sound", "Normal video with the sound on, not slow motion. Each hit is found by its sound."],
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
      <div className="sticky bottom-0 z-10 border-t bg-black pt-3 pb-[max(12px,env(safe-area-inset-bottom))]">
        <input ref={input} type="file" accept="video/*" className="sr-only" tabIndex={-1} aria-hidden onClick={(e) => (e.currentTarget.value = "")} onChange={(e) => void open(e.target.files?.[0])} />
        <div className="mx-auto w-full max-w-[1240px] px-(--ghost-gutter)">
          {busy ? (
            <Button type="button" variant="outline" onClick={() => state.run.abort()} className="h-14 max-sm:w-full sm:px-7!">
              <X aria-hidden /> Stop
            </Button>
          ) : (
            <Button type="button" onClick={() => input.current?.click()} className="h-14 max-sm:w-full sm:px-7!">
              <Video aria-hidden /> {state.at === "ready" ? "Check my video" : "Check another video"}
            </Button>
          )}
        </div>
      </div>
    </>
  );
}

/** What checking a video costs, said before it's tapped. */
function DownloadNote() {
  const [ready, setReady] = useState(true);
  useEffect(() => {
    let live = true;
    void isReady().then((now) => live && setReady(now));
    return () => {
      live = false;
    };
  }, []);
  return (
    <p className="max-w-[60ch] text-[15px] leading-relaxed text-(--soft)">
      Filmed already? Check my video says if it can be read, and what to change if it can&apos;t. The video stays on this phone.
      {!ready && ` The first time, it downloads about ${DOWNLOAD_MB} MB, so use Wi-Fi if you can.`}
    </p>
  );
}
