"use client";

// Blind check: is a change in a swing real, or does a coach see it because they know which video is the new one? Two
// videos are turned into plain shapes on this phone. The coach picks the better of two swings a few times over, with
// nothing on the screen to say which is old and which is new, and only then sees how often they picked the new one.

import { useEffect, useId, useRef, useState } from "react";
import { ArrowLeft, Pause, Play, Undo2, Video as Film, X } from "lucide-react";
import { Segment, Segments, Summary as Disclosure, Tag } from "@/components/ghost/blocks";
import { Button, Input } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { DISPLAY, Label, SendBox } from "../coach/bits";
import { FIELD } from "../coach/fix-fields";
import { day } from "../coach/words";
import { GHOST_COLOUR, YOU_COLOUR } from "../ghost/colours";
import { useWakeLock } from "../ghost/target/on-court";
import { DownloadNote, TestingTag, stepWords } from "../swing/swing-check";
import type { Hand } from "../swing/measure";
import { ClipError, Stopped, type Step } from "../swing/tracker";
import { TROUBLE } from "../swing/trouble";
import { putBlind, useBlind } from "./kept";
import { MOMENTS } from "./place";
import { readSwings, type Video } from "./read";
import { SwingShape, useSwingClock } from "./shapes";
import { FEWEST_PICKS, deal, scoreOf, tells, type Age, type Done, type Pair, type Pick } from "./trial";
import { blindMessage, verdictWords } from "./words";

/** Before the reveal both swings are the same grey-white, whichever video they came from. */
const PLAIN = "#e8eaf0";
const COLOUR: Record<Age, string> = { old: YOU_COLOUR, new: GHOST_COLOUR };
const AGES = ["old", "new"] as const;

type Videos = Record<Age, Video | null>;
type Run = { pairs: Pair[]; picks: Pick[]; cue: string };
type Props = {
  /** Whose: a player's plan id, or the loose one. */
  id: string;
  /** Their first name, or "". */
  player: string;
  hand?: Hand;
  /** What their coach told them, which is what the picks are about. */
  cue: string;
  back: { href: string; label: string };
};

const keep = (id: string, done: Omit<Done, "at">) => putBlind(id, { ...done, at: Date.now() });

export function BlindCheck({ id, player, hand: known, cue: told, back }: Props) {
  const [hand, setHand] = useState<Hand>(known ?? "right");
  const [cue, setCue] = useState(told);
  const [videos, setVideos] = useState<Videos>({ old: null, new: null });
  const [reads, setReads] = useState(0);
  const [run, setRun] = useState<Run | null>(null);
  /** The run just finished, so its swings can be looked at again. */
  const [seen, setSeen] = useState<Run | null>(null);
  const kept = useBlind(id);
  const cueId = useId();
  const top = useRef<HTMLDivElement>(null);
  const both = videos.old && videos.new ? { old: videos.old, new: videos.new } : null;
  const pairs = both ? Math.min(12, both.old.swings.length, both.new.swings.length) : 0;
  const racket = Boolean(both?.old.racket && both.new.racket);
  const tell = both ? tells(both.old, both.new) : [];
  const same = both !== null && both.old.mark === both.new.mark;
  const again = both !== null && kept?.videos[0] === both.old.mark && kept.videos[1] === both.new.mark;
  const screen = run ? "picking" : "videos";
  useEffect(() => {
    if (screen === "picking") top.current?.scrollIntoView({ block: "start" });
  }, [screen]);

  if (run && both) {
    const done = (picks: Pick[], couldTell: boolean) => {
      keep(id, { cue: run.cue, picks, told: couldTell, videos: [both.old.mark, both.new.mark] });
      setSeen({ ...run, picks });
      setRun(null);
      window.scrollTo(0, 0);
    };
    return (
      <div ref={top} className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col px-(--ghost-gutter) pt-2 pb-10">
        <Picking run={run} videos={both} racket={racket} onDone={done} onLeave={() => setRun(null)} />
      </div>
    );
  }
  const start = () => {
    if (!both) return;
    setSeen(null);
    setRun({ pairs: deal(both.old.swings.length, both.new.swings.length), picks: [], cue: cue.trim() });
  };
  return (
    <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-9 px-(--ghost-gutter) pt-2 pb-14">
      <header className="flex flex-col gap-3">
        <a href={back.href} className="ghost-inlineLink self-start">
          <ArrowLeft aria-hidden className="size-4" /> {back.label}
        </a>
        <h1 className={cn(DISPLAY, "text-[clamp(40px,11vw,64px)] leading-none text-balance")}>Blind check.</h1>
        <p className="max-w-[56ch] text-[16px] leading-relaxed text-pretty text-(--soft)">See if the change is real. You pick the better of two swings, up to twelve times, without knowing which one is new.</p>
        <p>
          <TestingTag />
        </p>
      </header>

      {kept && <Result done={kept} player={player} />}
      {seen && both && <Replay run={seen} videos={both} racket={racket} />}

      {kept && <h2 className="border-t pt-8 text-[clamp(24px,6.4vw,32px)] leading-[1.15]">Another check</h2>}
      <section className="flex flex-col gap-3">
        {told ? (
          <>
            <Label>You&apos;ll look for</Label>
            <p className="ghost-voice text-[clamp(28px,7.4vw,42px)] leading-[1.1] text-balance">{told}</p>
          </>
        ) : (
          <label htmlFor={cueId} className="flex max-w-[480px] flex-col gap-2.5">
            <Label>What should look better?</Label>
            <Input id={cueId} value={cue} maxLength={80} autoComplete="off" placeholder="Racket up early" className={FIELD} onChange={(e) => setCue(e.target.value)} />
          </label>
        )}
        {!known && (
          <Segments aria-label="Which hand they play with" className="mt-2 max-w-xs [&>*]:flex-1">
            {(["right", "left"] as const).map((h) => (
              <Segment key={h} pressed={hand === h} onClick={() => setHand(h)}>
                {h === "right" ? "Right-handed" : "Left-handed"}
              </Segment>
            ))}
          </Segments>
        )}
      </section>

      <section className="flex flex-col gap-4">
        <DownloadNote reads={reads} />
        <div className="grid grid-cols-[minmax(0,1fr)] border-b md:grid-cols-2 md:gap-x-14">
          {AGES.map((age) => (
            <Slot
              key={age}
              age={age}
              hand={hand}
              video={videos[age]}
              onVideo={(v) => {
                setVideos((all) => ({ ...all, [age]: v }));
                setSeen(null);
                setReads((n) => n + 1);
              }}
            />
          ))}
        </div>
        {!both && <p className="max-w-[60ch] text-[14.5px] leading-relaxed text-pretty text-(--soft)">Film about twelve swings each time, from the same spot, with only the player in the picture. It can take a few minutes to read each one. Nothing is uploaded.</p>}
        {same ? (
          <p role="alert" className="max-w-[60ch] text-[15px] leading-relaxed text-pretty text-destructive">That&apos;s the same video twice. Open the older one and the newer one.</p>
        ) : tell.includes("side") ? (
          <p role="alert" className="max-w-[60ch] text-[15px] leading-relaxed text-pretty text-destructive">These were filmed from opposite sides, so you&apos;d know which was which. Use two filmed from the same side.</p>
        ) : both && pairs < FEWEST_PICKS ? (
          <p role="alert" className="max-w-[60ch] text-[15px] leading-relaxed text-pretty text-destructive">
            {`It takes ${FEWEST_PICKS} swings from each video, and there ${pairs === 1 ? "is" : "are"} only ${pairs} here that could be read. Try a longer clip.`}
          </p>
        ) : both ? (
          <div className="flex flex-col gap-4">
            <p className="max-w-[60ch] text-[15px] leading-relaxed text-pretty text-(--soft)">
              {again ? "You've judged these two videos before, so you may remember some of it. Somebody else would be a better judge." : "The fairest judge hasn't seen either video. If there's another coach nearby, hand them the phone."}
              {!racket && " The racket couldn't be found clearly in both videos, so it isn't drawn."}
            </p>
            {tell.length > 0 && (
              <p className="max-w-[60ch] text-[15px] leading-relaxed text-pretty">
                {tell.includes("cut") && "In one of these videos part of the player is out of the picture. "}
                {tell.includes("speed") && "One of these is in slow motion and the other isn't. "}
                That can give away which one it is, so film both the same way if you can.
              </p>
            )}
            <Button onClick={start} className="h-14 self-start px-7! max-sm:w-full">
              Start picking
            </Button>
          </div>
        ) : null}
      </section>

      <Limits />
    </div>
  );
}

// ---- one video ------------------------------------------------------------------------------------------------------

const NAME: Record<Age, string> = { old: "Before the fix", new: "Since the fix" };

function Slot({ age, hand, video, onVideo }: { age: Age; hand: Hand; video: Video | null; onVideo: (v: Video) => void }) {
  const [step, setStep] = useState<Step | null>(null);
  const [run, setRun] = useState<AbortController | null>(null);
  const [trouble, setTrouble] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const busy = run !== null;
  useEffect(() => () => run?.abort(), [run]);
  useWakeLock(busy);
  const open = async (file: File | undefined) => {
    if (!file) return;
    const mine = new AbortController();
    setRun(mine);
    setTrouble(null);
    setStep(null);
    try {
      onVideo(await readSwings(file, hand, setStep, mine.signal));
    } catch (e) {
      if (!(e instanceof Stopped)) setTrouble(TROUBLE[e instanceof ClipError ? e.why : "stopped"]);
    } finally {
      setRun((now) => (now === mine ? null : now));
      if (input.current) input.current.value = "";
    }
  };
  const share = step?.stage === "read" ? step.hit / step.of : step?.stage === "load" ? step.got / step.of : 0;
  return (
    <div className="flex flex-col gap-3 border-t py-5" aria-busy={busy}>
      <div className="flex items-center justify-between gap-4">
        <div className="flex min-w-0 flex-col gap-1.5">
          <h2 className="text-[19px] leading-tight">{NAME[age]}</h2>
          <Label role="status" className="normal-case">
            {busy ? stepWords(step) : video ? `${video.swings.length} ${video.swings.length === 1 ? "swing" : "swings"} ready` : "No video yet"}
          </Label>
        </div>
        <input ref={input} type="file" accept="video/*" className="sr-only" tabIndex={-1} aria-hidden aria-label={`${NAME[age]}: video`} onChange={(e) => void open(e.target.files?.[0])} />
        {busy ? (
          <Button variant="outline" onClick={() => run.abort()} className="h-12">
            <X aria-hidden /> Stop
          </Button>
        ) : (
          <Button variant={video ? "outline" : "default"} onClick={() => input.current?.click()} className="h-12">
            <Film aria-hidden /> {video ? "Change" : "Open"}
            <span className="sr-only"> the video from {age === "old" ? "before the fix" : "since the fix"}</span>
          </Button>
        )}
      </div>
      {busy && (
        <>
          <span aria-hidden className="block h-px w-full bg-(--line)">
            <span className="block h-px bg-foreground transition-[width] duration-300" style={{ width: `${Math.round(share * 100)}%` }} />
          </span>
          <p className="text-[14px] leading-relaxed text-(--soft)">Keep this page open. If the phone locks, it carries on when you&apos;re back.</p>
        </>
      )}
      {trouble && (
        <p role="alert" className="text-[15px] leading-relaxed text-pretty text-destructive">
          {trouble}
        </p>
      )}
    </div>
  );
}

// ---- picking --------------------------------------------------------------------------------------------------------

const still = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function Picking({ run, videos, racket, onDone, onLeave }: { run: Run; videos: Record<Age, Video>; racket: boolean; onDone: (picks: Pick[], couldTell: boolean) => void; onLeave: () => void }) {
  const [picks, setPicks] = useState<Pick[]>([]);
  const [stopped, setStopped] = useState(false);
  const heading = useRef<HTMLHeadingElement>(null);
  const n = picks.length, pair = run.pairs[n], over = stopped || !pair;
  useEffect(() => heading.current?.focus({ preventScroll: true }), [n, over]); // so a screen reader hears each new pair
  if (over) {
    return (
      <div className="flex flex-1 flex-col justify-center gap-6 py-10">
        <h1 ref={heading} tabIndex={-1} className={cn(DISPLAY, "text-[clamp(36px,10vw,60px)] leading-[1.02] text-balance outline-none")}>
          Before you see: could you tell which ones were new?
        </h1>
        <p className="max-w-[54ch] text-[16px] leading-relaxed text-pretty text-(--soft)">Say so if anything gave it away. A check only proves something when you were really in the dark.</p>
        <div className="flex flex-col gap-2.5 sm:flex-row">
          <Button onClick={() => onDone(picks, false)} className="h-14 sm:px-7!">
            No, I couldn&apos;t tell
          </Button>
          <Button variant="outline" onClick={() => onDone(picks, true)} className="h-14 sm:px-7!">
            Yes, with some of them
          </Button>
        </div>
        <Back onClick={() => { setStopped(false); if (!pair) setPicks(picks.slice(0, -1)); }}>{pair ? "Carry on picking" : "Undo the last pick"}</Back>
      </div>
    );
  }
  const ages: [Age, Age] = pair.first === "old" ? ["old", "new"] : ["new", "old"];
  const pick = (p: Pick) => setPicks([...picks, p]);
  return (
    <div className="flex flex-1 flex-col gap-4">
      <div className="flex items-center justify-between gap-4">
        <Label role="status">{`Pair ${n + 1} of ${run.pairs.length}`}</Label>
        {n >= FEWEST_PICKS ? <Back onClick={() => setStopped(true)}>Stop here</Back> : <Back onClick={onLeave}>Leave</Back>}
      </div>
      <h1 ref={heading} tabIndex={-1} className="flex flex-col gap-1 text-[16px] leading-snug text-(--soft) outline-none">
        {run.cue ? (
          <>
            Which one is closer to
            <span className="ghost-voice text-[clamp(26px,7vw,40px)] leading-[1.1] text-balance text-foreground">{run.cue}</span>
          </>
        ) : (
          <span className="ghost-voice text-[clamp(26px,7vw,40px)] leading-[1.1] text-foreground">Which swing is better?</span>
        )}
      </h1>
      <Two
        key={n}
        swings={[videos[ages[0]].swings[pair[ages[0]]], videos[ages[1]].swings[pair[ages[1]]]]}
        racket={racket}
        colours={[PLAIN, PLAIN]}
        names={["A", "B"]}
        onPick={(i) => pick(ages[i])}
      />
      <div className="flex items-center justify-between gap-3">
        <Button variant="outline" onClick={() => pick(null)}>
          Can&apos;t tell them apart
        </Button>
        {n > 0 && (
          <Button variant="ghost" className="px-0!" onClick={() => setPicks(picks.slice(0, -1))}>
            <Undo2 aria-hidden /> Undo
          </Button>
        )}
      </div>
    </div>
  );
}

const Back = ({ onClick, children }: { onClick: () => void; children: string }) => (
  <button type="button" onClick={onClick} className="ghost-inlineLink self-start">
    {children}
  </button>
);

/** Two swings playing together, with one slider for both. */
function Two({ swings, racket, colours, names, onPick }: { swings: [Video["swings"][number], Video["swings"][number]]; racket: boolean; colours: [string, string]; names: [string, string]; onPick?: (i: 0 | 1) => void }) {
  const [playing, setPlaying] = useState(() => !still());
  const [at, seek] = useSwingClock(playing);
  const id = useId();
  return (
    <div className="flex flex-col gap-2">
      <div className="grid gap-2.5 md:grid-cols-2 md:gap-5">
        {([0, 1] as const).map((i) => {
          const inside = (
            <>
              <SwingShape swing={swings[i]} at={at} racket={racket} colour={colours[i]} />
              <span className="pointer-events-none absolute top-3 left-3.5">
                {onPick ? <span className={cn(mono.label, "text-foreground")}>Pick {names[i]}</span> : <Label style={{ color: colours[i] }}>{names[i]}</Label>}
              </span>
            </>
          );
          return onPick ? (
            <button key={i} type="button" aria-label={`Pick ${names[i]}`} onClick={() => onPick(i)} className="relative block border transition-colors hover:border-foreground active:border-foreground active:bg-(--accent)">
              {inside}
            </button>
          ) : (
            <div key={i} className="relative border">
              {inside}
            </div>
          );
        })}
      </div>
      <div className="flex items-center gap-3">
        <button type="button" aria-label={playing ? "Pause" : "Play"} onClick={() => setPlaying(!playing)} className="-ml-3 grid size-11 shrink-0 place-items-center text-(--soft) hover:text-foreground">
          {playing ? <Pause aria-hidden className="size-4" /> : <Play aria-hidden className="size-4" />}
        </button>
        <label htmlFor={id} className="sr-only">
          Where in the swing
        </label>
        <input
          id={id}
          type="range"
          min={0}
          max={MOMENTS.length - 1}
          step={1}
          value={at}
          onChange={(e) => {
            setPlaying(false);
            seek(Number(e.target.value));
          }}
          aria-valuetext={MOMENTS[at] === 0 ? "At the hit" : `${Math.abs(MOMENTS[at] / 1000).toFixed(1)} seconds ${MOMENTS[at] < 0 ? "before" : "after"} the hit`}
          className="ghost-swing-range h-11! flex-1 [&::-webkit-slider-thumb]:mt-3!"
          style={{ "--fill": `${(100 * at) / (MOMENTS.length - 1)}%` } as React.CSSProperties}
        />
      </div>
    </div>
  );
}

// ---- the answer -----------------------------------------------------------------------------------------------------

function Result({ done, player }: { done: Done; player: string }) {
  const s = scoreOf(done.picks), { title, body } = verdictWords(done), message = blindMessage(player, done), shows = !done.told && s.means === "new";
  return (
    <section className="ghost-hud relative flex flex-col gap-7 p-6 sm:p-10" aria-label="The last blind check">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <Label>{day(done.at)}</Label>
        <Tag>{done.told ? "NOT BLIND" : "PICKED BLIND"}</Tag>
      </div>
      <div className="flex flex-col gap-4">
        <p className="flex flex-wrap items-baseline gap-x-4 gap-y-2">
          <span className={cn(DISPLAY, "text-[clamp(64px,20vw,120px)] leading-[0.9]", done.told && "text-(--soft)")} style={shows ? { color: GHOST_COLOUR } : undefined}>
            {s.new}
            <span className="text-[0.5em] text-(--soft)"> of {s.of}</span>
          </span>
        </p>
        <Label>Times the new swing was picked</Label>
        <Squares picks={done.picks} />
      </div>
      <div className="flex flex-col gap-2">
        <h2 className="text-[clamp(24px,6.4vw,32px)] leading-[1.15] text-balance">{title}</h2>
        <p className="max-w-[56ch] text-[15.5px] leading-relaxed text-pretty text-(--soft)">{body}</p>
        {done.cue && <p className="ghost-voice pt-2 text-[22px] leading-tight">{done.cue}</p>}
      </div>
      {message && <SendBox text={message} label={player ? `Tell ${player}` : "Tell them"} quiet />}
    </section>
  );
}

/** A square for each pair, in the order they were picked. */
function Squares({ picks }: { picks: readonly Pick[] }) {
  const n = picks.filter((p) => p === null).length;
  return (
    <div className="flex flex-col gap-3">
      <span aria-hidden className="flex gap-1.5">
        {picks.map((p, i) => (
          <span key={i} className="aspect-square max-w-5 flex-1 border" style={p ? { borderColor: COLOUR[p], background: p === "new" ? COLOUR.new : "none" } : { opacity: 0.6 }} />
        ))}
      </span>
      <p className="flex flex-wrap gap-x-5 gap-y-1 text-[13.5px] text-(--soft)">
        <span style={{ color: COLOUR.new }}>New picked</span>
        <span style={{ color: COLOUR.old }}>Old picked</span>
        {n > 0 && <span>{n === 1 ? "1 pair" : `${n} pairs`} you couldn&apos;t tell apart, not counted</span>}
      </p>
    </div>
  );
}

/** The pairs again, with which was which. */
function Replay({ run, videos, racket }: { run: Run; videos: Record<Age, Video>; racket: boolean }) {
  const [n, setN] = useState(0);
  const pair = run.pairs[n], pick = run.picks[n];
  const count = run.picks.length;
  return (
    <section className="flex flex-col gap-4" aria-label="The pairs again">
      <div className="flex items-baseline justify-between gap-4">
        <Label className="shrink-0">{`Pair ${n + 1} of ${count}`}</Label>
        <span className="text-right text-[13.5px] text-(--soft)">{pick === null ? "You couldn't tell" : <>You picked the <span style={{ color: COLOUR[pick] }}>{pick}</span> one</>}</span>
      </div>
      <Two key={n} swings={[videos.old.swings[pair.old], videos.new.swings[pair.new]]} racket={racket} colours={[COLOUR.old, COLOUR.new]} names={["Old", "New"]} />
      <div className="flex gap-2.5">
        <Button variant="outline" disabled={n === 0} onClick={() => setN(n - 1)} className="max-sm:flex-1">
          Previous
        </Button>
        <Button variant="outline" disabled={n === count - 1} onClick={() => setN(n + 1)} className="max-sm:flex-1">
          Next
        </Button>
      </div>
    </section>
  );
}

function Limits() {
  return (
    <details className="border-t">
      <Disclosure>What this proves</Disclosure>
      <div className="flex max-w-[68ch] flex-col gap-3 pb-4 text-[15px] leading-relaxed text-(--soft)">
        <p>When you know which video is new, it&apos;s easy to see the change you hoped for. Here you don&apos;t know, so if you keep picking the new swing, the change is there to be seen.</p>
        <p>Both videos are turned into plain shapes: the same size, the same colour, on the same floor line. Clothes, faces, the court and the date are gone. The body tracker that does it runs on this phone, and nothing is uploaded.</p>
        <p>It&apos;s only fair if the phone stood in the same spot both times. Filmed from somewhere else, the same swing makes a different shape, and you could be picking the camera.</p>
        <p>It says how the swing looks, to one coach. It doesn&apos;t say more balls go in. The count says that.</p>
        <p>The numbers: a result is called when guessing would get that far less than 1 time in 20. That&apos;s 6 of 6, 8 of 9, 9 of 10 or 10 of 12.</p>
      </div>
    </details>
  );
}
