"use client";

// Shots by type: open a whole practice video and go straight to the backhands. Each hit is found by its sound and
// named from the way the body turned (name.ts), on this phone. A name can be "Not sure", and the coach can put any of
// them right. The video is never kept or sent, so the list goes when the page is closed.

import { useEffect, useId, useMemo, useRef, useState } from "react";
import { ArrowLeft, Play, Square, Video } from "lucide-react";
import { Segment, Segments, Summary as Disclosure, Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import type { Hand } from "../swing/measure";
import { ClipError } from "../swing/tracker";
import { KINDS, clock, nameOf, picked, rowsOf, type Pick, type Row, type Said } from "./list";
import { readSession, type Shot, type Step } from "./read";

const DISPLAY = "ghost-swing-display";
/** A shot is played from a little before the hit, so the takeback is seen, to just after it, s. */
const FROM = 1.2, TO = 1;

const TROUBLE: Record<ClipError["why"], string> = {
  tracker: "The body tracker didn't start. Check you're online for the first go (it's about 45 MB, once), then try again.",
  video: "This browser can't open that video. Try it on the phone that filmed it.",
  black: "This browser couldn't read the pictures in that video. Load the page again and retry, or try another browser.",
  stopped: "Reading stopped part way through. The shots already found are still here. Load the page again to read the rest.",
  "no-hits": "No hits could be heard in this video. It needs its sound on, and a ball being hit.",
};

function stepWords(s: Step | null): string {
  if (!s) return "Starting";
  if (s.stage === "listen") return "Finding each hit by its sound";
  if (s.stage === "load") return s.share < 1 ? `Getting the body tracker ready, ${Math.round(s.share * 100)}%` : "Starting the body tracker";
  return `Naming shot ${s.done + 1} of ${s.of}`;
}

export function ShotsApp({ back }: { back: { href: string; label: string } }) {
  const [hand, setHand] = useState<Hand>("right");
  const [file, setFile] = useState<File | null>(null);
  const [shots, setShots] = useState<Shot[]>([]);
  const [said, setSaid] = useState<ReadonlyMap<number, Said>>(new Map());
  const [step, setStep] = useState<Step | null>(null);
  const [busy, setBusy] = useState(false);
  const [trouble, setTrouble] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const reading = useRef<AbortController | null>(null);
  const inputId = useId();
  useEffect(() => () => reading.current?.abort(), []);

  const open = async (next: File | undefined) => {
    if (!next) return;
    reading.current?.abort();
    const mine = (reading.current = new AbortController());
    const live = () => reading.current === mine;
    setFile(next);
    setShots([]);
    setSaid(new Map());
    setTrouble(null);
    setStep(null);
    setBusy(true);
    try {
      await readSession(next, (s) => live() && setStep(s), (s) => live() && setShots((all) => [...all, s]), mine.signal);
    } catch (e) {
      if (live()) setTrouble(e instanceof ClipError ? TROUBLE[e.why] : TROUBLE.video);
    } finally {
      if (live()) setBusy(false);
      if (input.current) input.current.value = "";
    }
  };
  const rows = useMemo(() => rowsOf(shots, hand, said), [shots, hand, said]);

  return (
    <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-8 px-(--ghost-gutter) pt-2 pb-14">
      <header className="flex flex-col gap-3">
        <a href={back.href} className="ghost-inlineLink self-start">
          <ArrowLeft aria-hidden className="size-4" /> {back.label}
        </a>
        <h1 className={cn(DISPLAY, "text-[clamp(34px,9.4vw,56px)] leading-none text-balance")}>Go straight to the backhands.</h1>
        <p className="max-w-[60ch] text-[15.5px] leading-relaxed text-pretty text-(--soft)">Open a squash or tennis practice, however long. Every hit is found and sorted into forehands, backhands and overheads, so you only watch the ones you want. The video stays on this phone.</p>
        <Tag>NEW · BEING TESTED</Tag>
      </header>

      <div className="flex flex-col gap-5">
        <Segments aria-label="Which hand they play with" className="max-w-xs [&>*]:flex-1">
          {(["right", "left"] as const).map((h) => (
            <Segment key={h} pressed={hand === h} onClick={() => setHand(h)}>
              {h === "right" ? "Right-handed" : "Left-handed"}
            </Segment>
          ))}
        </Segments>
        <input ref={input} id={inputId} type="file" accept="video/*" aria-label="Practice video" className="sr-only" tabIndex={-1} onChange={(e) => void open(e.target.files?.[0])} />
        <div className="flex flex-wrap items-center gap-3">
          <Button type="button" variant={file ? "outline" : "default"} disabled={busy} onClick={() => input.current?.click()} className="h-14 max-sm:w-full sm:px-7!">
            <Video aria-hidden /> {file ? "Open another video" : "Open a practice video"}
          </Button>
          {busy && (
            <Button type="button" variant="outline" onClick={() => reading.current?.abort()} className="h-14 max-sm:w-full sm:px-7!">
              Stop here
            </Button>
          )}
        </div>
        <p role="status" className={cn(mono.label, "min-h-5 text-muted-foreground")}>
          {busy ? stepWords(step) : ""}
        </p>
        {trouble && (
          <p role="alert" className="text-[15px] leading-relaxed text-destructive">
            {trouble}
          </p>
        )}
      </div>

      {file && shots.length > 0 && <Sorted key={`${file.name}${file.lastModified}`} file={file} rows={rows} onSay={(t, word) => setSaid((m) => new Map(m).set(t, word))} />}
      <HowItWorks />
    </div>
  );
}

function Sorted({ file, rows, onSay }: { file: File; rows: readonly Row[]; onSay: (t: number, word: Said) => void }) {
  const [pick, setPick] = useState<Pick>("all");
  const [at, setAt] = useState<number | null>(null);
  /** Playing one shot after another through what is picked. */
  const [run, setRun] = useState(false);
  const video = useRef<HTMLVideoElement>(null);
  const [url, setUrl] = useState<string>();
  useEffect(() => {
    const made = URL.createObjectURL(file);
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the address must be made and let go together
    setUrl(made);
    return () => URL.revokeObjectURL(made);
  }, [file]);

  const list = picked(rows, pick);
  const here = rows.find((r) => r.t === at) ?? null;
  const play = (t: number) => {
    setAt(t);
    const v = video.current;
    if (!v) return;
    v.currentTime = Math.max(0, t / 1000 - FROM);
    void v.play().catch(() => {});
  };
  const onTime = () => {
    const v = video.current;
    if (!v || at === null || v.paused || v.currentTime < at / 1000 + TO) return;
    const next = run ? list.find((r) => r.t > at) : undefined;
    if (next) return play(next.t);
    v.pause();
    setRun(false);
  };
  const choose = (p: Pick) => {
    setPick(p);
    setRun(false);
  };
  const tabs: { id: Pick; name: string; n: number }[] = [
    { id: "all", name: "All", n: rows.length },
    ...KINDS.map((k) => ({ id: k.id, name: k.many, n: picked(rows, k.id).length })),
    { id: "unsure", name: "Not sure", n: picked(rows, "unsure").length },
  ];
  return (
    <section aria-label="The shots" className="grid grid-cols-[minmax(0,1fr)] gap-8 lg:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)] lg:gap-14">
      <div className="flex min-w-0 flex-col gap-4 lg:sticky lg:top-6 lg:self-start">
        <video ref={video} src={url} controls muted playsInline preload="auto" onTimeUpdate={onTime} aria-label="The practice video" className="max-h-[60dvh] w-full border bg-black" />
        {here ? (
          <div className="flex flex-col gap-3">
            <p className="flex items-baseline gap-3">
              <span className={cn(mono.value, "text-(--soft)")}>{clock(here.t)}</span>
              <span className="text-[21px] leading-tight">{nameOf(here.kind)}</span>
              {here.said && <span className="text-[13.5px] text-muted-foreground">your word</span>}
            </p>
            <Segments aria-label="Put this shot right" className="[&>*]:min-w-0 [&>*]:flex-1 [&>*]:px-1!">
              {KINDS.map((k) => (
                <Segment key={k.id} pressed={here.kind === k.id} onClick={() => onSay(here.t, k.id)}>
                  {k.one}
                </Segment>
              ))}
            </Segments>
            <Button type="button" variant="ghost" onClick={() => { onSay(here.t, "none"); setAt(null); }} className="self-start px-0!">
              Not their shot, take it off
            </Button>
          </div>
        ) : (
          <p className="text-[15px] leading-relaxed text-(--soft)">Tap a shot to watch it. Put a wrong name right and the count changes with it.</p>
        )}
      </div>
      <div className="flex min-w-0 flex-col gap-5">
        <div role="group" aria-label="Which shots" className="flex flex-wrap gap-2">
          {tabs.map((t) => (
            <Segment key={t.id} pressed={pick === t.id} disabled={!t.n && t.id !== pick} onClick={() => choose(t.id)} className="border disabled:opacity-40">
              {t.name} {t.n}
            </Segment>
          ))}
        </div>
        {list.length > 0 && (
          <Button type="button" variant="outline" onClick={() => { if (run) { video.current?.pause(); setRun(false); } else { setRun(true); play(list[0].t); } }} className="h-12 self-start">
            {run ? <Square aria-hidden /> : <Play aria-hidden />} {run ? "Stop" : `Play ${list.length === 1 ? "it" : `these ${list.length} in a row`}`}
          </Button>
        )}
        <ol className="grid grid-cols-3 gap-2 sm:grid-cols-4">
          {list.map((r) => (
            <li key={r.t}>
              <button type="button" aria-current={r.t === at || undefined} onClick={() => { setRun(false); play(r.t); }} className="flex min-h-14 w-full flex-col items-start justify-center gap-0.5 border px-3 text-left hover:border-foreground aria-[current]:border-foreground">
                <span className={mono.value}>{clock(r.t)}</span>
                <span className={cn("text-[13px]", r.kind ? "text-(--soft)" : "text-muted-foreground italic")}>{nameOf(r.kind)}</span>
              </button>
            </li>
          ))}
        </ol>
        {!list.length && <p className="text-[15px] text-(--soft)">None here.</p>}
      </div>
    </section>
  );
}

function HowItWorks() {
  return (
    <details className="border-t">
      <Disclosure>How shots are named</Disclosure>
      <div className="flex max-w-[68ch] flex-col gap-3 pb-4 text-[15px] leading-relaxed text-(--soft)">
        <p>Each hit is found by its sound. A body tracker made by Google runs on this phone and follows the player round it. A forehand turns the shoulders and racket arm one way and a backhand the other, whichever side you film from. An overhead is hit from well above the shoulders.</p>
        <p>When the turn is too small to tell, it says &quot;Not sure&quot; instead of guessing. We tried it on players it had never seen. It named about three shots in four, and nine in ten of those names were right. If one is wrong, tap the right name and the lists change.</p>
        <p>It names the side, not the shot: it can&apos;t tell a drive from a drop or a boast, because that needs the ball&apos;s path. Volleys count as the side they were hit from.</p>
        <p>Film with only your player in the picture. It can&apos;t tell your player&apos;s hit from another loud knock, so in a rally or on a busy court it lists shots that aren&apos;t theirs: take those off. It can also miss a soft one. Slow-motion video comes out as &quot;Not sure&quot;.</p>
      </div>
    </details>
  );
}
