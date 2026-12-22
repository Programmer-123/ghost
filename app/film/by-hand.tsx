"use client";

// Marking a video while it plays, with no listening at all: for a loud hall, the court next door, a shot too soft to
// hear, or a sport the sound hasn't been tried on. The player watches it through, at up to double speed, and taps In or
// Out as each ball lands. Going back and tapping again changes an answer and never counts a ball twice (session.ts).

import { useEffect, useRef, useState, type CSSProperties } from "react";
import { Pause, Play } from "lucide-react";
import { Segment, Segments } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { urlOf } from "../coach/stage";
import type { Sport } from "../coach/words";
import { clipName } from "./angles";
import { onClip, type Take } from "./line-up";
import { aboutBall, hitBeforeTap, nearly, tooFast, type Added, type Clip, type Shot, type Tap } from "./session";
import { wake } from "./together";

const SPEEDS = [1, 1.5, 2] as const;
const BACK_S = 5;
const wallClock = () => performance.now();
const clockOf = (t: number) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;

type Props = {
  film: { takes: readonly Take[]; clips: readonly Clip[]; files: readonly File[]; shots: readonly Shot[] };
  question: string;
  sport: Sport;
  /** The clip to start on, and where in it. */
  from: Added;
  /** Gives back which ball it was about, on the take's clock. */
  onMark: (tap: Tap, mark: "in" | "out") => number;
  onTakeBack: (shot: Shot) => void;
  onDone: () => void;
};

/** The place in a clip where the last ball marked had landed: what's before it has been watched. */
function farthest({ takes, shots }: Props["film"], { clip, t }: Added): number {
  const take = takes.findIndex((x) => x.clips.some((p) => p.clip === clip));
  const place = takes[take].clips.find((p) => p.clip === clip)!;
  return Math.max(t, ...shots.filter((s) => s.take === take && (s.mark === "in" || s.mark === "out")).map((s) => onClip(place, s.t) + 1.5));
}

export function AsItPlays({ film, question, sport, from, onMark, onTakeBack, onDone }: Props) {
  const { takes, files, clips, shots } = film;
  const [clip, setClip] = useState(from.clip);
  const [at, setAt] = useState(from.t);
  const [long, setLong] = useState(clips[from.clip].seconds);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<number>(1);
  const [over, setOver] = useState(false);
  const [said, setSaid] = useState("");
  const video = useRef<HTMLVideoElement>(null);
  /** The newest place asked for: a phone that is asked to jump while it is jumping does neither. */
  const want = useRef<number | null>(from.t || null);
  /** Its first picture is up. A tap on Play before then is remembered. */
  const awake = useRef(false);
  const early = useRef(false);

  const take = takes.findIndex((t) => t.clips.some((p) => p.clip === clip));
  const place = takes[take].clips.find((p) => p.clip === clip)!;
  const marked = shots.filter((s) => s.take === take && (s.mark === "in" || s.mark === "out"));
  /** How far they've got, and how far that was when they went back over it. */
  const [done] = useState(() => farthest(film, from));
  const far = useRef(done);
  const again = useRef(done > from.t ? done : null);
  const before = useRef<{ at: number; when: number; ball: number } | null>(null);
  const [ins, outs] = [shots.filter((s) => s.mark === "in").length, shots.filter((s) => s.mark === "out").length];
  const now = aboutBall(shots, takes, sport, { clip, at, speed, over: true, before: null });
  /** The ball the player has just watched, whose answer can be taken back. */
  const last = marked.filter((s) => (s.tapped ? hitBeforeTap(at, speed) + nearly(speed) : at) > onClip(place, s.t)).at(-1);

  const jump = () => {
    const v = video.current;
    if (!v || want.current === null) return;
    const to = want.current;
    want.current = null;
    v.currentTime = to;
  };
  const go = (to: number) => {
    const t = Math.min(Math.max(0, to), Math.max(0, long - 0.03));
    want.current = t;
    if (t < far.current) again.current = far.current;
    setAt(t);
    setOver(false);
    if (awake.current && !video.current?.seeking) jump(); // before then it goes there once it's up
  };
  const toggle = () => {
    const v = video.current;
    if (!v) return;
    if (!awake.current) {
      early.current = !early.current;
      setPlaying(early.current);
      if (!early.current) return;
      v.muted = false; // both inside the tap, which is what lets an iPhone play it with its sound on
      v.play().catch(() => {});
      return;
    }
    if (!v.paused) return v.pause();
    if (over || v.ended) go(0);
    v.play().catch(() => {});
  };
  const mark = (m: "in" | "out") => {
    const t = want.current ?? video.current?.currentTime ?? at; // a place it's still on its way to counts as there
    const watched = Boolean(video.current?.paused) || (again.current !== null && t < again.current + nearly(speed) / 2);
    const when = wallClock();
    const prev = before.current;
    const ball = onMark({ clip, at: t, speed, over: watched, before: prev && { at: prev.at, ago: (when - prev.when) / 1000, ball: prev.ball } }, m);
    if (ball !== prev?.ball || watched) before.current = { at: t, when, ball };
    setSaid(m === "in" ? "In." : "Out.");
  };
  const undo = () => {
    if (!last) return;
    onTakeBack(last);
    setSaid("Taken back.");
  };
  useEffect(() => {
    if (video.current) video.current.playbackRate = speed;
  }, [speed, clip]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
      if (e.key === "i") mark("in");
      else if (e.key === "o") mark("out");
      else if (e.key === "Backspace") undo();
      else if (e.key === " " && !(e.target instanceof HTMLButtonElement)) toggle();
      else if (e.key === "ArrowLeft" && !(e.target instanceof HTMLInputElement)) go(at - BACK_S);
      else if (e.key === "ArrowRight" && !(e.target instanceof HTMLInputElement)) go(at + BACK_S);
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  return (
    <div className="flex flex-1 flex-col gap-4 lg:grid lg:flex-none lg:grid-cols-[minmax(0,1fr)_300px] lg:items-start lg:gap-8">
      <div className="flex min-w-0 flex-col gap-3">
        {files.length > 1 && (
          <div role="group" aria-label="Which clip" className="flex flex-wrap gap-2">
            {files.map((_, c) => (
              <Segment
                key={c}
                pressed={c === clip}
                onClick={() => {
                  if (c === clip) return;
                  setClip(c);
                  awake.current = early.current = false;
                  want.current = null;
                  far.current = farthest(film, { clip: c, t: 0 });
                  again.current = far.current || null;
                  before.current = null;
                  setAt(0);
                  setOver(false);
                  setPlaying(false);
                  setLong(clips[c].seconds);
                }}
              >
                {clipName(c)}
              </Segment>
            ))}
          </div>
        )}
        <video
          key={clip}
          ref={video}
          src={urlOf(files[clip])}
          muted // until it has been woken: a phone won't start one with its sound on by itself
          playsInline
          preload="auto"
          disablePictureInPicture
          onLoadedMetadata={(e) => {
            const v = e.currentTarget;
            if (Number.isFinite(v.duration)) setLong(v.duration);
            void wake(v).then(() => {
              v.muted = false;
              v.playbackRate = speed;
              awake.current = true;
              if (want.current === null) want.current = 0;
              jump();
              if (early.current) v.play().catch(() => setPlaying(false));
              early.current = false;
            });
          }}
          onSeeked={jump}
          onPlay={() => awake.current && setPlaying(true)}
          onPause={() => awake.current && setPlaying(false)}
          onEnded={() => setOver(true)}
          onTimeUpdate={(e) => {
            if (!awake.current || want.current !== null) return;
            const t = e.currentTarget.currentTime;
            far.current = Math.max(far.current, t);
            if (again.current !== null && t > again.current + nearly(speed) / 2) again.current = null;
            setAt(t);
          }}
          onClick={toggle}
          className="block max-h-[44svh] w-full border bg-black object-contain lg:max-h-[max(200px,calc(100svh-230px))]"
        />
        <div className="relative">
          <span aria-hidden className="pointer-events-none absolute inset-x-2 inset-y-0">
            {marked.map((s) => (
              <span key={s.t} className="absolute top-2 h-2 w-0.5" style={{ left: `${long ? (100 * onClip(place, s.t)) / long : 0}%`, background: s.mark === "in" ? "var(--you)" : "var(--soft)" }} />
            ))}
          </span>
          <input
            type="range"
            min={0}
            max={long || 1}
            step={0.1}
            value={Math.min(at, long)}
            onChange={(e) => go(Number(e.target.value))}
            aria-label={`Where in ${clipName(clip).toLowerCase()}`}
            aria-valuetext={clockOf(at)}
            className="ghost-swing-range relative h-11! [&::-webkit-slider-thumb]:mt-3!"
            style={{ "--fill": `${long ? (100 * at) / long : 0}%` } as CSSProperties}
          />
        </div>
        <div className="flex items-center gap-2">
          <Button type="button" variant="outline" aria-label={playing ? "Pause" : "Play"} onClick={toggle} className="h-11 min-w-11 flex-1 px-2!">
            {playing ? <Pause aria-hidden /> : <Play aria-hidden />} <span className="max-[374px]:hidden">{playing ? "Pause" : "Play"}</span>
          </Button>
          <Button type="button" variant="outline" aria-label={`−${BACK_S} s. Back ${BACK_S} seconds`} onClick={() => go(at - BACK_S)} className="h-11 shrink-0 px-3!">
            −{BACK_S} s
          </Button>
          <Segments aria-label="Speed" className="shrink-0 [&>*]:px-2.5! max-[374px]:[&>*]:px-1.5!">
            {SPEEDS.map((s) => (
              <Segment key={s} pressed={speed === s} onClick={() => setSpeed(s)}>
                {s}×
              </Segment>
            ))}
          </Segments>
        </div>
      </div>

      <div className="mt-auto flex flex-col gap-3 lg:mt-0 [touch-action:manipulation]">
        <p className="flex items-baseline justify-between gap-3 text-[15px] leading-snug">
          {over && ins + outs > 0 ? "That's the end of this clip." : speed > 1 && tooFast(marked, speed) ? "These come quickly. Slow it down so none is missed." : marked.length > 0 && !said && from.clip === clip ? `Carrying on after ball ${marked.length}.` : ins + outs > 0 ? question : "Play it, and tap as each ball lands."}
          <span className={cn(mono.value, "shrink-0 text-[14px]")}>
            <span className="text-(--you)">{ins} in</span> <span className="text-(--soft)">· {outs} out</span>
          </span>
        </p>
        <p role="status" className="sr-only">
          {said} {ins} in, {outs} out.
        </p>
        <div className="grid grid-cols-2 gap-2.5">
          {(["in", "out"] as const).map((m) => (
            <Button key={m} type="button" variant={m === "in" ? "default" : "outline"} aria-pressed={now?.mark === m} onClick={() => mark(m)} className={cn("h-[clamp(72px,12svh,112px)] text-[21px]!", now?.mark === m && "outline-2 outline-offset-2 outline-(--you)")}>
              {m === "in" ? "In" : "Out"}
            </Button>
          ))}
        </div>
        <div className="flex items-center justify-between gap-2.5">
          <Button type="button" variant="outline" aria-label="Undo the last one" disabled={!last} onClick={undo} className="h-11 shrink-0">
            Undo
          </Button>
          <Button type="button" variant={over ? "default" : "outline"} disabled={ins + outs === 0} onClick={onDone} className="h-11 min-w-0 flex-1">
            See the count
          </Button>
        </div>
      </div>
    </div>
  );
}
