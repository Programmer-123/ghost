"use client";

// The working screen: the video as big as the phone allows, and a thumb for everything. A tap on the picture plays and
// stops it, a drag draws on it, and the round button records. There is nothing to choose first, because a coach has one hand free and a lesson to get on with. All of it works the same while it records.
//
// The canvas is the clip. It is drawn from here, about 30 times a second, straight from the video under it, and nothing
// in that loop goes through React: a phone that is recording has no time to spare.

import { useCallback, useEffect, useEffectEvent, useId, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type PointerEvent, type ReactNode } from "react";
import { ChevronLeft, ChevronRight, Mic, Pause, Play, Trash2, Undo2, X } from "lucide-react";
import { Segment, Segments } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { INKS, INK_COLOUR, STEP_S, stepFrom, stepTo, type Ink, type Mark, type Point } from "../coach/frame";
import type { Faces } from "../coach/picture";
import { urlOf } from "../coach/stage";
import { INK_WORDS } from "../coach/words";
import { GAPS, GRADES, LEAST_MS, MOST_MS, ROOM, dragTo, fit, nextGap, noMicWords, panelOf, showing, sizeFor, tidied, timer, type Ended, type Fit, type NoMic, type Stroke } from "./clip";
import { drawPicture, inksOf, stripFor, type Words } from "./draw";
import { listenTo, openMic, posterOf, record, type Ear, type Made, type Recording, type Take } from "./take";

/** A video that's open, and how it was left: what "Do it again" goes back to. */
export type Open = { file: File; at: number; strokes: Stroke[] };

/** Time to breathe in before it records, ms. */
const COUNT_MS = 1100;
/** A microphone that takes longer than this to open is waiting for them to allow it. */
const ASK_MS = 600;
/** How long to wait on a video that hasn't answered before asking again. */
const SLOW_MS = 1500;
/** A finger that moves less than this, px, was a tap. */
const TAP_PX = 9;
const SPEEDS = [[1, "1×", "Full speed"], [0.5, "1/2", "Half speed"], [0.25, "1/4", "Quarter speed"]] as const;

/** Once a phone has fallen behind, its next clips are made smaller. */
let behind = false;

/** What a recording holds while it is being made. */
type Rec = { mic: MediaStreamTrack | null; ear: Ear | null; run: Recording | null; left: Open };
type Phase = "ready" | "asking" | "count" | "live" | "ending";
type Props = {
  open: Open;
  words: Words;
  /** Whose clip it is, when they're set up. */
  name: string | null;
  faces: Faces;
  onTake: (take: Take, left: Open) => void;
  onClose: () => void;
  /** The browser can't show this video. */
  onCant: () => void;
};

export function Studio({ open, words, name, faces, onTake, onClose, onCant }: Props) {
  const ids = { title: useId(), bar: useId() };
  const box = useRef<HTMLDivElement>(null);
  const room = useRef<HTMLDivElement>(null);
  const video = useRef<HTMLVideoElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const bar = useRef<HTMLDivElement>(null);
  const range = useRef<HTMLInputElement>(null);
  const time = useRef<HTMLSpanElement>(null);
  const ring = useRef<HTMLSpanElement>(null);
  const [screen, setScreen] = useState<{ W: number; H: number } | null>(null);
  const [size, setSize] = useState<{ w: number; h: number } | null>(null);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [ink, setInk] = useState<Ink>("did");
  const [shown, setShown] = useState(0); // how many lines are on the picture now
  const [phase, setPhase] = useState<Phase>("ready");
  const [noMic, setNoMic] = useState<NoMic | null>(null);
  const [trouble, setTrouble] = useState<string | null>(null);
  const [learnt, setLearnt] = useState(false); // they have tapped or drawn, so the hint can go

  const [grade] = useState(() => (behind ? GRADES.light : GRADES.full));
  const picture = useMemo(() => size && sizeFor(size.w, size.h, grade.short), [size, grade]);
  const strip = useMemo(() => picture && stripFor(faces, words, picture.w, picture.h), [faces, words, picture]);
  const whole = picture && strip ? { w: picture.w, h: picture.h + strip.high } : null;
  const place = screen && fit(screen.W, screen.H, whole ? whole.w / whole.h : 9 / 16);

  // What the drawing loop reads. It is kept here, not in React's state, so a finger is on the picture the moment it moves.
  const now = useRef({ strokes: open.strokes, live: null as Mark | null, until: 0, dragging: false, long: 0, step: STEP_S as number });
  const want = useRef<number | null>(open.at); // where the video has been asked to go while it is busy
  const asked = useRef(0);
  const primed = useRef(false);
  const rec = useRef<Rec | null>(null);
  const wake = useCallback((ms = 1200) => {
    now.current.until = Math.max(now.current.until, performance.now() + ms);
  }, []);
  const setAll = (next: Stroke[]) => {
    now.current.strokes = next;
    wake();
  };

  // ---- the video --------------------------------------------------------------------------------------------------

  /** Goes to the newest place asked for, one at a time: a phone asked to jump while it is jumping does neither. */
  const pump = useCallback(() => {
    const v = video.current;
    if (!v || !primed.current || want.current === null || (v.seeking && performance.now() - asked.current < SLOW_MS)) return;
    asked.current = performance.now();
    v.currentTime = want.current;
    want.current = null;
    wake();
  }, [wake]);
  const seek = useCallback((to: number) => {
    video.current?.pause();
    want.current = to;
    pump();
  }, [pump]);
  const here = () => want.current ?? video.current?.currentTime ?? 0;
  /** The lines on the picture now. */
  const on = () => showing(now.current.strokes, here(), true, now.current.step);
  const toggle = () => {
    const v = video.current;
    if (!v || !size) return;
    if (!v.paused) return v.pause();
    if (v.currentTime > now.current.long - 0.06) v.currentTime = 0;
    v.playbackRate = speed;
    v.play().catch(() => {}); // a pause that comes first isn't an error
  };
  const ready = (v: HTMLVideoElement) => {
    if (!v.videoWidth) return onCant(); // sound only: a kind of video this browser doesn't know
    now.current.long = Number.isFinite(v.duration) ? v.duration : 0;
    setSize({ w: v.videoWidth, h: v.videoHeight });
    // An iPhone shows nothing, and copies nothing, until a video has been played once.
    const begin = () => {
      if (primed.current || video.current !== v) return;
      primed.current = true;
      v.pause();
      pump();
    };
    v.play().catch(() => {}).finally(begin);
    window.setTimeout(begin, SLOW_MS); // a phone that never answers
  };
  /** While it plays: how far apart its pictures are, for the step buttons. */
  const follow = (v: HTMLVideoElement) => {
    if (!primed.current) return;
    setPlaying(true);
    const times: number[] = [];
    const next = (_: number, frame: { mediaTime: number }) => {
      times.push(frame.mediaTime);
      if (times.length === 40) now.current.step = stepFrom(times);
      else if (!v.paused) v.requestVideoFrameCallback(next);
    };
    v.requestVideoFrameCallback?.(next);
  };

  /** Ends the recording, when there is one. */
  const stop = useCallback((why: Ended = "stop") => {
    if (!rec.current?.run) return;
    setPhase("ending");
    rec.current.run.end(why);
  }, []);

  // ---- drawing it -------------------------------------------------------------------------------------------------

  useEffect(() => {
    const [c, v, at] = [canvas.current, video.current, now.current];
    const g = c?.getContext("2d", { alpha: false });
    if (!c || !v || !g || !picture || !strip) return;
    c.width = picture.w;
    c.height = picture.h + strip.high;
    g.fillStyle = "#000";
    g.fillRect(0, 0, c.width, c.height);
    let id = 0, last = 0, painted = "?", many = -1, gap: number = GAPS[0], took = 0, n = 0;
    const tick = (t: number) => {
      id = requestAnimationFrame(tick);
      const run = rec.current?.run ?? null;
      if (t - last < gap - 4 || (v.paused && !run && !v.seeking && t > at.until)) return;
      // A recording that draws too slowly draws less, evenly. The file is timed by the clock, so the voice stays with it.
      if (run && last) {
        took += t - last;
        if (++n === 45) {
          const next = nextGap(gap, took / n);
          if (next > gap) behind = true;
          gap = next;
          took = n = 0;
        }
      }
      last = t;
      const on = showing(at.strokes, v.currentTime, v.paused && !v.seeking && !at.dragging, at.step);
      const marks = at.live ? [...on, at.live] : on;
      drawPicture(g, v, picture.w, picture.h, marks);
      const inks = inksOf(marks);
      if (inks.join() !== painted) strip.paint(g, picture.h, inks);
      painted = inks.join();
      if (on.length !== many) setShown((many = on.length));

      const share = at.long ? Math.min(1, v.currentTime / at.long) : 0;
      bar.current?.style.setProperty("--at", String(share));
      if (range.current) {
        range.current.value = String(v.currentTime);
        range.current.setAttribute("aria-valuetext", `${v.currentTime.toFixed(1)} seconds`);
      }
      if (!run) return;
      const ms = t - run.from;
      if (time.current) time.current.textContent = timer(Math.max(0, ms));
      ring.current?.style.setProperty("transform", `scale(${1 + 0.3 * (rec.current?.ear?.loud() ?? 0)})`);
      if (ms >= MOST_MS) stop("full");
    };
    wake(3000);
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [picture, strip, wake, stop]);

  // ---- recording --------------------------------------------------------------------------------------------------

  /** Lets go of the microphone, whatever was happening. */
  const letGo = () => {
    rec.current?.mic?.stop();
    rec.current?.ear?.close();
    rec.current = null;
  };
  const begin = async (voice: boolean) => {
    const c = canvas.current;
    if (!c || !picture || phase !== "ready") return;
    setNoMic(null);
    setTrouble(null);
    setPhase("count");
    const mine: Rec = { mic: null, ear: null, run: null, left: { file: open.file, at: here(), strokes: now.current.strokes } };
    rec.current = mine;
    const from = performance.now();
    if (voice) {
      const asking = window.setTimeout(() => setPhase("asking"), ASK_MS);
      const got = await openMic();
      window.clearTimeout(asking);
      if (rec.current !== mine) return void (typeof got === "string" || got.stop()); // they left, or thought better of it
      if (typeof got === "string") {
        rec.current = null;
        setPhase("ready");
        return setNoMic(got);
      }
      mine.mic = got;
      mine.ear = listenTo(got);
      setPhase("count");
    }
    const waited = performance.now() - from;
    await new Promise((done) => window.setTimeout(done, waited > ASK_MS ? COUNT_MS : COUNT_MS - waited));
    if (rec.current !== mine) return;
    const onEnd = async (made: Made | null) => {
      if (rec.current !== mine) return;
      const heard = !mine.mic ? "none" : mine.ear?.heard() === false ? "silent" : "yes";
      if (made && made.ms >= LEAST_MS) {
        video.current?.pause();
        const poster = await posterOf(c);
        letGo();
        return onTake({ ...made, voice: heard, poster, size: { w: c.width, h: c.height } }, mine.left);
      }
      letGo();
      setPhase("ready");
      setTrouble(made ? "That was too short to keep. Tap once to start, and once to stop." : "That didn't record. Try it again.");
    };
    try {
      mine.run = record({ canvas: c, sound: mine.mic, bits: grade.bits, onEnd });
      setPhase("live");
    } catch {
      letGo();
      setPhase("ready");
      setTrouble("That didn't record. Try it again.");
    }
  };
  const cancel = () => {
    letGo();
    setPhase("ready");
  };
  const close = useCallback(() => (rec.current?.run ? stop() : onClose()), [stop, onClose]);

  // The phone's own way back, which on an iPhone is a swipe from the edge of a picture they are drawing on, closes this
  // screen or stops the recording. Without its own place in the history it would leave the page, and lose the clip.
  const wentBack = useEffectEvent(() => close());
  useEffect(() => {
    const at = window.location.href;
    let mine = false;
    const enter = window.setTimeout(() => {
      window.history.pushState(window.history.state, "", at);
      mine = true;
    });
    const back = () => {
      if (!mine) return;
      mine = false;
      wentBack();
    };
    window.addEventListener("popstate", back);
    return () => {
      window.clearTimeout(enter);
      window.removeEventListener("popstate", back);
      if (mine && window.location.href === at) window.history.back();
    };
  }, []);

  // Leaving the screen, by any way out, lets go of the microphone at once.
  useEffect(() => () => {
    const held = rec.current;
    rec.current = null;
    held?.run?.end("stop");
    held?.mic?.stop();
    held?.ear?.close();
  }, []);

  // ---- the screen -------------------------------------------------------------------------------------------------

  useEffect(() => {
    const el = room.current;
    if (!el) return;
    const measure = new ResizeObserver(() => setScreen({ W: el.clientWidth, H: el.clientHeight }));
    measure.observe(el);
    const header = document.querySelector("header");
    header?.setAttribute("inert", "");
    box.current?.focus({ preventScroll: true });
    // The page mustn't slide about under a finger that is drawing.
    const still = (e: TouchEvent) => e.cancelable && e.preventDefault();
    const pic = canvas.current;
    pic?.addEventListener("touchstart", still, { passive: false });
    return () => {
      measure.disconnect();
      header?.removeAttribute("inert");
      pic?.removeEventListener("touchstart", still);
    };
  }, []);
  const onKey = (e: KeyboardEvent) => {
    const own = e.target instanceof Element && e.target.closest("button, input");
    if (e.key === "Escape") close();
    else if (own) return;
    else if (e.key === " ") toggle();
    else if (e.key === "ArrowLeft" || e.key === "ArrowRight") step(e.key === "ArrowLeft" ? -1 : 1);
    else return;
    e.preventDefault();
  };
  const step = (by: 1 | -1) => seek(stepTo(here(), by, now.current.step, now.current.long));

  // ---- a finger on the picture --------------------------------------------------------------------------------------

  const path = useRef<{ id: number; from: Point; start: Point; at: Point[] | null } | null>(null);
  /** Where a finger is on the picture part of the canvas, 0 to 1 across and down it. */
  const spot = (e: PointerEvent): Point => {
    const r = e.currentTarget.getBoundingClientRect();
    const inside = (n: number) => Math.min(1, Math.max(0, n));
    return [inside((e.clientX - r.left) / r.width), inside(((e.clientY - r.top) / r.height) * (whole && picture ? whole.h / picture.h : 1))];
  };
  const press = (e: PointerEvent<HTMLCanvasElement>) => {
    if (e.button !== 0 || path.current || !size) return; // a second finger is a hand holding the phone
    e.currentTarget.setPointerCapture(e.pointerId);
    path.current = { id: e.pointerId, from: [e.clientX, e.clientY], start: spot(e), at: null };
  };
  const move = (e: PointerEvent<HTMLCanvasElement>) => {
    const p = path.current;
    if (p?.id !== e.pointerId) return;
    if (!p.at) {
      if (Math.hypot(e.clientX - p.from[0], e.clientY - p.from[1]) < TAP_PX) return;
      video.current?.pause(); // nobody can draw on something that's moving
      p.at = [p.start];
      setLearnt(true);
    }
    p.at.push(spot(e));
    now.current.live = { ink, tool: "pen", at: p.at };
    wake();
  };
  const lift = (e: PointerEvent<HTMLCanvasElement>) => {
    const p = path.current;
    if (p?.id !== e.pointerId || !picture) return;
    path.current = null;
    now.current.live = null;
    wake();
    if (p.at) return setAll([...now.current.strokes, { ink, ...tidied(p.at, picture.w / picture.h), when: here() }]);
    if (e.type !== "pointerup") return;
    setLearnt(true);
    toggle();
  };

  // ---- what is on it ------------------------------------------------------------------------------------------------

  const undo = () => {
    const newest = on().at(-1);
    setAll(now.current.strokes.filter((s) => s !== newest));
  };
  const clear = () => {
    const gone = on();
    setAll(now.current.strokes.filter((s) => !gone.includes(s)));
  };

  const busy = phase === "asking" || phase === "ending";
  const live = phase === "live" || phase === "ending";
  const as = place?.as ?? "sides";
  const help = noMic && noMicWords(noMic, navigator.userAgent);
  const cell = { did: "They did", do: "Do this" } satisfies Record<Ink, string>;
  return (
    <div ref={box} tabIndex={-1} role="dialog" aria-modal="true" aria-labelledby={ids.title} onKeyDown={onKey} className="fixed inset-0 z-50 touch-none overflow-hidden overscroll-none bg-black pt-[max(6px,env(safe-area-inset-top))] pr-[env(safe-area-inset-right)] pb-[env(safe-area-inset-bottom)] pl-[env(safe-area-inset-left)] outline-none select-none [-webkit-touch-callout:none]">
      <h1 id={ids.title} className="sr-only">
        {name ? `A clip for ${name}` : "A clip to send"}
      </h1>
      <div ref={room} className="grid size-full" style={GRID[as](screen?.W ?? 0)}>
        <div style={{ gridArea: "out" }} className={cn("flex items-center", as === "sides" ? "flex-col pt-1" : "justify-between gap-3 px-2")}>
          <Button variant="outline" onClick={close} disabled={phase === "ending"} aria-label={live ? "Close. What you've said so far is kept." : "Close this video"} className="size-11 border-transparent! p-0!">
            <X aria-hidden className="size-5" />
          </Button>
          {as !== "sides" && name && <span className={cn(mono.label, "min-w-0 truncate pr-2 text-(--soft)")}>For {name}</span>}
        </div>

        <div style={{ gridArea: "stage" }} className="grid min-h-0 min-w-0 place-items-center">
          <div className="relative" style={place ? { width: place.w, height: place.h } : undefined}>
            <video
              ref={video}
              src={urlOf(open.file)}
              muted
              playsInline
              preload="auto"
              disablePictureInPicture
              aria-hidden
              onLoadedMetadata={(e) => ready(e.currentTarget)}
              onError={onCant}
              onPlay={(e) => follow(e.currentTarget)}
              onPause={() => {
                setPlaying(false);
                wake();
              }}
              onSeeked={() => {
                wake();
                pump();
              }}
              onLoadedData={() => wake()}
              className="pointer-events-none absolute inset-x-0 top-0 w-full"
            />
            <canvas
              ref={canvas}
              role="img"
              aria-label="The video. Tap it to play or stop, drag on it to draw."
              onPointerDown={press}
              onPointerMove={move}
              onPointerUp={lift}
              onPointerCancel={lift}
              className={cn("absolute inset-0 size-full cursor-crosshair touch-none outline outline-1", live ? "outline-(--live)" : "outline-(--line)")}
            />
            {(phase === "ready" || phase === "live") && size && !learnt && (
              <span className={cn(mono.label, "pointer-events-none absolute inset-x-0 top-0 bg-black/70 px-3 py-2.5 text-center leading-5 text-balance text-foreground")}>Tap to play. Drag to draw.</span>
            )}
            {!size && <Over>Opening the video</Over>}
            {phase === "asking" && <Over note="It's on only while you record.">Allow the microphone</Over>}
            {phase === "count" && <Over>Get ready</Over>}
            {phase === "ending" && <Over>Saving</Over>}
          </div>
        </div>

        <div style={{ gridArea: "bar" }} className="flex min-w-0 items-center px-1">
          <Step label="Back one frame" onClick={() => step(-1)}>
            <ChevronLeft aria-hidden />
          </Step>
          <Bar bar={bar} range={range} id={ids.bar} long={() => now.current.long} here={here} onSeek={seek} onDrag={(d) => {
            now.current.dragging = d;
            wake();
          }} />
          <Step label="On one frame" onClick={() => step(1)}>
            <ChevronRight aria-hidden />
          </Step>
        </div>

        <div style={{ gridArea: "tools" }} role="group" aria-label="Drawing" className={cn("flex gap-1", as === "sides" ? "flex-col justify-end pr-1 pb-1" : "items-center justify-center")}>
          {INKS.map((i) => (
            <Tool key={i} label={cell[i]} says={INK_WORDS[i].coach} pressed={ink === i} onClick={() => setInk(i)}>
              <span aria-hidden className="my-[7px] h-[4px] w-6" style={{ background: INK_COLOUR[i] }} />
            </Tool>
          ))}
          <Tool label="Undo" says="Undo the last line" disabled={!shown} onClick={undo}>
            <Undo2 aria-hidden />
          </Tool>
          <Tool label="Clear" says="Clear the lines" disabled={!shown} onClick={clear}>
            <Trash2 aria-hidden />
          </Tool>
        </div>

        <div style={{ gridArea: "deck" }} className={cn("grid items-center", as === "beside" ? "content-center justify-items-center gap-4" : "grid-cols-[1fr_auto_1fr] justify-items-center")}>
          <Button variant="outline" onClick={toggle} aria-label={playing ? "Stop the video" : "Play the video"} className={cn("size-14 p-0! text-foreground!", as === "beside" && "order-2")}>
            {playing ? <Pause aria-hidden className="size-5" /> : <Play aria-hidden className="size-5" />}
          </Button>
          <button
            type="button"
            disabled={!size || busy}
            onClick={() => (live ? stop() : phase === "count" ? cancel() : void begin(true))}
            aria-label={live ? "Stop recording" : phase === "count" ? "Cancel" : "Record, with your voice"}
            className="relative grid size-20 place-items-center rounded-full disabled:opacity-50"
          >
            <span ref={ring} aria-hidden className={cn("absolute inset-0 rounded-full border-2", live ? "border-(--live)" : "border-foreground")} />
            {live ? (
              <span className="grid size-[72px] place-content-center justify-items-center gap-1.5 rounded-full bg-black">
                <span ref={time} className="font-mono text-[17px] leading-none text-foreground tabular-nums">
                  0:00
                </span>
                <span aria-hidden className="size-3.5 bg-(--live)" />
              </span>
            ) : (
              <span className={cn("grid size-[66px] place-items-center rounded-full bg-(--live) text-black transition-transform", phase !== "ready" && "scale-75")}>
                <Mic aria-hidden className="size-7 stroke-[1.75]" />
              </span>
            )}
          </button>
          <Segments aria-label="Speed" className={cn("[&>*]:min-w-11! [&>*]:px-0! [&>*]:text-[14px]! [&>*]:tracking-normal!", as === "beside" && "order-3")}>
            {SPEEDS.map(([s, text, says]) => (
              <Segment key={s} pressed={speed === s} aria-label={says} onClick={() => {
                setSpeed(s);
                if (video.current) video.current.playbackRate = s;
              }}>
                {text}
              </Segment>
            ))}
          </Segments>
        </div>
      </div>

      <p role="status" className="sr-only">
        {phase === "live" ? "Recording" : phase === "count" ? "Get ready" : ""}
      </p>
      {(help || trouble) && phase === "ready" && (
        <div role="alert" className="absolute inset-x-0 bottom-0 z-10 flex justify-center border-t border-(--line-strong) bg-black px-(--ghost-gutter) pt-5 pb-[max(20px,env(safe-area-inset-bottom))]">
          <div className="flex w-full max-w-[520px] flex-col gap-4">
            <div className="flex flex-col gap-1.5">
              <p className="text-[19px] leading-tight">{help ? help.what : trouble}</p>
              {help && <p className="text-[15px] leading-relaxed text-pretty text-(--soft)">{help.how}</p>}
            </div>
            <div className="flex gap-2.5">
              <Button onClick={() => void begin(true)} className="h-14 flex-1">
                Try again
              </Button>
              <Button variant="outline" onClick={() => (help ? void begin(false) : setTrouble(null))} className="h-14 flex-1">
                {help ? "Without my voice" : "Not yet"}
              </Button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

/** Where everything goes, each way round. The sizes are ROOM's, which is what the picture was fitted to. */
const px = (n: number) => `${n}px`;
const GRID: Record<Fit["as"], (W: number) => CSSProperties> = {
  sides: () => ({ gridTemplateAreas: '"out stage tools" "bar bar bar" "deck deck deck"', gridTemplateColumns: `${px(ROOM.side)} minmax(0,1fr) ${px(ROOM.side)}`, gridTemplateRows: `minmax(0,1fr) ${px(ROOM.bar)} ${px(ROOM.deck)}` }),
  rows: () => ({ gridTemplateAreas: '"out" "stage" "tools" "bar" "deck"', gridTemplateColumns: "minmax(0,1fr)", gridTemplateRows: `${px(ROOM.top)} minmax(0,1fr) ${px(ROOM.tools)} ${px(ROOM.bar)} ${px(ROOM.deck)}` }),
  beside: (W) => ({ gridTemplateAreas: '"stage out" "stage deck" "stage tools" "bar tools"', gridTemplateColumns: `minmax(0,1fr) ${px(panelOf(W))}`, gridTemplateRows: `${px(ROOM.top)} minmax(0,1fr) ${px(ROOM.tools - ROOM.bar + 16)} ${px(ROOM.bar)}` }),
};

/** A line in the middle of the picture. It isn't on the clip. */
const Over = ({ note, children }: { note?: string; children: ReactNode }) => (
  <span className="pointer-events-none absolute inset-0 grid place-content-center gap-2 bg-black/60 p-4 text-center">
    <span className="ghost-swing-display text-[clamp(26px,7vw,40px)] leading-[1.05] text-balance">{children}</span>
    {note && <span className="text-[15px] leading-snug text-balance">{note}</span>}
  </span>
);

const Step = ({ label, onClick, children }: { label: string; onClick: () => void; children: ReactNode }) => (
  <Button variant="ghost" aria-label={label} title={label} onClick={onClick} className="size-11 p-0! text-(--soft)!">
    {children}
  </Button>
);

/** A picture of what it does, with its name under it. */
const Tool = ({ label, says, pressed, disabled, onClick, children }: { label: string; says: string; pressed?: boolean; disabled?: boolean; onClick: () => void; children: ReactNode }) => (
  <button
    type="button"
    aria-label={says}
    title={says}
    aria-pressed={pressed}
    disabled={disabled}
    onClick={onClick}
    className={cn("flex min-h-13 w-full max-w-[74px] min-w-13 flex-col items-center justify-center gap-1 border px-0.5 py-1 font-mono text-[11.5px] leading-[1.15] tracking-[0.03em] uppercase disabled:opacity-35 [&_svg]:size-[18px] [&_svg]:stroke-[1.5]", pressed ? "border-foreground text-foreground" : "border-transparent text-(--soft)")}
  >
    {children}
    {label}
  </button>
);

type BarProps = {
  bar: React.RefObject<HTMLDivElement | null>;
  range: React.RefObject<HTMLInputElement | null>;
  id: string;
  long: () => number;
  here: () => number;
  onSeek: (to: number) => void;
  onDrag: (on: boolean) => void;
};
/** The whole video as one line. A tap goes there, and a drag moves from where it is: far with a quick finger, a frame at
 *  a time with a slow one. */
function Bar({ bar, range, id, long, here, onSeek, onDrag }: BarProps) {
  const drag = useRef<{ x: number; t: number; from: number; at: number; moved: boolean } | null>(null);
  const down = (e: PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || !long()) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { x: e.clientX, t: e.timeStamp, from: e.clientX, at: here(), moved: false };
  };
  const move = (e: PointerEvent<HTMLDivElement>) => {
    const d = drag.current;
    if (!d) return;
    if (!d.moved) {
      if (Math.abs(e.clientX - d.from) < 4) return;
      d.moved = true;
      onDrag(true);
    }
    d.at = dragTo(d.at, e.clientX - d.x, e.timeStamp - d.t, e.currentTarget.clientWidth, long());
    [d.x, d.t] = [e.clientX, e.timeStamp];
    onSeek(d.at);
  };
  const up = (e: PointerEvent<HTMLDivElement>) => {
    const d = drag.current;
    drag.current = null;
    if (!d) return;
    if (d.moved) return onDrag(false);
    if (e.type !== "pointerup") return;
    const r = e.currentTarget.getBoundingClientRect();
    onSeek(Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)) * long());
  };
  return (
    <div ref={bar} onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up} className="relative h-12 min-w-0 flex-1 cursor-ew-resize touch-none has-[:focus-visible]:outline has-[:focus-visible]:outline-1 has-[:focus-visible]:outline-foreground">
      <label htmlFor={id} className="sr-only">
        Where in the video
      </label>
      <input ref={range} id={id} type="range" min={0} max={long() || 1} step={STEP_S} defaultValue={0} onChange={(e) => onSeek(Number(e.target.value))} className="pointer-events-none absolute inset-0 size-full opacity-0" />
      <span aria-hidden className="absolute inset-x-0 top-1/2 h-px bg-(--line-strong)" />
      <span aria-hidden className="absolute inset-x-0 top-1/2 h-0.5 -translate-y-1/2 origin-left bg-foreground" style={{ transform: "translateY(-50%) scaleX(var(--at,0))" }} />
      <span aria-hidden className="absolute top-1/2 h-6 w-[3px] -translate-1/2 bg-foreground" style={{ left: "calc(var(--at,0) * 100%)" }} />
    </div>
  );
}
