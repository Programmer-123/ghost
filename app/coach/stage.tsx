"use client";

// Finding a frame in a player's video, and drawing on it. The video is opened from the coach's own phone and stays
// there: the page plays it, copies the one frame the coach picks, and lets go of the rest. Two fingers zoom in both
// steps. One finger moves the picture while finding, and draws while drawing.

import { useEffect, useId, useRef, useState, type PointerEvent, type ReactNode } from "react";
import { ArrowUpRight, ChevronLeft, ChevronRight, Circle, Hand, Minus, Pause, PencilLine, Play, Slash, Plus, Trash2, Undo2, Video } from "lucide-react";
import { Segment, Segments } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { INKS, INK_COLOUR, STEP_S, WHOLE, WINDOW, closeOn, drawMarks, filling, markFrom, meant, panBy, place, stepFrom, stepTo, toPicture, zoomAt, type Ink, type Mark, type Point, type Shape, type Size, type Tool, type View } from "./frame";
import type { Still } from "./stills";
import { INK_WORDS } from "./words";

/** Long side of the frame that is kept: sharp on a phone when zoomed in, small enough to keep. */
const KEPT_PX = 1600;
/** How long to wait on a video that hasn't answered before carrying on without it. */
const SLOW_MS = 1500;

const urls = new WeakMap<Blob, string>();
/** An address the page can show a file at. One for each file, for as long as the page is open. */
export function urlOf(blob: Blob): string {
  const url = urls.get(blob) ?? URL.createObjectURL(blob);
  urls.set(blob, url);
  return url;
}

/** The file is done with, so the browser can let go of it. Without this a page drawn on every pause in typing stays. */
export function forget(blob: Blob) {
  const url = urls.get(blob);
  if (url) URL.revokeObjectURL(url);
  urls.delete(blob);
}

/** Where the picture sits in the window, as percentages, so it needs no measuring. */
export function spot(view: View, size: Size, [W, H] = WINDOW) {
  const b = place(view, size, W, H);
  return { left: `${(100 * b.left) / W}%`, top: `${(100 * b.top) / H}%`, width: `${(100 * b.width) / W}%`, height: `${(100 * b.height) / H}%` };
}

function Marks({ marks, view, size }: { marks: readonly Mark[]; view: View; size: Size }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const g = canvas.current?.getContext("2d");
    if (!g) return;
    g.clearRect(0, 0, 800, 1000);
    drawMarks(g, marks, place(view, size, 800, 1000), 8);
  }, [marks, view, size]);
  return <canvas ref={canvas} width={800} height={1000} aria-hidden className="pointer-events-none absolute inset-0 size-full" />;
}

/** A kept frame, as it was framed. */
export function StillView({ still, alt, marks = false, className }: { still: Still; alt: string; marks?: boolean; className?: string }) {
  return (
    <span className={cn("relative block aspect-4/5 overflow-hidden border bg-black", className)}>
      {/* eslint-disable-next-line @next/next/no-img-element -- a picture from the coach's own phone, which no server can resize */}
      <img src={urlOf(still.image)} alt={alt} className="absolute max-w-none" style={spot(still.view, still)} />
      {marks && <Marks marks={still.marks} view={still.view} size={still} />}
    </span>
  );
}

type StageProps = {
  size: Size;
  view: View;
  onView: (next: (v: View) => View) => void;
  /** Given while drawing: one finger's path so far, whether it has lifted, or null when a second finger came down. */
  onStroke?: (path: Point[] | null, lifted: boolean) => void;
  label: string;
  /** The window's shape: a swing's, unless it says. */
  win?: Shape;
  children: ReactNode;
};

export function Stage({ size, view, onView, onStroke, label, win = WINDOW, children }: StageProps) {
  const [W, H] = win;
  const el = useRef<HTMLDivElement>(null);
  const down = useRef(new Map<number, Point>());
  const path = useRef<Point[] | null>(null);
  const tap = useRef<Point | null>(null); // where a finger went down, until it moves or another joins it

  // A pinch on a laptop's trackpad. Plain scrolling is left to the page.
  useEffect(() => {
    const at = el.current;
    const onWheel = (e: WheelEvent) => {
      if (!e.ctrlKey || !at) return;
      e.preventDefault();
      const r = at.getBoundingClientRect();
      onView((v) => zoomAt(v, size, Math.exp(-e.deltaY / 120), (e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height, win));
    };
    at?.addEventListener("wheel", onWheel, { passive: false });
    return () => at?.removeEventListener("wheel", onWheel);
  }, [onView, size, win]);

  const where = (e: PointerEvent): Point => {
    const r = e.currentTarget.getBoundingClientRect();
    return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
  };
  const start = (e: PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || down.current.size > 1) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const at = where(e);
    down.current.set(e.pointerId, at);
    tap.current = down.current.size === 1 && !onStroke ? at : null;
    if (down.current.size === 1 && onStroke) path.current = [toPicture(view, size, ...at, win)];
    else if (path.current) {
      path.current = null;
      onStroke?.(null, true);
    }
  };
  const move = (e: PointerEvent<HTMLDivElement>) => {
    const was = down.current.get(e.pointerId);
    if (!was) return;
    const at = where(e);
    if (tap.current && Math.hypot(at[0] - tap.current[0], at[1] - tap.current[1]) > 0.03) tap.current = null;
    const other = [...down.current].find(([id]) => id !== e.pointerId)?.[1];
    if (other) {
      const wide = (a: Point) => Math.hypot((a[0] - other[0]) * W, (a[1] - other[1]) * H);
      const by = wide(at) / Math.max(0.05, wide(was));
      const mid: Point = [(at[0] + other[0]) / 2, (at[1] + other[1]) / 2];
      onView((v) => zoomAt(panBy(v, size, (at[0] - was[0]) / 2, (at[1] - was[1]) / 2, win), size, by, ...mid, win));
    } else if (path.current) {
      path.current = [...path.current, toPicture(view, size, ...at, win)];
      onStroke?.(path.current, false);
    } else if (!onStroke) onView((v) => panBy(v, size, at[0] - was[0], at[1] - was[1], win));
    down.current.set(e.pointerId, at);
  };
  const end = (e: PointerEvent<HTMLDivElement>) => {
    if (!down.current.delete(e.pointerId)) return;
    if (tap.current && e.type === "pointerup" && view.zoom < filling(size, win)) {
      const [px, py] = tap.current;
      onView((v) => closeOn(v, size, px, py, win));
    }
    tap.current = null;
    if (!path.current) return;
    onStroke?.(path.current, true);
    path.current = null;
  };
  return (
    <div
      ref={el}
      role="group"
      aria-label={label}
      onPointerDown={start}
      onPointerMove={move}
      onPointerUp={end}
      onPointerCancel={end}
      // With the whole picture showing there is nothing to move, so a finger can still scroll the page.
      style={{ aspectRatio: W / H }}
      className={cn("relative w-full overflow-hidden border bg-black select-none [-webkit-touch-callout:none]", onStroke ? "cursor-crosshair touch-none" : view.zoom > 1 ? "cursor-grab touch-none" : "touch-pan-y")}
    >
      {children}
    </div>
  );
}

export function Zoom({ size, onView, win }: { size: Size; onView: StageProps["onView"]; win?: Shape }) {
  return (
    <span className="flex">
      <Tap label="Zoom out" onClick={() => onView((v) => zoomAt(v, size, 1 / 1.35, 0.5, 0.5, win))}>
        <Minus aria-hidden />
      </Tap>
      <Tap label="Zoom in" onClick={() => onView((v) => zoomAt(v, size, 1.35, 0.5, 0.5, win))} className="-ml-px">
        <Plus aria-hidden />
      </Tap>
    </span>
  );
}

function Tap({ label, className, ...props }: { label: string; pressed?: boolean } & Omit<React.ComponentProps<typeof Button>, "aria-label">) {
  return <Button type="button" variant="outline" aria-label={label} title={label} className={cn("size-11 shrink-0 p-0!", className)} {...props} />;
}

const seconds = (t: number) => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, "0")}`;

/** The window's width: the column's, or as wide as leaves room on the screen for the controls under it. Never so narrow
 *  that the controls wrap, which on a short phone means a little scrolling instead. */
export const FIT = "mx-auto w-full max-w-[max(340px,calc((100svh-20rem)*0.8))] lg:mx-0";

/** A video or photo that has been opened, and where in it the coach had got to. */
export type Clip = { file: File; photo: boolean; at: number; view: View };
type FindProps = {
  /** The button that keeps the frame. */
  action: string;
  /** What to look for, over the window. */
  children?: ReactNode;
  /** The clip to carry on with, when they come back for another frame. */
  from?: Clip | null;
  /** A picture on the page itself to try it with, for a coach who is only looking round. */
  example?: string;
  onKeep: (s: Still, from: Clip) => void;
};

/** Opens a video or a photo from this phone, finds the moment, and keeps that one frame. */
export function FindFrame({ action, children, from = null, example, onKeep }: FindProps) {
  const [clip, setClip] = useState(from);
  const [size, setSize] = useState<Size | null>(null);
  const [view, setView] = useState(from?.view ?? WHOLE);
  const [trouble, setTrouble] = useState<string | null>(null);
  const [time, setTime] = useState(from?.at ?? 0);
  const [long, setLong] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [slow, setSlow] = useState(false);
  const [busy, setBusy] = useState(false);
  const video = useRef<HTMLVideoElement>(null);
  const image = useRef<HTMLImageElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const step = useRef(STEP_S);
  const want = useRef<number | null>(null); // where the scrubber got to while the video was still starting or seeking
  const asked = useRef(0); // when the last seek began
  const primed = useRef(false);
  const scrubId = useId();

  const choose = (file: File | undefined, at: View = WHOLE) => {
    if (!file) return;
    video.current?.pause();
    primed.current = false;
    step.current = STEP_S;
    want.current = null;
    setClip({ file, photo: file.type.startsWith("image/"), at: 0, view: at });
    setSize(null);
    setView(at);
    setTrouble(null);
    setTime(0);
    setLong(0);
    setPlaying(false);
  };
  // The page may not fetch anything, so its own picture is copied off the screen like any other frame.
  const tryExample = async (src: string) => {
    setBusy(true);
    const img = new Image();
    img.src = src;
    const canvas = document.createElement("canvas");
    const made = await img.decode().then(() => {
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      canvas.getContext("2d")?.drawImage(img, 0, 0);
      return new Promise<Blob | null>((done) => canvas.toBlob(done, "image/jpeg", 0.95));
    }).catch(() => null);
    setBusy(false);
    // It opens close enough to see the player from head to feet, as a coach would frame it.
    if (made) choose(new File([made], "example.jpg", { type: "image/jpeg" }), zoomAt(WHOLE, { w: canvas.width, h: canvas.height }, 1.35 ** 2));
    else setTrouble("The example didn't load. Check your signal and try again.");
  };
  const cant = () => {
    setSize(null);
    setTrouble(clip?.photo ? "This browser can't open that photo. Try it on your phone." : "This browser can't open that video. Try it on your phone, or a copy that has been sent on WhatsApp.");
  };
  const ready = (v: HTMLVideoElement) => {
    if (!v.videoWidth) return cant(); // sound only: a video format this browser doesn't know
    setSize({ w: v.videoWidth, h: v.videoHeight });
    setLong(Number.isFinite(v.duration) ? v.duration : 0);
    // An iPhone shows nothing, and copies nothing, until a video has been played once. A seek that comes before that
    // is done waits for it, or the two trip over each other.
    const begin = () => {
      if (primed.current || video.current !== v) return;
      primed.current = true;
      v.pause();
      move(v, want.current ?? clip?.at ?? 0);
    };
    v.play().catch(() => {}).finally(begin);
    window.setTimeout(begin, SLOW_MS); // a phone that never answers
  };
  const move = (v: HTMLVideoElement, to: number) => {
    want.current = null;
    asked.current = performance.now();
    v.currentTime = to;
  };
  const seek = (to: number) => {
    const v = video.current;
    if (!v) return;
    setTime(to);
    if (!primed.current) {
      want.current = to;
      return;
    }
    v.pause();
    if (v.seeking && performance.now() - asked.current < SLOW_MS) want.current = to;
    else move(v, to);
  };
  const seeked = (v: HTMLVideoElement) => {
    if (primed.current && want.current !== null) move(v, want.current);
  };
  // While it plays: the time under the scrubber, and how far apart its frames are, for the step buttons.
  const follow = (v: HTMLVideoElement) => {
    if (!primed.current) return;
    setPlaying(true);
    const times: number[] = [];
    const next = (_: number, frame: { mediaTime: number }) => {
      if (v.paused) return;
      times.push(frame.mediaTime);
      if (times.length === 40) step.current = stepFrom(times);
      setTime(frame.mediaTime);
      v.requestVideoFrameCallback(next);
    };
    v.requestVideoFrameCallback?.(next);
  };
  const toggle = () => {
    const v = video.current;
    if (!v || !primed.current) return;
    if (!v.paused) return v.pause();
    v.playbackRate = slow ? 0.25 : 1;
    v.play().catch(cant);
  };
  const speed = () => {
    if (video.current) video.current.playbackRate = slow ? 1 : 0.25;
    setSlow(!slow);
  };
  const keep = async () => {
    const shown = clip?.photo ? image.current : video.current;
    if (!clip || !shown || !size) return;
    setBusy(true);
    if (shown instanceof HTMLVideoElement) {
      shown.pause();
      for (const end = performance.now() + SLOW_MS; shown.seeking && performance.now() < end; ) await new Promise((done) => window.setTimeout(done, 30));
    }
    const k = Math.min(1, KEPT_PX / Math.max(size.w, size.h));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(size.w * k);
    canvas.height = Math.round(size.h * k);
    const g = canvas.getContext("2d");
    g?.drawImage(shown, 0, 0, canvas.width, canvas.height);
    const there = g?.getImageData(canvas.width >> 1, canvas.height >> 1, 1, 1).data[3]; // see-through = nothing was copied
    const blob = there ? await new Promise<Blob | null>((done) => canvas.toBlob(done, "image/jpeg", 0.92)) : null;
    setBusy(false);
    if (blob) onKeep({ image: blob, w: canvas.width, h: canvas.height, view, marks: [] }, { ...clip, at: time, view });
    else setTrouble("That frame didn't come through. Play the video for a moment, pause it, and try again.");
  };

  const picker = <input ref={input} type="file" accept="video/*,image/*" className="sr-only" tabIndex={-1} aria-hidden onClick={(e) => (e.currentTarget.value = "")} onChange={(e) => choose(e.target.files?.[0])} />;
  if (!clip || (trouble && !size)) {
    return (
      <div className={cn("flex flex-col gap-4", FIT)}>
        {children}
        <div
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            choose(e.dataTransfer.files[0]);
          }}
          className="ghost-hud relative flex aspect-4/5 flex-col items-center justify-center gap-5 p-6 text-center"
        >
          {picker}
          {trouble && (
            <p role="alert" className="text-[15px] leading-relaxed text-balance">
              {trouble}
            </p>
          )}
          <Button type="button" onClick={() => input.current?.click()} className="h-14 w-60">
            <Video aria-hidden /> {trouble ? "Choose another" : "Choose a video"}
          </Button>
          {example && (
            <Button type="button" variant="outline" disabled={busy} onClick={() => void tryExample(example)} className="-mt-2.5 h-14 w-60">
              Use an example swing
            </Button>
          )}
          <p className="max-w-[26em] text-[14px] leading-relaxed text-balance text-(--soft)">Sent on WhatsApp? Save it to your photos first. The video stays on this phone and is never uploaded.</p>
        </div>
      </div>
    );
  }
  const whole = size ?? { w: WINDOW[0], h: WINDOW[1] };
  return (
    <div className={cn("flex flex-col gap-3", FIT)}>
      {children}
      {picker}
      <Stage size={whole} view={view} onView={setView} label="The video. Pinch or use the zoom buttons to get closer.">
        {clip.photo ? (
          // eslint-disable-next-line @next/next/no-img-element -- a photo from the coach's own phone, which no server can resize
          <img
            ref={image}
            src={urlOf(clip.file)}
            alt="The photo you chose"
            onLoad={(e) => setSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
            onError={cant}
            className="pointer-events-none absolute max-w-none"
            style={spot(view, whole)}
          />
        ) : (
          <video
            key={urlOf(clip.file)}
            ref={video}
            src={urlOf(clip.file)}
            muted
            playsInline
            preload="auto"
            onLoadedMetadata={(e) => ready(e.currentTarget)}
            onError={cant}
            onPlay={(e) => follow(e.currentTarget)}
            onPause={() => setPlaying(false)}
            onSeeked={(e) => seeked(e.currentTarget)}
            onTimeUpdate={(e) => primed.current && !e.currentTarget.paused && setTime(e.currentTarget.currentTime)}
            className="pointer-events-none absolute max-w-none"
            style={spot(view, whole)}
          />
        )}
        {size && view.zoom < filling(size) && size.w > size.h && (
          <span className={cn(mono.label, "pointer-events-none absolute inset-x-0 bottom-0 p-4 text-center text-(--soft)")}>Tap the player to get closer</span>
        )}
      </Stage>
      {!clip.photo && (
        <div className="flex items-center gap-3">
          <label htmlFor={scrubId} className="sr-only">
            Where in the video
          </label>
          <input
            id={scrubId}
            type="range"
            min={0}
            max={long || 1}
            step={0.001}
            value={Math.min(time, long)}
            disabled={!long}
            onChange={(e) => seek(Number(e.target.value))}
            aria-valuetext={`${time.toFixed(1)} seconds`}
            className="ghost-swing-range h-11! flex-1 [&::-webkit-slider-thumb]:mt-3!"
            style={{ "--fill": `${long ? (100 * time) / long : 0}%` } as React.CSSProperties}
          />
          <span className={cn(mono.value, "w-12 shrink-0 text-right text-[13px] text-(--soft)")}>{seconds(time)}</span>
        </div>
      )}
      <div className="flex flex-wrap items-center justify-between gap-2">
        {!clip.photo && (
          <span className="flex">
            <Tap label="Back one frame" onClick={() => seek(stepTo(time, -1, step.current, long))}>
              <ChevronLeft aria-hidden />
            </Tap>
            <Tap label={playing ? "Pause" : "Play"} onClick={toggle} className="-ml-px w-14">
              {playing ? <Pause aria-hidden /> : <Play aria-hidden />}
            </Tap>
            <Tap label="On one frame" onClick={() => seek(stepTo(time, 1, step.current, long))} className="-ml-px">
              <ChevronRight aria-hidden />
            </Tap>
            <Button type="button" variant="outline" aria-pressed={slow} aria-label="Slow motion" onClick={speed} className="-ml-px h-11 px-3! aria-pressed:border-foreground aria-pressed:text-foreground">
              Slow
            </Button>
          </span>
        )}
        <Zoom size={whole} onView={setView} />
      </div>
      {trouble && (
        <p role="alert" className="text-[14px] leading-relaxed text-(--soft)">
          {trouble}
        </p>
      )}
      <div className="flex gap-2.5">
        <Button type="button" onClick={keep} disabled={!size || busy} className="h-14 flex-1">
          {action}
        </Button>
        <Button type="button" variant="outline" onClick={() => input.current?.click()} className="h-14">
          Change
        </Button>
      </div>
    </div>
  );
}

const TOOL_ICONS: [Tool | "move", string, typeof Hand][] = [["line", "Line", Slash], ["arrow", "Arrow", ArrowUpRight], ["circle", "Circle", Circle], ["pen", "Pen", PencilLine], ["move", "Move the picture", Hand]];

/** Drawing on the kept frame, in the two colours that mean something: what they did, and what to do. */
export function DrawOn({ still, onStill }: { still: Still; onStill: (next: (s: Still) => Still) => void }) {
  const [tool, setTool] = useState<Tool | "move">("line");
  const [ink, setInk] = useState<Ink>("did");
  const [live, setLive] = useState<Mark | null>(null);
  const setView: StageProps["onView"] = (next) => onStill((s) => ({ ...s, view: next(s.view) }));
  const stroke = (path: Point[] | null, lifted: boolean) => {
    if (tool === "move") return;
    const mark = path && markFrom(ink, tool, path);
    setLive(lifted ? null : mark);
    if (lifted && mark && meant(mark, still.view)) onStill((s) => ({ ...s, marks: [...s.marks, mark] }));
  };
  return (
    <div className={cn("flex flex-col gap-3", FIT)}>
      <Stage size={still} view={still.view} onView={setView} onStroke={tool === "move" ? undefined : stroke} label="Their swing. Draw on it with a finger, or zoom with two.">
        {/* eslint-disable-next-line @next/next/no-img-element -- a frame kept on this phone, which no server can resize */}
        <img src={urlOf(still.image)} alt="The moment you picked" draggable={false} className="pointer-events-none absolute max-w-none" style={spot(still.view, still)} />
        <Marks marks={live ? [...still.marks, live] : still.marks} view={still.view} size={still} />
      </Stage>
      <Segments aria-label="Colour" className="[&>*]:flex-1 [&>*]:gap-2.5 [&>*]:px-2!">
        {INKS.map((i) => (
          <Segment key={i} pressed={ink === i} onClick={() => setInk(i)}>
            <span aria-hidden className="h-0.5 w-5 shrink-0" style={{ background: INK_COLOUR[i] }} />
            {INK_WORDS[i].coach}
          </Segment>
        ))}
      </Segments>
      <Segments aria-label="Tool" className="[&>*]:min-w-0! [&>*]:flex-1 [&>*]:px-0!">
        {TOOL_ICONS.map(([id, words, Icon]) => (
          <Segment key={id} pressed={tool === id} onClick={() => setTool(id)} aria-label={words} title={words}>
            <Icon aria-hidden className="size-4.5" />
          </Segment>
        ))}
      </Segments>
      <div className="flex items-center justify-between gap-2">
        <span className="flex">
          <Tap label="Undo" disabled={still.marks.length === 0} onClick={() => onStill((s) => ({ ...s, marks: s.marks.slice(0, -1) }))}>
            <Undo2 aria-hidden />
          </Tap>
          <Tap label="Clear the drawing" disabled={still.marks.length === 0} onClick={() => onStill((s) => ({ ...s, marks: [] }))} className="-ml-px">
            <Trash2 aria-hidden />
          </Tap>
        </span>
        <Zoom size={still} onView={setView} />
      </div>
    </div>
  );
}
