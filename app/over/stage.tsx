"use client";

// One good one as a ghost over one miss, and the two of them beside each other, all on one clock: a loop at quarter speed
// that rests at the hit, or wherever the slider puts it. With pictures, only moments there is a picture of are shown, so
// the lines never run ahead of the player under them.

import { createContext, useContext, useEffect, useMemo, useRef, useState, useSyncExternalStore, type CSSProperties, type ReactNode } from "react";
import { Pause, Play } from "lucide-react";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { GHOST_COLOUR, YOU_COLOUR } from "../ghost/colours";
import type { Hand, Spot } from "../swing/measure";
import { drawBody, drawTrail } from "./draw";
import { FROM, HIGH, TO, WIDE, bodyAt, laid, nearestTo, trail, type Box, type Film, type Laid, type Which } from "./ghost";

const SPEED = 0.25;
/** How long the loop rests, ms: at the hit, where the two are lined up, and before it starts again. */
const REST = { hit: 1100, end: 450 };
const COLOUR: Record<Which, string> = { good: GHOST_COLOUR, miss: YOU_COLOUR };

type Clock = { now: () => number; playing: () => boolean; on: (f: () => void) => () => void; to: (t: number) => void; toggle: () => void; stop: () => void };
/** Where in the swing everything is, ms from the hit. Outside React, so a picture a frame doesn't draw the page again. */
function makeClock(): Clock {
  const heard = new Set<() => void>();
  let [t, going, frame, last, rest] = [0, false, 0, 0, REST.hit];
  const say = () => heard.forEach((f) => f());
  const tick = (ms: number) => {
    const by = Math.min(100, ms - last);
    last = ms;
    if (rest > 0) rest -= by;
    else {
      const was = t;
      t += by * SPEED;
      if (was < 0 && t >= 0) [t, rest] = [0, REST.hit];
      else if (t >= TO) {
        if (was < TO) [t, rest] = [TO, REST.end];
        else t = FROM;
      }
      say();
    }
    frame = window.requestAnimationFrame(tick);
  };
  const halt = () => {
    window.cancelAnimationFrame(frame);
    going = false;
  };
  return {
    now: () => t,
    playing: () => going,
    on: (f) => (heard.add(f), () => heard.delete(f)),
    to: (to) => {
      halt();
      t = Math.max(FROM, Math.min(TO, to));
      say();
    },
    toggle: () => {
      if (going) halt();
      else {
        going = true;
        last = performance.now();
        frame = window.requestAnimationFrame(tick);
      }
      say();
    },
    stop: halt,
  };
}

type Two = { films: Record<Which, Film>; hand: Hand; lay: Laid; clock: Clock; pictures: Record<Which, readonly HTMLImageElement[]> };
const Swings = createContext<Two | null>(null);
const useSwings = () => useContext(Swings)!;

/** A film's pictures, opened as they are needed: the browser unpacks one when it is drawn and lets it go again. */
function useOpened(film: Film): readonly HTMLImageElement[] {
  const [opened, setOpened] = useState<readonly HTMLImageElement[]>([]);
  useEffect(() => {
    let live = true;
    const urls = film.pictures.map((b) => URL.createObjectURL(b));
    void Promise.all(urls.map((src) => new Promise<HTMLImageElement>((ok) => {
      const img = new Image();
      img.onload = img.onerror = () => ok(img);
      img.src = src;
    }))).then((all) => live && setOpened(all));
    return () => {
      live = false;
      urls.forEach((u) => URL.revokeObjectURL(u));
    };
  }, [film]);
  return opened;
}

/** Holds the two swings and their clock for everything inside it. Nothing is shown when the two can't be laid together. */
export function TwoSwings({ films, hand, children }: { films: Record<Which, Film>; hand: Hand; children: ReactNode }) {
  const lay = useMemo(() => laid(films.good, films.miss), [films]);
  const [clock] = useState(makeClock);
  const pictures = { good: useOpened(films.good), miss: useOpened(films.miss) };
  useEffect(() => {
    if (!window.matchMedia("(prefers-reduced-motion: reduce)").matches) clock.toggle();
    return clock.stop;
  }, [clock]);
  if (!lay) return <>{children}</>;
  return <Swings.Provider value={{ films, hand, lay, clock, pictures }}>{children}</Swings.Provider>;
}
/** False when the two swings couldn't be laid over each other, and nothing here has anything to draw. */
export const useLaid = () => useContext(Swings) !== null;

/** A canvas that fits its box at the screen's own sharpness and draws again whenever the clock moves. */
function Canvas({ paint, label, className }: { paint: Paint; label: string; className?: string }) {
  const { clock } = useSwings(), canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = canvas.current!, g = c.getContext("2d")!;
    const draw = () => {
      g.setTransform(1, 0, 0, 1, 0, 0);
      g.fillStyle = "#000";
      g.fillRect(0, 0, c.width, c.height);
      paint(g, c.width, c.height, clock.now());
    };
    const fit = new ResizeObserver(() => {
      const sharp = Math.min(2, window.devicePixelRatio || 1);
      [c.width, c.height] = [Math.round(c.clientWidth * sharp), Math.round(c.clientHeight * sharp)];
      draw();
    });
    fit.observe(c);
    const off = clock.on(draw);
    return () => {
      fit.disconnect();
      off();
    };
  }, [paint, clock]);
  return <canvas ref={canvas} role="img" aria-label={label} className={cn("block w-full bg-black", className)} style={{ aspectRatio: `${WIDE} / ${HIGH}` }} />;
}

/** Puts a point of the video on the canvas showing `box` of it. */
const onto = (box: Box, wide: number) => (p: { x: number; y: number }) => ({ x: ((p.x - box.x) * wide) / box.w, y: ((p.y - box.y) * wide) / box.w });
function drawPicture(g: CanvasRenderingContext2D, film: Film, img: HTMLImageElement | undefined, box: Box, wide: number) {
  if (!img?.naturalWidth) return false;
  const at = onto(box, wide)(film.crop);
  g.drawImage(img, at.x, at.y, (film.crop.w * wide) / box.w, (film.crop.h * wide) / box.w);
  return true;
}
const joints = (film: Film, t: number, put: (p: { x: number; y: number }) => { x: number; y: number }) => bodyAt(film.poses, t)?.map((s: Spot) => ({ ...put({ x: s.x * film.aspect, y: s.y }), v: s.v })) ?? null;
/** The moment shown: a picture's own when there are pictures. */
const shownAt = (film: Film, t: number) => (film.times.length ? film.times[nearestTo(film.times, t)] : t);

type Paint = (g: CanvasRenderingContext2D, wide: number, high: number, t: number) => void;
function useGhostOver(): Paint {
  const { films, hand, lay, pictures } = useSwings();
  return useMemo(() => {
    const trails = { good: trail(films.good, hand), miss: trail(films.miss, hand) };
    return (g, wide, high, clock) => {
      const t = shownAt(films.miss, clock), box = lay.windows.miss, on = onto(box, wide), over = (p: { x: number; y: number }) => on(lay.put(p));
      const seen = drawPicture(g, films.miss, pictures.miss[nearestTo(films.miss.times, t)], box, wide);
      if (seen) {
        // The player and the court in grey and further back, so the only colours are the two swings'.
        g.save();
        g.fillStyle = "#000";
        g.globalCompositeOperation = "saturation";
        g.fillRect(0, 0, wide, high);
        g.globalCompositeOperation = "source-over";
        g.globalAlpha = 0.42;
        g.fillRect(0, 0, wide, high);
        g.restore();
      }
      const line = Math.max(1.5, wide / 230), [miss, good] = [joints(films.miss, t, on), joints(films.good, t, over)];
      drawTrail(g, trails.miss, t, COLOUR.miss, line * 1.15, on);
      drawTrail(g, trails.good, t, COLOUR.good, line * 1.15, over);
      if (miss) drawBody(g, miss, { colour: COLOUR.miss, body: seen ? 0 : 0.17, line, edge: seen });
      if (good) drawBody(g, good, { colour: COLOUR.good, body: 0.3, line, edge: seen });
    };
  }, [films, hand, lay, pictures]);
}
/** The ghost over the miss. */
export function GhostOver({ label, className }: { label: string; className?: string }) {
  return <Canvas paint={useGhostOver()} label={label} className={className} />;
}

/** Stops the swing and gives the picture that's showing, with a line under it saying which is which, to send. */
export function useStill(): (words: Record<Which, string>) => HTMLCanvasElement {
  const { clock } = useSwings(), paint = useGhostOver();
  return (words) => {
    clock.to(clock.now());
    const c = document.createElement("canvas"), g = c.getContext("2d")!, foot = 110;
    [c.width, c.height] = [1080, (1080 * HIGH) / WIDE + foot];
    g.fillStyle = "#000";
    g.fillRect(0, 0, c.width, c.height);
    paint(g, c.width, c.height - foot, clock.now());
    // Whatever was drawn past the window's bottom edge goes under the words.
    g.fillStyle = "#000";
    g.fillRect(0, c.height - foot, c.width, foot);
    g.font = "34px Sora, system-ui, sans-serif";
    g.textBaseline = "middle";
    (["good", "miss"] as const).forEach((which, i) => {
      const x = 48 + i * 500;
      g.fillStyle = COLOUR[which];
      g.fillRect(x, c.height - foot / 2 - 2, 44, 4);
      g.fillStyle = "#fff";
      g.fillText(words[which], x + 62, c.height - foot / 2);
    });
    return c;
  };
}

/** One of the two by itself: its own video, as it was filmed. For a made-up player, its drawing. */
export function OneSwing({ which, label, className }: { which: Which; label: string; className?: string }) {
  const { films, lay, pictures } = useSwings();
  const paint = useMemo(() => {
    const film = films[which], opened = pictures[which], box = lay.windows[which];
    return (g: CanvasRenderingContext2D, wide: number, _high: number, t: number) => {
      if (film.pictures.length) return void drawPicture(g, film, opened[nearestTo(film.times, t)], box, wide);
      const body = joints(film, t, onto(box, wide));
      if (body) drawBody(g, body, { colour: COLOUR[which], body: 0.22, line: Math.max(1.5, wide / 170), edge: false });
    };
  }, [films, lay, pictures, which]);
  return <Canvas paint={paint} label={label} className={className} />;
}

/** Play, where in the swing, and back to the hit. */
export function SwingControls({ className }: { className?: string }) {
  const { clock } = useSwings();
  const [t, playing] = [useSyncExternalStore(clock.on, clock.now, clock.now), useSyncExternalStore(clock.on, clock.playing, clock.playing)];
  const share = (x: number) => (100 * (x - FROM)) / (TO - FROM);
  return (
    <div className={cn("flex items-center gap-3", className)}>
      <Button type="button" variant="outline" onClick={clock.toggle} aria-label={playing ? "Pause" : "Play"} className="size-11 shrink-0 p-0!">
        {playing ? <Pause aria-hidden /> : <Play aria-hidden />}
      </Button>
      <span className="relative min-w-0 flex-1">
        <span aria-hidden className="absolute top-1.5 bottom-1.5 w-px bg-foreground" style={{ left: `${share(0)}%` }} />
        <input
          type="range"
          min={FROM}
          max={TO}
          step={10}
          value={Math.round(t)}
          onChange={(e) => clock.to(Number(e.target.value))}
          aria-label="Where in the swing"
          aria-valuetext={Math.abs(t) < 5 ? "At the hit" : `${(Math.abs(t) / 1000).toFixed(2)} seconds ${t < 0 ? "before" : "after"} the hit`}
          className="ghost-swing-range relative h-11! [&::-webkit-slider-thumb]:mt-3!"
          style={{ "--fill": `${share(t)}%` } as CSSProperties}
        />
      </span>
      <Button type="button" variant="outline" onClick={() => clock.to(0)} className={cn(mono.label, "h-11 shrink-0 px-3.5!")}>
        The hit
      </Button>
    </div>
  );
}
