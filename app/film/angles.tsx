"use client";

// One ball from every phone that saw it, playing together: one picture big and the rest under it. Tap a small one to
// swap it in; tap the big one to get closer to where you tapped. Also two balls side by side, one In and one Out.

import { useState, type CSSProperties, type MouseEvent } from "react";
import { Pause, Play } from "lucide-react";
import { Segment, Segments } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { Label } from "../coach/bits";
import { urlOf } from "../coach/stage";
import { AFTER_S, BEFORE_S, useTogether, type Together } from "./together";

/** Videos open at once. A phone can only decode so many. */
const MOST = 4;
const CLOSER = 2.6;
const SPEEDS = [1, 0.5, 0.25] as const;
const SPEED_WORDS: Record<(typeof SPEEDS)[number], string> = { 1: "Full", 0.5: "1/2", 0.25: "1/4" };

export type Seen = { clip: number; file: File; /** The hit, on this clip's own clock. */ at: number };
export const clipName = (clip: number) => `Clip ${clip + 1}`;
/** Where a clip has been zoomed to, as shares of its box, or null for the whole picture. */
export type Zooms = Readonly<Record<number, readonly [number, number] | null>>;

type TileProps = { /** The big one's greatest height. */ tall?: string; seen: Seen; with: ReturnType<Together["bind"]>; failed: boolean; zoom: readonly [number, number] | null; /** What a tap does, said after the clip's name, which is the word on it. */ label: string; big?: boolean; onTap: (at: readonly [number, number]) => void; className?: string };
function Tile({ tall = "max-h-[min(48svh,640px)] lg:max-h-[64svh]", seen, with: bound, failed, zoom, label, big = false, onTap, className }: TileProps) {
  const [shape, setShape] = useState<number | null>(null);
  const { ref, onLoadedMetadata, onError } = bound;
  const tap = (e: MouseEvent<HTMLButtonElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    onTap(e.detail === 0 ? [0.5, 0.5] : [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]); // 0 = the keyboard
  };
  const style: CSSProperties = { aspectRatio: shape ?? 16 / 9 };
  return (
    <button type="button" onClick={tap} aria-label={failed ? undefined : `${clipName(seen.clip)}. ${label}`} className={cn("relative block w-full min-w-0 overflow-hidden border bg-black transition-colors [touch-action:manipulation]", big ? tall : "max-h-36 hover:border-(--line-strong)", big && (zoom ? "cursor-zoom-out" : "cursor-zoom-in"), className)} style={style}>
      {failed ? (
        <span className="absolute inset-0 grid place-items-center p-4 text-center text-[13px] leading-snug text-(--soft)">This browser can&apos;t show {clipName(seen.clip).toLowerCase()}.</span>
      ) : (
        <video
          ref={ref}
          src={urlOf(seen.file)}
          muted
          playsInline
          preload="auto"
          disablePictureInPicture
          onLoadedMetadata={(e) => {
            const v = e.currentTarget;
            if (v.videoWidth) setShape(v.videoWidth / v.videoHeight);
            onLoadedMetadata();
          }}
          onError={onError}
          className="pointer-events-none absolute inset-0 size-full object-contain transition-transform duration-150 motion-reduce:transition-none"
          style={zoom ? { transform: `scale(${CLOSER})`, transformOrigin: `${100 * zoom[0]}% ${100 * zoom[1]}%` } : undefined}
        />
      )}
      <span className={cn(mono.label, "absolute bottom-0 left-0 bg-black px-2 py-1 text-[9.5px]! tracking-[0.14em]! text-(--soft)")}>{clipName(seen.clip)}</span>
    </button>
  );
}

/** Play, where in the shot, and how fast. */
export function Controls({ film }: { film: Together }) {
  const share = (film.off + BEFORE_S) / (AFTER_S + BEFORE_S);
  const hit = (100 * BEFORE_S) / (AFTER_S + BEFORE_S);
  return (
    <div className="flex items-center gap-3">
      <Button type="button" variant="outline" onClick={film.toggle} aria-label={film.playing ? "Pause" : "Play"} className="size-11 shrink-0 p-0!">
        {film.playing ? <Pause aria-hidden /> : <Play aria-hidden />}
      </Button>
      <span className="relative min-w-0 flex-1">
        <span aria-hidden className="absolute top-1.5 bottom-1.5 w-px bg-(--you)" style={{ left: `${hit}%` }} />
        <input
          type="range"
          min={-BEFORE_S}
          max={AFTER_S}
          step={0.01}
          value={Math.max(-BEFORE_S, Math.min(AFTER_S, film.off))}
          onChange={(e) => film.scrub(Number(e.target.value))}
          aria-label="Where in the shot"
          aria-valuetext={`${Math.abs(film.off).toFixed(2)} seconds ${film.off < 0 ? "before" : "after"} the hit`}
          className="ghost-swing-range relative h-11! [&::-webkit-slider-thumb]:mt-3!"
          style={{ "--fill": `${100 * Math.max(0, Math.min(1, share))}%` } as CSSProperties}
        />
      </span>
      <Segments aria-label="Speed" className="shrink-0 [&>*]:px-2.5!">
        {SPEEDS.map((s) => (
          <Segment key={s} pressed={film.speed === s} onClick={() => film.setSpeed(s)} aria-label={`${SPEED_WORDS[s]} speed`}>
            {SPEED_WORDS[s]}
          </Segment>
        ))}
      </Segments>
    </div>
  );
}

export function TapToPlay({ film }: { film: Together }) {
  if (!film.blocked) return null;
  return (
    <Button type="button" onClick={film.unblock} className="h-14 w-full">
      <Play aria-hidden /> Tap to play
    </Button>
  );
}

/** One ball, from every angle. */
export function Angles({ seen, zooms, onZoom, first, onFirst }: { seen: readonly Seen[]; zooms: Zooms; onZoom: (clip: number, at: readonly [number, number] | null) => void; /** The clip shown big, when this ball is on it. */ first: number | null; onFirst: (clip: number) => void }) {
  const order = [...seen].sort((a, b) => Number(b.clip === first) - Number(a.clip === first));
  const [shown, more] = [order.slice(0, MOST), order.slice(MOST)];
  const film = useTogether(shown.map((s) => ({ key: String(s.clip), at: s.at })));
  if (!shown.length) return null;
  // Kept in clip order on the page, so swapping which is big moves no video and restarts none.
  const tiles = [...shown].sort((a, b) => a.clip - b.clip);
  const big = shown[0].clip;
  return (
    <div className="flex min-w-0 flex-col gap-3">
      <div className={cn("grid gap-2", shown.length === 1 ? "grid-cols-1" : shown.length === 2 ? "grid-cols-[1fr_1fr]" : shown.length === 3 ? "grid-cols-2" : "grid-cols-3")}>
        {tiles.map((s) => {
          const main = s.clip === big;
          const zoom = zooms[s.clip] ?? null;
          return (
            <Tile
              key={s.clip}
              seen={s}
              with={film.bind(String(s.clip))}
              failed={film.failed.has(String(s.clip))}
              zoom={zoom}
              big={main}
              tall={shown.length > 1 ? "max-h-[48svh] lg:max-h-[max(200px,calc(100svh-316px))]" : "max-h-[60svh] lg:max-h-[max(200px,calc(100svh-164px))]"}
              label={main ? (zoom ? "Show the whole picture" : "Tap where you want to get closer") : "Show it big"}
              onTap={(at) => (main ? onZoom(s.clip, zoom ? null : at) : onFirst(s.clip))}
              className={cn(main && "order-first col-span-full")}
            />
          );
        })}
      </div>
      {more.length > 0 && (
        <div role="group" aria-label="Other clips of this ball" className="flex flex-wrap gap-2">
          {more.map((s) => (
            <Segment key={s.clip} pressed={false} onClick={() => onFirst(s.clip)}>
              {clipName(s.clip)}
            </Segment>
          ))}
        </div>
      )}
      <TapToPlay film={film} />
      <Controls film={film} />
    </div>
  );
}

/** One that went in beside one that didn't, their hits landing together. */
export function Beside({ a, b, words }: { a: Seen; b: Seen; words: [string, string] }) {
  const film = useTogether([{ key: "a", at: a.at }, { key: "b", at: b.at }]);
  const [zoom, setZoom] = useState<readonly [number, number] | null>(null);
  return (
    <div className="flex min-w-0 flex-col gap-3">
      <div className="grid grid-cols-2 gap-2">
        {([["a", a, words[0]], ["b", b, words[1]]] as const).map(([key, s, word]) => (
          <div key={key} className="flex min-w-0 flex-col gap-2">
            <Label className="text-foreground">{word}</Label>
            <Tile seen={s} with={film.bind(key)} failed={film.failed.has(key)} zoom={zoom} big label={`${word}. ${zoom ? "Show the whole picture" : "Tap where you want to get closer"}`} onTap={(at) => setZoom(zoom ? null : at)} />
          </div>
        ))}
      </div>
      <TapToPlay film={film} />
      <Controls film={film} />
    </div>
  );
}
