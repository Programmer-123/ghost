"use client";

// One frame of the hit's clip, at the clip's own size, with what was clicked on it. The ball marker is
// orange (it records what the player's ball did). On hover a loupe magnifies the pixels around the
// pointer, so a ball a few pixels wide can be clicked on its centre. A click is taken only once the frame
// on screen is the frame asked for, never on the previous one still showing while the next loads.

import { useRef, useState, type ReactNode } from "react";
import { CircleAlert, LoaderCircle, RotateCcw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { YOU_COLOUR } from "../colours";
import { look } from "../look";
import { useFrame } from "./frame-cache";

const LOUPE_PX = 168;
const LOUPE_ZOOM = 3; // loupe pixels per frame pixel

export type Size = { w: number; h: number };

export function FramePanel({
  title,
  url,
  size,
  onSize,
  marker,
  onPick,
  loupe = false,
  compact = false,
  onActivate,
  activateLabel,
  heading,
  children,
}: {
  title: string;
  url: string | null;
  size: Size | null;
  onSize: (size: Size) => void;
  /** The clicked ball, in the clip's own pixels. */
  marker?: [number, number] | null;
  /** Takes a click on the frame, in the clip's own pixels; none = the frame isn't clickable. */
  onPick?: (p: [number, number]) => void;
  loupe?: boolean;
  /** The small preview of the other step. */
  compact?: boolean;
  onActivate?: () => void;
  activateLabel?: string;
  /** The frame number and time line, top right. */
  heading: ReactNode;
  children?: ReactNode;
}) {
  const [attempt, setAttempt] = useState(0);
  const frame = useFrame(url, attempt);
  const box = useRef<HTMLDivElement>(null);
  const [pointer, setPointer] = useState<[number, number] | null>(null);
  const w = size?.w ?? 16;
  const h = size?.h ?? 9;

  function toFrame(clientX: number, clientY: number): [number, number] | null {
    const r = box.current?.getBoundingClientRect();
    if (!r || !size || r.width === 0 || r.height === 0) return null;
    const x = ((clientX - r.left) / r.width) * size.w;
    const y = ((clientY - r.top) / r.height) * size.h;
    if (x < 0 || y < 0 || x >= size.w || y >= size.h) return null;
    return [Math.round(x * 10) / 10, Math.round(y * 10) / 10];
  }

  const clickable = Boolean(onPick) && frame.fresh && !frame.error && size !== null;
  const focus = loupe && frame.fresh && size ? (pointer ?? marker ?? null) : null;

  const picture = (
    <div
      ref={box}
      className={cn(
        "relative w-full overflow-hidden rounded-xl bg-(--media)",
        clickable && "cursor-crosshair",
        compact && "rounded-lg",
      )}
      style={{ aspectRatio: `${w} / ${h}` }}
      onPointerMove={loupe ? (e) => setPointer(toFrame(e.clientX, e.clientY)) : undefined}
      onPointerLeave={loupe ? () => setPointer(null) : undefined}
      onClick={
        clickable
          ? (e) => {
              const p = toFrame(e.clientX, e.clientY);
              if (p) onPick?.(p);
            }
          : undefined
      }
    >
      {frame.src && (
        // eslint-disable-next-line @next/next/no-img-element -- a frame the local service cuts from the clip on demand, shown at its own size
        <img
          src={frame.src}
          alt=""
          draggable={false}
          className={cn("absolute inset-0 size-full object-fill select-none", !frame.fresh && "opacity-60")}
          onLoad={(e) => {
            const { naturalWidth: nw, naturalHeight: nh } = e.currentTarget;
            if (nw > 0 && nh > 0 && (nw !== size?.w || nh !== size?.h)) onSize({ w: nw, h: nh });
          }}
        />
      )}
      {!frame.fresh && !frame.error && (
        <span
          role="status"
          className="absolute top-2 right-2 inline-flex items-center gap-1.5 rounded-full bg-background/85 px-2.5 py-1 text-[11px] text-muted-foreground"
        >
          <LoaderCircle aria-hidden className="size-3.5 motion-safe:animate-spin" />
          Loading frame
        </span>
      )}
      {frame.error && (
        <div role="alert" className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-background/80 p-4 text-center text-sm">
          <CircleAlert aria-hidden className="size-5 text-destructive" />
          <p className="max-w-sm text-pretty">This frame couldn&apos;t be read: {frame.error}</p>
          <Button variant="outline" size="sm" className={look.pill} onClick={() => setAttempt((a) => a + 1)}>
            <RotateCcw data-icon="inline-start" aria-hidden />
            Try again
          </Button>
        </div>
      )}
      {marker && size && frame.fresh && (
        <span
          aria-hidden
          className="pointer-events-none absolute size-5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2"
          style={{
            left: `${(marker[0] / size.w) * 100}%`,
            top: `${(marker[1] / size.h) * 100}%`,
            borderColor: YOU_COLOUR,
            boxShadow: "0 0 0 1px rgb(0 0 0 / 0.7), inset 0 0 0 1px rgb(0 0 0 / 0.5)",
          }}
        />
      )}
      {focus && frame.src && size && (
        <Loupe src={frame.src} size={size} at={focus} marker={marker ?? null} right={focus[0] < size.w / 2} />
      )}
    </div>
  );

  return (
    <figure className={cn(look.card, compact ? "flex flex-col gap-2 p-3" : "flex flex-col gap-3 p-3 sm:p-4")}>
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <p className={look.label}>{title}</p>
        <div className="text-xs text-muted-foreground tabular-nums">{heading}</div>
      </div>
      {onActivate ? (
        <button
          type="button"
          onClick={onActivate}
          aria-label={activateLabel}
          className="block w-full rounded-lg text-left"
        >
          {picture}
        </button>
      ) : (
        picture
      )}
      {children && <figcaption className="flex flex-col gap-1.5 text-[13px] leading-relaxed">{children}</figcaption>}
    </figure>
  );
}

function Loupe({
  src,
  size,
  at,
  marker,
  right,
}: {
  src: string;
  size: Size;
  at: [number, number];
  marker: [number, number] | null;
  right: boolean;
}) {
  const half = LOUPE_PX / 2;
  const mx = marker ? (marker[0] - at[0]) * LOUPE_ZOOM + half : null;
  const my = marker ? (marker[1] - at[1]) * LOUPE_ZOOM + half : null;
  const showMarker = mx !== null && my !== null && mx > -12 && mx < LOUPE_PX + 12 && my > -12 && my < LOUPE_PX + 12;
  return (
    <div
      aria-hidden
      className={cn(
        "pointer-events-none absolute top-2 hidden overflow-hidden rounded-lg border-2 border-foreground/70 shadow-[0_8px_30px_rgb(0_0_0/0.5)] sm:block",
        right ? "right-2" : "left-2",
      )}
      style={{
        width: LOUPE_PX,
        height: LOUPE_PX,
        backgroundColor: "var(--media)",
        backgroundImage: `url("${src}")`,
        backgroundRepeat: "no-repeat",
        backgroundSize: `${size.w * LOUPE_ZOOM}px ${size.h * LOUPE_ZOOM}px`,
        backgroundPosition: `${half - at[0] * LOUPE_ZOOM}px ${half - at[1] * LOUPE_ZOOM}px`,
        imageRendering: "pixelated",
      }}
    >
      <span className="absolute top-1/2 left-0 h-px w-full bg-foreground/40" />
      <span className="absolute top-0 left-1/2 h-full w-px bg-foreground/40" />
      {showMarker && (
        <span
          className="absolute size-7 -translate-x-1/2 -translate-y-1/2 rounded-full border-2"
          style={{ left: mx, top: my, borderColor: YOU_COLOUR }}
        />
      )}
    </div>
  );
}
