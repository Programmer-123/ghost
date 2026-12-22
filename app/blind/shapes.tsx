"use client";

// A swing drawn as a plain shape, and the clock that plays two of them together.

import { useEffect, useMemo, useState } from "react";
import { pathOf } from "./outline";
import { FLOOR, MOMENTS, VIEW } from "./place";
import type { Shape } from "./read";

/** Half speed, and a breath before it starts again. */
const SPEED = 0.5, REST_MS = 700;

/** Which of MOMENTS is showing. It goes round while `on`, and `seek` holds it on one. */
export function useSwingClock(on: boolean): [number, (i: number) => void] {
  const [at, setAt] = useState(0);
  useEffect(() => {
    if (!on) return;
    let frame = 0, from: number | null = null;
    const long = (MOMENTS[MOMENTS.length - 1] - MOMENTS[0]) / SPEED;
    const tick = (now: number) => {
      from ??= now;
      const ms = ((now - from) % (long + REST_MS)) * SPEED + MOMENTS[0];
      const next = MOMENTS.findLastIndex((m) => m <= ms);
      setAt(Math.max(0, next));
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [on]);
  return [at, setAt];
}

/** One swing at one moment. `racket` = with it, when it was found in both videos. */
export function SwingShape({ swing, at, racket, colour }: { swing: readonly Shape[]; at: number; racket: boolean; colour: string }) {
  const paths = useMemo(() => swing.map((s) => pathOf(racket ? s.whole : s.body)), [swing, racket]);
  return (
    <svg aria-hidden viewBox={`0 0 ${VIEW.w} ${VIEW.h}`} className="block h-auto max-h-[28svh] w-full md:max-h-none">
      <line x1={0} x2={VIEW.w} y1={FLOOR} y2={FLOOR} stroke="var(--line-strong)" strokeWidth={0.6} />
      <path d={paths[at]} fill={colour} fillRule="evenodd" />
    </svg>
  );
}
