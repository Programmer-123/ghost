"use client";

// A ready-made shot's target, drawn where it is on that sport's own court (scene.ts). Cyan is what to aim at, as on
// the squash court. Everything else is thin lines, there to place it by.

import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { GHOST_COLOUR } from "../ghost/colours";
import { LETTER, WIDE, drawing, type Point, type Tone } from "./scene";
import type { Step } from "./practice";
import { sceneOf, type Spot } from "./spots";

const PAD = 6;
const path = (pts: readonly Point[], closed: boolean) => `M${pts.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join("L")}${closed ? "Z" : ""}`;
const TONES: Record<Tone, { stroke: string; strokeDasharray?: string }> = {
  line: { stroke: "var(--line-strong)" },
  faint: { stroke: "var(--line)" },
  dash: { stroke: "var(--line-strong)", strokeDasharray: "3 6" },
  ink: { stroke: "var(--soft)" },
};

export function SceneView({ spot, step, flip, big = false, className }: { spot: Spot; step: Step; /** Drawn for a left-hander. */ flip: boolean; big?: boolean; className?: string }) {
  const d = drawing(sceneOf(spot, step), flip);
  return (
    <svg viewBox={`${-PAD} ${-PAD} ${WIDE + 2 * PAD} ${d.high + 2 * PAD}`} role="img" aria-label={`The target, from behind. ${spot.target}.`} className={cn(mono.label, className)} style={{ fontSize: big ? LETTER + 2 : LETTER, letterSpacing: "0.12em" }}>
      <g fill="none" strokeWidth={big ? 1.5 : 1}>
        {d.strokes.map((s, i) => (
          <path key={i} vectorEffect="non-scaling-stroke" d={path(s.pts, s.closed)} {...TONES[s.tone]} />
        ))}
      </g>
      <g fill={GHOST_COLOUR} fillOpacity={0.26} stroke={GHOST_COLOUR} strokeWidth={big ? 3 : 2}>
        {d.target.map((ring, i) => (
          <path key={i} vectorEffect="non-scaling-stroke" d={path(ring, true)} />
        ))}
      </g>
      <g aria-hidden>
        {d.names.map((n) => (
          <text key={n.text} x={n.x} y={n.y} textAnchor={n.anchor} fill="var(--muted-foreground)">
            {n.text}
          </text>
        ))}
        <text x={d.word.x} y={d.word.y} textAnchor={d.word.anchor} fill={GHOST_COLOUR}>
          {d.word.text}
        </text>
        {d.you && (
          <>
            <circle cx={d.you.spot[0]} cy={d.you.spot[1]} r={6} fill="none" stroke="var(--foreground)" vectorEffect="non-scaling-stroke" />
            <text x={d.you.x} y={d.you.y} textAnchor={d.you.anchor} fill="var(--soft)">
              {d.you.text}
            </text>
          </>
        )}
      </g>
    </svg>
  );
}
