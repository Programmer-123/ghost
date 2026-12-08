// The "What if" slider's marks on the front wall (front-wall.tsx draws them with its own scale, in CSS pixels):
// the mean of the picked hits' wall points as an orange ringed cross (what the player did, MEASURED or MOCK), the
// point with the fix as a hollow cyan diamond (PREDICTED), a dashed hairline between them, and a thin cyan box from
// the 10th to the 90th percentile of the PREDICTED point, across and up. Each mark's label sits in the open wall
// above the drives, at the end of a hairline from its mark, so it never lands on a hit's own label. This file only
// draws what the service sent. The marks are exported so the panel's key draws them exactly as the wall does.

import type { ReactNode } from "react";
import { honestyTone, Tag, type Tone } from "@/components/ghost/blocks";
import { cn } from "@/lib/utils";
import { GHOST_COLOUR, YOU_COLOUR } from "./colours";
import type { WhatIfMark } from "./what-if";

const MIN_BOX = 6; // px: a range narrower than this still shows as a sliver
const MEAN_R = 5; // px: the ring of the mean's cross
const MEAN_ARM = 9; // px: the cross reaches past its ring
const DIAMOND = 5; // px: half the diamond's diagonal
const STROKE = 1.25;

const LANE_GAP = 22; // px between the two labels' lines, enough for a 10.5 px tag

type Scale = { sx: (fromForehand: number) => number; sy: (height: number) => number };
/** lane: the y of the upper label, in the open wall above the drives. mid: the x of the wall's middle. */
type Lanes = { lane: number; mid: number };

/** The mean of the picked hits: an orange ring with a cross through it. */
export function MeanMark({ x, y }: { x: number; y: number }) {
  return (
    <g stroke={YOU_COLOUR} strokeWidth={STROKE} fill="none">
      <circle cx={x} cy={y} r={MEAN_R} />
      <line x1={x - MEAN_ARM} x2={x + MEAN_ARM} y1={y} y2={y} />
      <line x1={x} x2={x} y1={y - MEAN_ARM} y2={y + MEAN_ARM} />
    </g>
  );
}

/** The point with the fix, PREDICTED: a hollow cyan diamond. */
export function DiamondMark({ x, y }: { x: number; y: number }) {
  return (
    <path
      d={`M${x} ${y - DIAMOND} L${x + DIAMOND} ${y} L${x} ${y + DIAMOND} L${x - DIAMOND} ${y} Z`}
      fill="var(--media)"
      stroke={GHOST_COLOUR}
      strokeWidth={STROKE}
    />
  );
}

/** The PREDICTED point's range: a thin cyan box, barely washed. */
export function RangeBox({ x, y, width, height }: { x: number; y: number; width: number; height: number }) {
  return <rect x={x} y={y} width={width} height={height} fill={GHOST_COLOUR} fillOpacity={0.06} stroke={GHOST_COLOUR} strokeWidth={1} strokeOpacity={0.85} />;
}

/** Where the two labels go. Both read away from the nearer side wall, and the mark on the far side of that
 *  reading takes the upper line, so neither label crosses the other mark's line. */
function callouts(mx: number, px: number, { lane, mid }: Lanes) {
  const leftwards = (mx + px) / 2 > mid;
  const predictedUpper = leftwards ? px >= mx : px <= mx;
  return {
    leftwards,
    measuredY: predictedUpper ? lane + LANE_GAP : lane,
    predictedY: predictedUpper ? lane : lane + LANE_GAP,
  };
}

export function WhatIfMarks({ mark, sx, sy, lane, mid }: { mark: WhatIfMark } & Scale & Lanes) {
  const mx = sx(mark.measured.wall_x_m);
  const my = sy(mark.measured.wall_y_m);
  const px = sx(mark.predicted.wall_x_m);
  const py = sy(mark.predicted.wall_y_m);
  const where = callouts(mx, px, { lane, mid });
  const x0 = Math.min(sx(mark.range.x[0]), sx(mark.range.x[1]));
  const x1 = Math.max(sx(mark.range.x[0]), sx(mark.range.x[1]));
  const y0 = Math.min(sy(mark.range.y[0]), sy(mark.range.y[1]));
  const y1 = Math.max(sy(mark.range.y[0]), sy(mark.range.y[1]));
  const w = Math.max(x1 - x0, MIN_BOX);
  const h = Math.max(y1 - y0, MIN_BOX);
  return (
    <g opacity={mark.stale ? 0.45 : 1}>
      <RangeBox x={(x0 + x1) / 2 - w / 2} y={(y0 + y1) / 2 - h / 2} width={w} height={h} />
      <line x1={mx} y1={my} x2={px} y2={py} stroke={GHOST_COLOUR} strokeWidth={1} strokeDasharray="2 3" />
      {/* Hairlines up to each label, stopping short of the mark. */}
      <line x1={mx} x2={mx} y1={my - MEAN_ARM - 2} y2={where.measuredY} stroke={YOU_COLOUR} strokeWidth={1} opacity={0.55} />
      <line x1={px} x2={px} y1={py - DIAMOND - 2} y2={where.predictedY} stroke={GHOST_COLOUR} strokeWidth={1} opacity={0.55} />
      <MeanMark x={mx} y={my} />
      <DiamondMark x={px} y={py} />
    </g>
  );
}

type Place = { at: (x: number, y: number) => { left: string; top: string } };

/** The marks' labels, in HTML like the wall's other labels: bracketed words, never colour alone. */
export function WhatIfLabels({ mark, sx, at, lane, mid }: { mark: WhatIfMark } & Pick<Scale, "sx"> & Place & Lanes) {
  const mx = sx(mark.measured.wall_x_m);
  const px = sx(mark.predicted.wall_x_m);
  const where = callouts(mx, px, { lane, mid });
  const base = cn(
    "pointer-events-none absolute -translate-y-1/2",
    where.leftwards ? "-translate-x-full -ml-1.5" : "ml-1.5",
    mark.stale && "opacity-50",
  );
  return (
    <>
      <span className={base} style={at(mx, where.measuredY)}>
        <WallTag tone={playerTagTone(mark.measured.label)}>
          MEAN OF {mark.measured.hits} · {mark.measured.label}
        </WallTag>
      </span>
      <span className={base} style={at(px, where.predictedY)}>
        <WallTag tone="ghost">WHAT IF · PREDICTED</WallTag>
      </span>
    </>
  );
}

/**
 * The tone for the label of a player's mark: orange like the mark, but amber when the label says MOCK, so made-up
 * data is never read as a measurement (the mark itself stays orange).
 */
export function playerTagTone(label: string): Tone {
  return honestyTone(label) === "mock" ? "mock" : "you";
}

/** A mark's label on the wall: a bracketed read-out in the mark's own colour, on the wall's black so a hairline
 *  passing behind it never runs through the words. */
export function WallTag({ tone, children }: { tone: Tone; children: ReactNode }) {
  return (
    <Tag tone={tone} className="bg-(--media) px-1">
      {children}
    </Tag>
  );
}

/** For the keys: one mark drawn at the size it has on the wall. */
export function MarkIcon({ children, width = 22, height = 16 }: { children: ReactNode; width?: number; height?: number }) {
  return (
    <svg aria-hidden width={width} height={height} viewBox={`0 0 ${width} ${height}`} className="shrink-0 overflow-visible">
      {children}
    </svg>
  );
}
