// The "What if" slider's marks on the front wall (front-wall.tsx draws them with its own scale): the mean of
// the picked hits' wall points as an orange ring with a cross (what the player did, MEASURED or MOCK), the
// point with the fix as a cyan diamond (PREDICTED), a dashed line between them, and a cyan box from the 10th
// to the 90th percentile of the PREDICTED point, across and up. Each mark's label sits in the open wall above
// the drives, at the end of a thin line from its mark, so it never lands on a hit's own label. This file only
// draws what the service sent.

import { cn } from "@/lib/utils";
import { GHOST_COLOUR, YOU_COLOUR } from "./colours";
import type { WhatIfMark } from "./what-if";

const MIN_BOX = 8; // svg units: a range narrower than this still shows as a sliver
const MEAN_R = 9;
const DIAMOND = 8;

const LANE_GAP = 36; // svg units between the two labels' lines, enough for 10 px text at phone width

type Scale = { sx: (fromForehand: number) => number; sy: (height: number) => number };
/** lane: the svg y of the upper label, in the open wall above the drives. mid: the svg x of the wall's middle. */
type Lanes = { lane: number; mid: number };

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
      <rect
        x={(x0 + x1) / 2 - w / 2}
        y={(y0 + y1) / 2 - h / 2}
        width={w}
        height={h}
        rx={4}
        fill={GHOST_COLOUR}
        fillOpacity={0.22}
        stroke={GHOST_COLOUR}
        strokeWidth={1.5}
        strokeOpacity={0.8}
      />
      <line x1={mx} y1={my} x2={px} y2={py} stroke={GHOST_COLOUR} strokeWidth={2} strokeDasharray="3 5" opacity={0.9} />
      <line x1={mx} x2={mx} y1={my} y2={where.measuredY} stroke={YOU_COLOUR} strokeWidth={1.5} opacity={0.7} />
      <line x1={px} x2={px} y1={py} y2={where.predictedY} stroke={GHOST_COLOUR} strokeWidth={1.5} opacity={0.7} />
      <g stroke={YOU_COLOUR} strokeWidth={3}>
        <circle cx={mx} cy={my} r={MEAN_R} fill="var(--media)" />
        <line x1={mx - MEAN_R - 4} x2={mx + MEAN_R + 4} y1={my} y2={my} strokeWidth={2} />
        <line x1={mx} x2={mx} y1={my - MEAN_R - 4} y2={my + MEAN_R + 4} strokeWidth={2} />
      </g>
      <rect
        x={px - DIAMOND}
        y={py - DIAMOND}
        width={DIAMOND * 2}
        height={DIAMOND * 2}
        transform={`rotate(45 ${px} ${py})`}
        fill={GHOST_COLOUR}
        stroke="var(--media)"
        strokeWidth={2.5}
      />
    </g>
  );
}

type Place = { at: (x: number, y: number) => { left: string; top: string } };

/** The marks' labels, in HTML like the wall's other labels: words, never colour alone. */
export function WhatIfLabels({ mark, sx, at, lane, mid }: { mark: WhatIfMark } & Pick<Scale, "sx"> & Place & Lanes) {
  const mx = sx(mark.measured.wall_x_m);
  const px = sx(mark.predicted.wall_x_m);
  const where = callouts(mx, px, { lane, mid });
  const base = cn(
    "pointer-events-none absolute -translate-y-1/2 font-mono text-[10px] font-bold tracking-wider whitespace-nowrap",
    where.leftwards ? "-translate-x-full -ml-1.5" : "ml-1.5",
    mark.stale && "opacity-50",
  );
  return (
    <>
      <span className={base} style={{ ...at(mx, where.measuredY), color: YOU_COLOUR }}>
        MEAN OF {mark.measured.hits} · {mark.measured.label}
      </span>
      <span className={base} style={{ ...at(px, where.predictedY), color: GHOST_COLOUR }}>
        WHAT IF · PREDICTED
      </span>
    </>
  );
}
