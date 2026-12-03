// The front wall drawn to scale (Prompt 11 item 4): the tin, service line and out line from the
// service's court constants, the target ring from session.yaml, every hit's MEASURED wall point as an
// orange dot with its uncertainty to scale (hollow when the point was clicked by hand on the video),
// and the ghost's PREDICTED point as a cyan ring with its range across the wall. Positions are
// distances from the player's forehand side wall, as in the hit table; this file only draws them.
// The labels are HTML laid over the drawing, so they stay readable at phone width. A table with the
// same numbers sits under it. Sibling of agent-wall.tsx, which draws the agent's own show call. The "What if"
// slider's marks (what-if-marks.tsx) are drawn on the same wall when it has an answer.

import type { ReactNode } from "react";
import { cn } from "@/lib/utils";
import { LabelTag } from "./agent-values";
import { formatQuantity } from "./agent-events";
import { GHOST_COLOUR, YOU_COLOUR } from "./colours";
import type { CoachPrediction, WallCourt, WallHit } from "./wall-clocks";
import type { WhatIfMark } from "./what-if";
import { WhatIfLabels, WhatIfMarks } from "./what-if-marks";

const SCALE = 100; // svg units per metre
const PAD = { left: 24, right: 24, top: 20, bottom: 44 };
const DOT_R = 6; // 6 cm on the wall: an uncertainty bigger than this shows as a halo around the dot
const SELECTED_R = 10;

const m2 = new Intl.NumberFormat("en-GB", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const cm = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });

export function fmtM(v: number): string {
  return `${m2.format(v)} m`;
}

function sourceWords(hit: WallHit): string {
  return hit.src_wall_point === "hand" ? "hand-clicked" : "measured by the code";
}

export type FrontWallProps = {
  court: WallCourt;
  hand: "right" | "left";
  target: { wall_x_m: number; wall_y_m: number; label: string } | null;
  hits: WallHit[];
  selected: string | null;
  /** The ghost's PREDICTED point, already checked to belong to this session. */
  prediction: CoachPrediction | null;
  /** Shown over the wall when there is nothing to draw (loading, offline, not measured yet). */
  overlay?: ReactNode;
  /** The "What if" slider's marks: the picked hits' mean point and the PREDICTED point with its range. */
  whatIf?: WhatIfMark | null;
};

export function FrontWall({ court, hand, target, hits, selected, prediction, overlay, whatIf }: FrontWallProps) {
  const width = court.width_m * SCALE;
  const height = court.out_line_m * SCALE;
  const W = width + PAD.left + PAD.right;
  const H = height + PAD.top + PAD.bottom;
  const right = hand === "right";
  // The player faces the front wall: for a right-hander the forehand wall is on the right.
  const sx = (fromForehand: number) => PAD.left + (right ? court.width_m - fromForehand : fromForehand) * SCALE;
  const sy = (h: number) => PAD.top + height - h * SCALE;
  const at = (x: number, y: number) => ({ left: `${(x / W) * 100}%`, top: `${(y / H) * 100}%` });

  const points = hits.filter((h): h is WallHit & { wall_x_m: number; wall_y_m: number } => h.wall_x_m !== null && h.wall_y_m !== null);
  const chosen = points.find((h) => h.hit_id === selected) ?? null;
  const predHit = prediction ? (points.find((h) => h.hit_id === prediction.hit_id) ?? null) : null;
  const others = points.filter((h) => h !== chosen);
  // The what-if labels sit in the open wall above the drives, a third of the way down from the out line.
  const whatIfLane = PAD.top + height * 0.3;
  // A label near the right edge of the drawing reads leftwards, so it stays on the wall.
  const anchor = (x: number) => (x > W * 0.62 ? "-translate-x-full -ml-3" : "ml-3");

  return (
    <div className="relative w-full" style={{ aspectRatio: `${W} / ${H}` }}>
      <svg viewBox={`0 0 ${W} ${H}`} className="absolute inset-0 size-full" aria-hidden>
        <defs>
          <pattern id="front-wall-tin" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="10" className="stroke-muted-foreground" strokeWidth="2" opacity="0.35" />
          </pattern>
        </defs>
        <rect x={PAD.left} y={PAD.top} width={width} height={height} rx={4} className="fill-(--media) stroke-border" strokeWidth={2} />
        {/* Tin, service line; the top edge is the out line */}
        <rect x={PAD.left} y={sy(court.tin_m)} width={width} height={court.tin_m * SCALE} className="fill-muted" opacity={0.9} />
        <rect x={PAD.left} y={sy(court.tin_m)} width={width} height={court.tin_m * SCALE} fill="url(#front-wall-tin)" />
        <line x1={PAD.left} x2={PAD.left + width} y1={sy(court.tin_m)} y2={sy(court.tin_m)} className="stroke-muted-foreground" strokeWidth={2} opacity={0.7} />
        <line x1={PAD.left} x2={PAD.left + width} y1={sy(court.service_line_m)} y2={sy(court.service_line_m)} className="stroke-muted-foreground" strokeWidth={2} strokeDasharray="12 9" opacity={0.6} />
        <line x1={PAD.left} x2={PAD.left + width} y1={PAD.top} y2={PAD.top} className="stroke-muted-foreground" strokeWidth={3} opacity={0.7} />
        {/* 1 m scale bar under the backhand side: the drawing is to scale */}
        <g className="stroke-muted-foreground" strokeWidth={2}>
          <line x1={right ? PAD.left : PAD.left + width - SCALE} x2={right ? PAD.left + SCALE : PAD.left + width} y1={H - 14} y2={H - 14} />
          <line x1={right ? PAD.left : PAD.left + width - SCALE} x2={right ? PAD.left : PAD.left + width - SCALE} y1={H - 20} y2={H - 8} />
          <line x1={right ? PAD.left + SCALE : PAD.left + width} x2={right ? PAD.left + SCALE : PAD.left + width} y1={H - 20} y2={H - 8} />
        </g>

        {/* Target ring */}
        {target && (
          <g className="stroke-foreground" fill="none">
            <circle cx={sx(target.wall_x_m)} cy={sy(target.wall_y_m)} r={16} strokeWidth={3} />
            <circle cx={sx(target.wall_x_m)} cy={sy(target.wall_y_m)} r={4} className="fill-foreground" strokeWidth={0} />
          </g>
        )}

        {/* Uncertainty, to scale, under every dot */}
        {points.map((h) =>
          h.wall_unc_m !== null && h.wall_unc_m * SCALE > DOT_R ? (
            <circle key={`u-${h.hit_id}`} cx={sx(h.wall_x_m)} cy={sy(h.wall_y_m)} r={h.wall_unc_m * SCALE} fill={YOU_COLOUR} opacity={h === chosen ? 0.22 : 0.08} />
          ) : null,
        )}
        {others.map((h) => (
          <circle
            key={h.hit_id}
            cx={sx(h.wall_x_m)}
            cy={sy(h.wall_y_m)}
            r={DOT_R}
            fill={h.src_wall_point === "hand" ? "none" : YOU_COLOUR}
            stroke={h.src_wall_point === "hand" ? YOU_COLOUR : "none"}
            strokeWidth={2.5}
            opacity={0.55}
          />
        ))}

        {/* The ghost: range across the wall, a dashed line from the hit it changes, and the ring */}
        {prediction && (
          <g>
            {prediction.range_wall_x_m && (
              <line
                x1={sx(prediction.range_wall_x_m[0])}
                x2={sx(prediction.range_wall_x_m[1])}
                y1={sy(prediction.wall_y_m)}
                y2={sy(prediction.wall_y_m)}
                stroke={GHOST_COLOUR}
                strokeWidth={10}
                strokeLinecap="round"
                opacity={0.3}
              />
            )}
            {predHit && (
              <line
                x1={sx(predHit.wall_x_m)}
                y1={sy(predHit.wall_y_m)}
                x2={sx(prediction.wall_x_m)}
                y2={sy(prediction.wall_y_m)}
                stroke={GHOST_COLOUR}
                strokeWidth={2.5}
                strokeDasharray="7 6"
                opacity={0.85}
              />
            )}
            <circle cx={sx(prediction.wall_x_m)} cy={sy(prediction.wall_y_m)} r={12} fill={GHOST_COLOUR} fillOpacity={0.12} stroke={GHOST_COLOUR} strokeWidth={4} />
          </g>
        )}

        {chosen && (
          <circle
            cx={sx(chosen.wall_x_m)}
            cy={sy(chosen.wall_y_m)}
            r={SELECTED_R}
            fill={chosen.src_wall_point === "hand" ? "var(--media)" : YOU_COLOUR}
            stroke={chosen.src_wall_point === "hand" ? YOU_COLOUR : "var(--media)"}
            strokeWidth={chosen.src_wall_point === "hand" ? 4 : 3}
          />
        )}

        {whatIf && <WhatIfMarks mark={whatIf} sx={sx} sy={sy} lane={whatIfLane} mid={W / 2} />}
      </svg>

      {/* Labels, in HTML so they keep their size at any width */}
      <Tag style={at(PAD.left + 8, PAD.top + 4)}>out line</Tag>
      <Tag style={at(PAD.left + 8, sy(court.service_line_m) - 4)} className="-translate-y-full">
        service line
      </Tag>
      <Tag style={at(PAD.left + 8, sy(court.tin_m / 2))} className="-translate-y-1/2">
        tin
      </Tag>
      <Tag style={at(right ? PAD.left + width : PAD.left, PAD.top + height + 6)} className={right ? "-translate-x-full" : undefined}>
        {right ? "forehand side wall →" : "← forehand side wall"}
      </Tag>
      <Tag style={at(right ? PAD.left + SCALE + 8 : PAD.left + width - SCALE - 8, H - 14)} className={cn("-translate-y-1/2", !right && "-translate-x-full")}>
        1 m
      </Tag>
      {target && (
        <Tag style={at(sx(target.wall_x_m), sy(target.wall_y_m) - 18)} className="-translate-x-1/2 -translate-y-full text-foreground">
          target
        </Tag>
      )}
      {prediction && (
        <span
          className={cn("pointer-events-none absolute -translate-y-full font-mono text-[10px] font-bold tracking-wider whitespace-nowrap", anchor(sx(prediction.wall_x_m)))}
          style={{ ...at(sx(prediction.wall_x_m), sy(prediction.wall_y_m) - 10), color: GHOST_COLOUR }}
        >
          PREDICTED
        </span>
      )}
      {chosen && (
        <span
          className={cn("pointer-events-none absolute font-mono text-[10px] font-bold tracking-wider whitespace-nowrap", anchor(sx(chosen.wall_x_m)))}
          style={{ ...at(sx(chosen.wall_x_m), sy(chosen.wall_y_m) + 8), color: YOU_COLOUR }}
        >
          {chosen.label ?? "MEASURED"}
          {chosen.src_wall_point === "hand" ? " · HAND-CLICKED" : ""}
          {chosen.wall_unc_m !== null ? ` ± ${cm.format(chosen.wall_unc_m * 100)} cm` : ""}
        </span>
      )}
      {whatIf && <WhatIfLabels mark={whatIf} sx={sx} at={at} lane={whatIfLane} mid={W / 2} />}
      {/* Over the top of the wall, clear of the target and the service line where drives strike */}
      {overlay && <div className="absolute inset-x-0 top-[7%] flex justify-center px-[8%]">{overlay}</div>}
    </div>
  );
}

function Tag({ children, style, className }: { children: ReactNode; style: { left: string; top: string }; className?: string }) {
  return (
    <span className={cn("pointer-events-none absolute text-[11px] leading-none whitespace-nowrap text-muted-foreground", className)} style={style}>
      {children}
    </span>
  );
}

/** Whether any point's uncertainty is wide enough to show as a halo around its dot. */
export function showsHalo(hits: WallHit[]): boolean {
  return hits.some((h) => h.wall_x_m !== null && h.wall_unc_m !== null && h.wall_unc_m * SCALE > DOT_R);
}

/** The key under the wall. Words, not colour alone, say what each mark is. */
export function FrontWallKey({
  dataLabel,
  measured,
  handClicked,
  halo,
  targetLabel,
  prediction,
}: {
  dataLabel: string;
  measured: number;
  handClicked: number;
  halo: boolean;
  targetLabel: string | null;
  prediction: CoachPrediction | null;
}) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1.5 text-xs text-muted-foreground">
      {measured - handClicked > 0 && (
        <li className="inline-flex items-center gap-1.5">
          <span aria-hidden className="inline-block size-2.5 rounded-full" style={{ background: YOU_COLOUR }} />
          Wall point, {dataLabel} ({measured - handClicked})
        </li>
      )}
      {handClicked > 0 && (
        <li className="inline-flex items-center gap-1.5">
          <span aria-hidden className="inline-block size-2.5 rounded-full" style={{ boxShadow: `inset 0 0 0 2px ${YOU_COLOUR}` }} />
          Hand-clicked on the video, {dataLabel} ({handClicked})
        </li>
      )}
      {halo && (
        <li className="inline-flex items-center gap-1.5">
          <span aria-hidden className="inline-block size-3 rounded-full" style={{ background: `${YOU_COLOUR}33` }} />
          Halo: the point&apos;s uncertainty, to scale
        </li>
      )}
      {targetLabel && (
        <li className="inline-flex items-center gap-1.5">
          <span aria-hidden className="inline-block size-3 rounded-full border-2 border-foreground" />
          Target from session.yaml ({targetLabel})
        </li>
      )}
      {prediction && (
        <li className="inline-flex items-center gap-1.5">
          <span aria-hidden className="inline-block size-2.5 rounded-full" style={{ boxShadow: `inset 0 0 0 2px ${GHOST_COLOUR}` }} />
          The ghost, PREDICTED{prediction.range_wall_x_m ? "; bar = its range" : ""}
        </li>
      )}
    </ul>
  );
}

/** The same numbers as a table, for screen readers and for reading off exact values. */
export function FrontWallTable({
  hits,
  target,
  prediction,
  dataLabel,
}: {
  hits: WallHit[];
  target: { wall_x_m: number; wall_y_m: number; label: string } | null;
  prediction: CoachPrediction | null;
  dataLabel: string;
}) {
  const points = hits.filter((h) => h.wall_x_m !== null && h.wall_y_m !== null);
  return (
    <details className="text-sm">
      <summary className="cursor-pointer text-xs text-muted-foreground hover:text-foreground">Show the numbers</summary>
      <div className="mt-2 max-h-72 overflow-auto rounded-xl border">
        <table className="w-full text-left text-xs tabular-nums">
          <caption className="sr-only">
            Front-wall points, in metres from the forehand side wall and above the floor
          </caption>
          <thead className="sticky top-0 bg-(--panel) text-muted-foreground">
            <tr>
              <th scope="col" className="px-3 py-2 font-medium">Hit</th>
              <th scope="col" className="px-3 py-2 font-medium">Across</th>
              <th scope="col" className="px-3 py-2 font-medium">Up</th>
              <th scope="col" className="px-3 py-2 font-medium">±</th>
              <th scope="col" className="px-3 py-2 font-medium">Miss</th>
              <th scope="col" className="px-3 py-2 font-medium">Label</th>
            </tr>
          </thead>
          <tbody className="divide-y">
            {target && (
              <tr>
                <th scope="row" className="px-3 py-1.5 font-normal">Target</th>
                <td className="px-3 py-1.5">{fmtM(target.wall_x_m)}</td>
                <td className="px-3 py-1.5">{fmtM(target.wall_y_m)}</td>
                <td className="px-3 py-1.5">—</td>
                <td className="px-3 py-1.5">—</td>
                <td className="px-3 py-1.5"><LabelTag label={target.label} /> session.yaml</td>
              </tr>
            )}
            {prediction && (
              <tr>
                <th scope="row" className="px-3 py-1.5 font-normal">The ghost of {prediction.hit_id}</th>
                <td className="px-3 py-1.5">
                  {fmtM(prediction.wall_x_m)}
                  {prediction.range_wall_x_m && (
                    <span className="block text-muted-foreground">
                      range {m2.format(prediction.range_wall_x_m[0])} to {m2.format(prediction.range_wall_x_m[1])}
                    </span>
                  )}
                </td>
                <td className="px-3 py-1.5">{fmtM(prediction.wall_y_m)}</td>
                <td className="px-3 py-1.5">—</td>
                <td className="px-3 py-1.5">—</td>
                <td className="px-3 py-1.5">
                  <LabelTag label="PREDICTED" />{" "}
                  {prediction.fix ?? ""}
                  {prediction.size ? ` ${formatQuantity(prediction.size)}` : ""}
                </td>
              </tr>
            )}
            {points.map((h) => (
              <tr key={h.hit_id}>
                <th scope="row" className="px-3 py-1.5 font-normal">
                  {h.hit_id}
                  <span className="block text-muted-foreground">{h.block}</span>
                </th>
                <td className="px-3 py-1.5">{fmtM(h.wall_x_m as number)}</td>
                <td className="px-3 py-1.5">{fmtM(h.wall_y_m as number)}</td>
                <td className="px-3 py-1.5">{h.wall_unc_m === null ? "—" : `${cm.format(h.wall_unc_m * 100)} cm`}</td>
                <td className="px-3 py-1.5">{h.miss_m === null ? "—" : fmtM(h.miss_m)}</td>
                <td className="px-3 py-1.5">
                  <LabelTag label={h.label ?? dataLabel} /> {sourceWords(h)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {points.length === 0 && <p className="px-3 py-2 text-xs text-muted-foreground">No hit has a wall point yet.</p>}
      </div>
    </details>
  );
}

/** One sentence for screen readers: what the drawing shows. */
export function describeWall(props: {
  session: string | null;
  hits: WallHit[];
  selected: string | null;
  target: { wall_x_m: number; wall_y_m: number; label: string } | null;
  prediction: CoachPrediction | null;
  dataLabel: string;
}): string {
  const points = props.hits.filter((h) => h.wall_x_m !== null && h.wall_y_m !== null);
  const parts = [`Front wall, to scale${props.session ? `, session ${props.session}` : ""}.`];
  parts.push(points.length === 0 ? "No hit has a wall point yet." : `${points.length} of ${props.hits.length} hits have a wall point (${props.dataLabel}).`);
  const chosen = points.find((h) => h.hit_id === props.selected);
  if (chosen) {
    parts.push(
      `Hit ${chosen.hit_id} struck ${fmtM(chosen.wall_x_m as number)} from the forehand side wall, ${fmtM(chosen.wall_y_m as number)} up` +
        `${chosen.wall_unc_m !== null ? `, give or take ${cm.format(chosen.wall_unc_m * 100)} cm` : ""} (${chosen.label ?? props.dataLabel}, ${sourceWords(chosen)}).`,
    );
  }
  if (props.prediction) {
    const p = props.prediction;
    parts.push(
      `With ${p.fix ?? "the fix"} the ghost of hit ${p.hit_id} is PREDICTED at ${fmtM(p.wall_x_m)} across, ${fmtM(p.wall_y_m)} up` +
        `${p.range_wall_x_m ? `, range ${m2.format(p.range_wall_x_m[0])} to ${m2.format(p.range_wall_x_m[1])} m across` : ""}.`,
    );
  }
  if (props.target) parts.push(`Target ${fmtM(props.target.wall_x_m)} across, ${fmtM(props.target.wall_y_m)} up (${props.target.label}).`);
  return parts.join(" ");
}

