"use client";

// The front wall drawn to scale (Prompt 11 item 4), like a surveyor's plate: a 1 m grid in hairlines with mono
// ticks in metres, the tin, service line and out line from the service's court constants, the target from
// session.yaml as a white crosshair, every hit's MEASURED wall point as a small orange cross (a small hollow dot
// when the point was clicked by hand on the video) with its uncertainty to scale when it is wider than 6 cm, and
// the ghost's PREDICTED point as a thin cyan ring with its range across the wall as whiskers. Positions are
// distances from the player's forehand side wall, as in the hit table; this file only draws them. The drawing is
// made in true pixels (its width is measured), so hairlines stay one pixel and marks a few pixels across at any
// width; the labels are HTML laid over it. A table with the same numbers sits under it. Sibling of agent-wall.tsx,
// which draws the agent's own show call. The "What if" slider's marks (what-if-marks.tsx) are drawn on the same
// wall when it has an answer.

import type { ReactNode } from "react";
import { HonestyTag, Summary } from "@/components/ghost/blocks";
import { cn } from "@/lib/utils";
import { formatQuantity } from "./agent-events";
import { GHOST_COLOUR, YOU_COLOUR } from "./colours";
import { look } from "./look";
import { useWidth } from "./use-width";
import type { CoachPrediction, WallCourt, WallHit } from "./wall-clocks";
import type { WhatIfMark } from "./what-if";
import { DiamondMark, MarkIcon, MeanMark, playerTagTone, RangeBox, WallTag, WhatIfLabels, WhatIfMarks } from "./what-if-marks";

const SCALE = 100; // cm per metre, for the halo rule below
const DOT_R = 6; // 6 cm on the wall: an uncertainty bigger than this shows as a halo around the point
/** Room around the wall, px: tick labels on the left and below, the scale bar and the side wall's name under them. */
const PAD = { left: 30, right: 10, top: 12, bottom: 46 };
const HIT_ARM = 3.5; // px: a hit's cross is 7 px across
const HIT_DOT = 3.5; // px: a hand-clicked point's hollow dot
const PICK_R = 8.5; // px: the ring round the picked hit
const PRED_R = 6; // px: the ghost's ring
const STROKE = 1.25;

const m2 = new Intl.NumberFormat("en-GB", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const cm = new Intl.NumberFormat("en-GB", { maximumFractionDigits: 0 });

export function fmtM(v: number): string {
  return `${m2.format(v)} m`;
}

function sourceWords(hit: WallHit): string {
  return hit.src_wall_point === "hand" ? "hand-clicked" : "measured by the code";
}

/** A hairline on the pixel grid, so a one-pixel line draws as one pixel. */
const crisp = (v: number) => Math.round(v) + 0.5;

// ---- the marks, shared by the wall and its key ----------------------------------------------------------

/** A hit's wall point: a small orange cross, or a small hollow dot when it was clicked by hand on the video. */
function HitMark({ x, y, hand, opacity = 1 }: { x: number; y: number; hand: boolean; opacity?: number }) {
  if (hand) return <circle cx={x} cy={y} r={HIT_DOT} fill="none" stroke={YOU_COLOUR} strokeWidth={STROKE} opacity={opacity} />;
  return (
    <g stroke={YOU_COLOUR} strokeWidth={STROKE} opacity={opacity}>
      <line x1={x - HIT_ARM} y1={y - HIT_ARM} x2={x + HIT_ARM} y2={y + HIT_ARM} />
      <line x1={x - HIT_ARM} y1={y + HIT_ARM} x2={x + HIT_ARM} y2={y - HIT_ARM} />
    </g>
  );
}

/** The target: a white crosshair with an open centre. */
function TargetMark({ x, y }: { x: number; y: number }) {
  const gap = 3;
  const arm = 11;
  return (
    <g stroke="var(--foreground)" strokeWidth={1}>
      <line x1={x - arm} x2={x - gap} y1={y} y2={y} />
      <line x1={x + gap} x2={x + arm} y1={y} y2={y} />
      <line x1={x} x2={x} y1={y - arm} y2={y - gap} />
      <line x1={x} x2={x} y1={y + gap} y2={y + arm} />
      <circle cx={x} cy={y} r={0.9} fill="var(--foreground)" stroke="none" />
    </g>
  );
}

/** The ghost's PREDICTED point: a thin cyan ring. */
function PredictionRing({ x, y }: { x: number; y: number }) {
  return <circle cx={x} cy={y} r={PRED_R} fill="var(--media)" stroke={GHOST_COLOUR} strokeWidth={STROKE} />;
}

/** The PREDICTED range across the wall: a cyan hairline with end ticks. */
function RangeWhiskers({ x0, x1, y }: { x0: number; x1: number; y: number }) {
  return (
    <g stroke={GHOST_COLOUR} strokeWidth={1}>
      <line x1={x0} x2={x1} y1={crisp(y)} y2={crisp(y)} />
      <line x1={crisp(x0)} x2={crisp(x0)} y1={y - 4} y2={y + 4} />
      <line x1={crisp(x1)} x2={crisp(x1)} y1={y - 4} y2={y + 4} />
    </g>
  );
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
  const [ref, width] = useWidth<HTMLDivElement>();
  const wallW = Math.max(0, width - PAD.left - PAD.right);
  const s = wallW / court.width_m; // px per metre
  const wallH = court.out_line_m * s;
  const H = PAD.top + wallH + PAD.bottom;
  const left = PAD.left;
  const bottom = PAD.top + wallH;
  const right = hand === "right";
  // The player faces the front wall: for a right-hander the forehand wall is on the right.
  const sx = (fromForehand: number) => left + (right ? court.width_m - fromForehand : fromForehand) * s;
  const sy = (h: number) => bottom - h * s;
  const at = (x: number, y: number) => ({ left: `${x}px`, top: `${y}px` });
  // The lines' names sit on the backhand side, away from where drives strike.
  const nameX = right ? left + 8 : left + wallW - 8;

  const points = hits.filter((h): h is WallHit & { wall_x_m: number; wall_y_m: number } => h.wall_x_m !== null && h.wall_y_m !== null);
  const chosen = points.find((h) => h.hit_id === selected) ?? null;
  const predHit = prediction ? (points.find((h) => h.hit_id === prediction.hit_id) ?? null) : null;
  const others = points.filter((h) => h !== chosen);
  // The what-if labels sit in the open wall above the drives, a third of the way down from the out line; the
  // coach's PREDICTED label one line above them.
  const whatIfLane = PAD.top + wallH * 0.3;
  const predLane = whatIfLane - 22;
  // A label near the right edge of the drawing reads leftwards, so it stays on the wall.
  const anchor = (x: number) => (x > width * 0.62 ? "-translate-x-full -ml-3" : "ml-3");
  // The picked hit's label hangs under the lowest wall point, at the end of a hairline from its ring, so it never
  // sits on the other marks; with no room above the tin it sits beside the ring.
  const lowest = points.length > 0 ? Math.min(...points.map((h) => h.wall_y_m)) : null;
  const pickY = chosen ? sy(chosen.wall_y_m) : 0;
  const lane = lowest !== null ? Math.min(sy(lowest) + 26, sy(court.tin_m) - 12) : 0;
  const pickLane = chosen && lane > pickY + PICK_R + 10 ? lane : null;
  const across = Array.from({ length: Math.floor(court.width_m) + 1 }, (_, i) => i);
  const up = Array.from({ length: Math.floor(court.out_line_m) + 1 }, (_, i) => i);
  const fallback = `${court.width_m * 100 + PAD.left + PAD.right} / ${court.out_line_m * 100 + PAD.top + PAD.bottom}`;

  return (
    <div ref={ref} className="relative w-full" style={width > 0 ? { height: H } : { aspectRatio: fallback }}>
      {width > 0 && (
        <>
          <svg width={width} height={H} viewBox={`0 0 ${width} ${H}`} className="absolute inset-0 block" aria-hidden>
            <defs>
              <pattern id="front-wall-tin" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                <line x1="0" y1="0" x2="0" y2="7" stroke="var(--line)" strokeWidth="1" />
              </pattern>
            </defs>
            {/* The 1 m grid, measured from the forehand side wall and the floor */}
            <g stroke="var(--line)" strokeWidth={1} opacity={0.6} shapeRendering="crispEdges">
              {across.slice(1).map((m) => (
                <line key={`x${m}`} x1={crisp(sx(m))} x2={crisp(sx(m))} y1={PAD.top} y2={bottom} />
              ))}
              {up.slice(1).map((m) => (
                <line key={`y${m}`} x1={left} x2={left + wallW} y1={crisp(sy(m))} y2={crisp(sy(m))} />
              ))}
            </g>
            {/* Tick marks outside the wall */}
            <g stroke="var(--line-strong)" strokeWidth={1} shapeRendering="crispEdges">
              {across.map((m) => (
                <line key={`tx${m}`} x1={crisp(sx(m))} x2={crisp(sx(m))} y1={bottom} y2={bottom + 4} />
              ))}
              {up.map((m) => (
                <line key={`ty${m}`} x1={left - 4} x2={left} y1={crisp(sy(m))} y2={crisp(sy(m))} />
              ))}
            </g>
            {/* The tin, hatched; its top edge, the service line and the out line (the wall's top edge) */}
            <rect x={left} y={sy(court.tin_m)} width={wallW} height={court.tin_m * s} fill="url(#front-wall-tin)" />
            <rect x={crisp(left)} y={crisp(PAD.top)} width={Math.round(wallW) - 1} height={Math.round(wallH) - 1} fill="none" stroke="var(--line)" strokeWidth={1} shapeRendering="crispEdges" />
            <g stroke="var(--line-strong)" strokeWidth={1} shapeRendering="crispEdges">
              <line x1={left} x2={left + wallW} y1={crisp(sy(court.tin_m))} y2={crisp(sy(court.tin_m))} />
              <line x1={left} x2={left + wallW} y1={crisp(sy(court.service_line_m))} y2={crisp(sy(court.service_line_m))} />
              <line x1={left} x2={left + wallW} y1={crisp(PAD.top)} y2={crisp(PAD.top)} />
            </g>
            {/* 1 m scale bar under the backhand side: the drawing is to scale */}
            <g stroke="var(--muted-foreground)" strokeWidth={1} shapeRendering="crispEdges">
              <line x1={right ? left : left + wallW - s} x2={right ? left + s : left + wallW} y1={crisp(H - 9)} y2={crisp(H - 9)} />
              <line x1={crisp(right ? left : left + wallW - s)} x2={crisp(right ? left : left + wallW - s)} y1={H - 13} y2={H - 5} />
              <line x1={crisp(right ? left + s : left + wallW - 1)} x2={crisp(right ? left + s : left + wallW - 1)} y1={H - 13} y2={H - 5} />
            </g>

            {target && <TargetMark x={sx(target.wall_x_m)} y={sy(target.wall_y_m)} />}

            {/* Uncertainty, to scale, when it is wider than 6 cm: a dashed hairline circle */}
            {points.map((h) =>
              h.wall_unc_m !== null && h.wall_unc_m * SCALE > DOT_R ? (
                <circle
                  key={`u-${h.hit_id}`}
                  cx={sx(h.wall_x_m)}
                  cy={sy(h.wall_y_m)}
                  r={h.wall_unc_m * s}
                  fill="none"
                  stroke={YOU_COLOUR}
                  strokeWidth={1}
                  strokeDasharray="2 2"
                  opacity={h === chosen ? 0.8 : 0.3}
                />
              ) : null,
            )}
            {others.map((h) => (
              <g key={h.hit_id}>
                <title>{`${h.hit_id}: ${fmtM(h.wall_x_m)} across, ${fmtM(h.wall_y_m)} up (${h.label ?? "MEASURED"}, ${sourceWords(h)})`}</title>
                <HitMark x={sx(h.wall_x_m)} y={sy(h.wall_y_m)} hand={h.src_wall_point === "hand"} opacity={0.7} />
              </g>
            ))}

            {/* The ghost: its range across the wall, a dashed hairline from the hit it changes, and the ring */}
            {prediction && (
              <g>
                {prediction.range_wall_x_m && (
                  <RangeWhiskers x0={sx(prediction.range_wall_x_m[0])} x1={sx(prediction.range_wall_x_m[1])} y={sy(prediction.wall_y_m)} />
                )}
                {predHit && (
                  <line
                    x1={sx(predHit.wall_x_m)}
                    y1={sy(predHit.wall_y_m)}
                    x2={sx(prediction.wall_x_m)}
                    y2={sy(prediction.wall_y_m)}
                    stroke={GHOST_COLOUR}
                    strokeWidth={1}
                    strokeDasharray="3 3"
                  />
                )}
                {/* A hairline up to its label, in the open wall above the what-if labels */}
                <line
                  x1={crisp(sx(prediction.wall_x_m))}
                  x2={crisp(sx(prediction.wall_x_m))}
                  y1={sy(prediction.wall_y_m) - PRED_R - 2}
                  y2={predLane}
                  stroke={GHOST_COLOUR}
                  strokeWidth={1}
                  opacity={0.55}
                />
                <PredictionRing x={sx(prediction.wall_x_m)} y={sy(prediction.wall_y_m)} />
              </g>
            )}

            {chosen && (
              <g>
                <title>{`${chosen.hit_id}: ${fmtM(chosen.wall_x_m)} across, ${fmtM(chosen.wall_y_m)} up (${chosen.label ?? "MEASURED"}, ${sourceWords(chosen)})`}</title>
                <circle cx={sx(chosen.wall_x_m)} cy={pickY} r={PICK_R} fill="none" stroke={YOU_COLOUR} strokeWidth={1} />
                {pickLane !== null && (
                  <line x1={crisp(sx(chosen.wall_x_m))} x2={crisp(sx(chosen.wall_x_m))} y1={pickY + PICK_R + 2} y2={pickLane} stroke={YOU_COLOUR} strokeWidth={1} opacity={0.55} />
                )}
                <HitMark x={sx(chosen.wall_x_m)} y={sy(chosen.wall_y_m)} hand={chosen.src_wall_point === "hand"} />
              </g>
            )}

            {whatIf && <WhatIfMarks mark={whatIf} sx={sx} sy={sy} lane={whatIfLane} mid={width / 2} />}
          </svg>

          {/* Labels, in HTML so they keep their size at any width */}
          {across.map((m) => (
            <Tick key={`lx${m}`} style={at(sx(m), bottom + 7)} className="-translate-x-1/2">
              {m === across.length - 1 ? `${m} m` : m}
            </Tick>
          ))}
          {up.map((m) => (
            <Tick key={`ly${m}`} style={at(left - 7, sy(m))} className="-translate-x-full -translate-y-1/2">
              {m === up.length - 1 ? `${m} m` : m}
            </Tick>
          ))}
          <Name style={at(nameX, PAD.top + 6)} className={right ? undefined : "-translate-x-full"}>
            out line
          </Name>
          <Name style={at(nameX, sy(court.service_line_m) - 5)} className={cn("-translate-y-full", !right && "-translate-x-full")}>
            service line
          </Name>
          <Name style={at(nameX, sy(court.tin_m / 2))} className={cn("-translate-y-1/2", !right && "-translate-x-full")}>
            tin
          </Name>
          <Name style={at(right ? left + wallW : left, H - 9)} className={cn("-translate-y-1/2", right && "-translate-x-full")}>
            {right ? "forehand side wall →" : "← forehand side wall"}
          </Name>
          <Tick style={at(right ? left + s + 7 : left + wallW - s - 7, H - 9)} className={cn("-translate-y-1/2", !right && "-translate-x-full")}>
            1 m
          </Tick>
          {target && (
            <Name style={at(sx(target.wall_x_m), sy(target.wall_y_m) - 14)} className="-translate-x-1/2 -translate-y-full bg-(--media) px-1 text-foreground">
              target
            </Name>
          )}
          {prediction && (
            <span
              className={cn(
                "pointer-events-none absolute -translate-y-1/2",
                sx(prediction.wall_x_m) > width * 0.62 ? "-translate-x-full -ml-1.5" : "ml-1.5",
              )}
              style={at(sx(prediction.wall_x_m), predLane)}
            >
              <WallTag tone="ghost">PREDICTED</WallTag>
            </span>
          )}
          {chosen && (
            <span
              className={cn(
                "pointer-events-none absolute flex items-baseline gap-1.5 whitespace-nowrap",
                pickLane !== null ? (sx(chosen.wall_x_m) > width * 0.62 ? "-translate-x-full -translate-y-1/2 -ml-1.5" : "-translate-y-1/2 ml-1.5") : anchor(sx(chosen.wall_x_m)),
              )}
              style={{ ...at(sx(chosen.wall_x_m), pickLane ?? pickY + 7), color: YOU_COLOUR }}
            >
              <WallTag tone={playerTagTone(chosen.label ?? "MEASURED")}>
                {chosen.label ?? "MEASURED"}
                {chosen.src_wall_point === "hand" ? " · HAND-CLICKED" : ""}
              </WallTag>
              {chosen.wall_unc_m !== null && <span className="font-mono text-[10.5px] tabular-nums">{` ± ${cm.format(chosen.wall_unc_m * 100)} cm`}</span>}
            </span>
          )}
          {whatIf && <WhatIfLabels mark={whatIf} sx={sx} at={at} lane={whatIfLane} mid={width / 2} />}
        </>
      )}
      {/* Over the top of the wall, clear of the target and the service line where drives strike */}
      {overlay && <div className="absolute inset-x-0 top-[9%] flex justify-center px-[8%]">{overlay}</div>}
    </div>
  );
}

/** A line's or a wall's name on the drawing: mono capitals. */
function Name({ children, style, className }: { children: ReactNode; style: { left: string; top: string }; className?: string }) {
  return (
    <span
      className={cn("pointer-events-none absolute font-mono text-[9.5px] leading-none tracking-[0.18em] whitespace-nowrap text-muted-foreground uppercase", className)}
      style={style}
    >
      {children}
    </span>
  );
}

/** A tick's value in metres. */
function Tick({ children, style, className }: { children: ReactNode; style: { left: string; top: string }; className?: string }) {
  return (
    <span className={cn("pointer-events-none absolute font-mono text-[10px] leading-none whitespace-nowrap text-muted-foreground/80 tabular-nums", className)} style={style}>
      {children}
    </span>
  );
}

/** Whether any point's uncertainty is wide enough to show as a halo around its mark. */
export function showsHalo(hits: WallHit[]): boolean {
  return hits.some((h) => h.wall_x_m !== null && h.wall_unc_m !== null && h.wall_unc_m * SCALE > DOT_R);
}

/** The key under the wall. Words, not colour alone, say what each mark is; each mark is drawn as on the wall. */
export function FrontWallKey({
  dataLabel,
  measured,
  handClicked,
  halo,
  targetLabel,
  prediction,
  whatIf = null,
}: {
  dataLabel: string;
  measured: number;
  handClicked: number;
  halo: boolean;
  targetLabel: string | null;
  prediction: CoachPrediction | null;
  /** The "What if" marks on the wall now, so the key names them too. */
  whatIf?: WhatIfMark | null;
}) {
  return (
    <ul className="flex flex-wrap gap-x-6 gap-y-2 text-[12.5px] leading-snug text-(--soft)">
      {measured - handClicked > 0 && (
        <KeyItem
          icon={
            <MarkIcon>
              <HitMark x={11} y={8} hand={false} />
            </MarkIcon>
          }
        >
          Wall point, {dataLabel} <Count n={measured - handClicked} />
        </KeyItem>
      )}
      {handClicked > 0 && (
        <KeyItem
          icon={
            <MarkIcon>
              <HitMark x={11} y={8} hand />
            </MarkIcon>
          }
        >
          Hand-clicked on the video, {dataLabel} <Count n={handClicked} />
        </KeyItem>
      )}
      {halo && (
        <KeyItem
          icon={
            <MarkIcon>
              <circle cx={11} cy={8} r={7} fill="none" stroke={YOU_COLOUR} strokeWidth={1} strokeDasharray="2 2" opacity={0.8} />
              <HitMark x={11} y={8} hand={false} />
            </MarkIcon>
          }
        >
          Halo: the point&apos;s uncertainty, to scale
        </KeyItem>
      )}
      {targetLabel && (
        <KeyItem
          icon={
            <MarkIcon height={24}>
              <TargetMark x={11} y={12} />
            </MarkIcon>
          }
        >
          The session&apos;s target ({targetLabel})
        </KeyItem>
      )}
      {prediction && (
        <KeyItem
          icon={
            <MarkIcon>
              {prediction.range_wall_x_m && <RangeWhiskers x0={0.5} x1={21.5} y={8} />}
              <PredictionRing x={11} y={8} />
            </MarkIcon>
          }
        >
          The ghost, PREDICTED{prediction.range_wall_x_m ? "; bar = its range" : ""}
        </KeyItem>
      )}
      {whatIf && (
        <>
          <KeyItem
            icon={
              <MarkIcon>
                <MeanMark x={11} y={8} />
              </MarkIcon>
            }
          >
            Ring with a cross: these hits&apos; mean point, {whatIf.measured.label}
          </KeyItem>
          <KeyItem
            icon={
              <MarkIcon>
                <DiamondMark x={11} y={8} />
              </MarkIcon>
            }
          >
            Diamond: with the fix, PREDICTED
          </KeyItem>
          <KeyItem
            icon={
              <MarkIcon>
                <RangeBox x={2.5} y={3.5} width={17} height={9} />
              </MarkIcon>
            }
          >
            Box: its range, PREDICTED
          </KeyItem>
        </>
      )}
    </ul>
  );
}

function KeyItem({ icon, children }: { icon: ReactNode; children: ReactNode }) {
  return (
    <li className="inline-flex items-center gap-2">
      {icon}
      <span>{children}</span>
    </li>
  );
}

/** A key entry's count, in brackets as before, as a mono read-out. */
function Count({ n }: { n: number }) {
  return <span className="font-mono text-[11.5px] text-muted-foreground tabular-nums">({n})</span>;
}

// border-separate, so the sticky header keeps its rule as the rows scroll under it.
const TH = cn(look.label, "border-b bg-(--panel) px-3 py-2.5 font-normal whitespace-nowrap text-muted-foreground");
const TD = "border-t px-3 py-2 align-top";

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
      <Summary>Show the numbers</Summary>
      <div className="max-h-80 overflow-auto border">
        <table className="w-full border-separate border-spacing-0 text-left font-mono text-[12px] tabular-nums [&_tbody>tr:first-child>*]:border-t-0">
          <caption className="sr-only">
            Front-wall points, in metres from the forehand side wall and above the floor
          </caption>
          <thead className="sticky top-0 z-[1]">
            <tr>
              <th scope="col" className={TH}>Hit</th>
              <th scope="col" className={TH}>Across</th>
              <th scope="col" className={TH}>Up</th>
              <th scope="col" className={TH}>±</th>
              <th scope="col" className={TH}>Miss</th>
              <th scope="col" className={TH}>Label</th>
            </tr>
          </thead>
          <tbody className="text-foreground">
            {target && (
              <tr>
                <th scope="row" className={cn(TD, "font-normal")}>Target</th>
                <td className={TD}>{fmtM(target.wall_x_m)}</td>
                <td className={TD}>{fmtM(target.wall_y_m)}</td>
                <td className={cn(TD, "text-muted-foreground")}>—</td>
                <td className={cn(TD, "text-muted-foreground")}>—</td>
                <td className={cn(TD, "whitespace-nowrap")}>
                  <HonestyTag label={target.label} /> <span className="text-muted-foreground">the session&apos;s target</span>
                </td>
              </tr>
            )}
            {prediction && (
              <tr>
                <th scope="row" className={cn(TD, "font-normal")} style={{ color: GHOST_COLOUR }}>
                  The ghost of {prediction.hit_id}
                </th>
                <td className={TD}>
                  {fmtM(prediction.wall_x_m)}
                  {prediction.range_wall_x_m && (
                    <span className="block text-muted-foreground">
                      range {m2.format(prediction.range_wall_x_m[0])} to {m2.format(prediction.range_wall_x_m[1])}
                    </span>
                  )}
                </td>
                <td className={TD}>{fmtM(prediction.wall_y_m)}</td>
                <td className={cn(TD, "text-muted-foreground")}>—</td>
                <td className={cn(TD, "text-muted-foreground")}>—</td>
                <td className={TD}>
                  <HonestyTag label="PREDICTED" />{" "}
                  <span className="text-muted-foreground">
                    {prediction.fix ?? ""}
                    {prediction.size ? ` ${formatQuantity(prediction.size)}` : ""}
                  </span>
                </td>
              </tr>
            )}
            {points.map((h) => (
              <tr key={h.hit_id}>
                <th scope="row" className={cn(TD, "font-normal whitespace-nowrap")}>
                  {h.hit_id}
                  <span className="block text-muted-foreground">{h.block}</span>
                </th>
                <td className={TD}>{fmtM(h.wall_x_m as number)}</td>
                <td className={TD}>{fmtM(h.wall_y_m as number)}</td>
                <td className={TD}>{h.wall_unc_m === null ? "—" : `${cm.format(h.wall_unc_m * 100)} cm`}</td>
                <td className={TD}>{h.miss_m === null ? "—" : fmtM(h.miss_m)}</td>
                <td className={cn(TD, "whitespace-nowrap")}>
                  <HonestyTag label={h.label ?? dataLabel} /> <span className="text-muted-foreground">{sourceWords(h)}</span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {points.length === 0 && <p className="px-3 py-2.5 text-xs text-muted-foreground">No hit has a wall point yet.</p>}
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
