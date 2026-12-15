"use client";

// The tennis court from behind you, as you stand at your baseline: the far half beyond the net at the top, the
// net across the middle, a strip of your own half at the bottom. The target zone is cyan (what to aim at), drawn to
// scale in centimetres in the hitter's frame (side from the centre line, + to your right; depth beyond the net).
// services/groundtarget/report.py draws the report's scatter the same way round. With `onMove` it is a control:
// tap or drag to put the zone's middle there, or focus it and use the arrow keys (Shift for bigger steps).

import { useRef, type KeyboardEvent, type PointerEvent } from "react";
import { GHOST_COLOUR } from "../../colours";
import { COURT, STEP_M, type Zone } from "./ground";

const CM = 100;
const OWN_M = 3.2; // of your own half shown below the net
const MARGIN_M = 0.7; // beside the doubles lines
const PAD = { top: 70, bottom: 70 };

type Props = {
  zone: Zone;
  /** Makes the court a control. Gets the new middle in metres (the caller keeps the zone on the court). */
  onMove?: (side_m: number, depth_m: number) => void;
  /** The on-court view: heavier lines and bigger words. */
  big?: boolean;
  className?: string;
  /** Names the drawing (or the control) for screen readers. */
  label: string;
};

export function GroundCourt({ zone, onMove, big = false, className, label }: Props) {
  const svg = useRef<SVGSVGElement>(null);
  const dragging = useRef(false);
  const xMin = -(COURT.doubles_half_m + MARGIN_M);
  const W = 2 * (COURT.doubles_half_m + MARGIN_M) * CM;
  const H = (COURT.baseline_m + OWN_M) * CM;
  const sx = (side_m: number) => (side_m - xMin) * CM;
  const sy = (depth_m: number) => PAD.top + (COURT.baseline_m - depth_m) * CM;
  const font = big ? 34 : 30;
  const line = big ? 2 : 1;
  const mid = { x: (zone.side_from_m + zone.side_to_m) / 2, y: (zone.depth_from_m + zone.depth_to_m) / 2 };

  function toCourt(e: PointerEvent<SVGSVGElement>): [number, number] | null {
    const m = svg.current?.getScreenCTM();
    if (!m) return null;
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
    return [p.x / CM + xMin, COURT.baseline_m - (p.y - PAD.top) / CM];
  }
  function place(e: PointerEvent<SVGSVGElement>) {
    const at = toCourt(e);
    if (at && onMove) onMove(at[0], at[1]);
  }
  function onKey(e: KeyboardEvent<SVGSVGElement>) {
    if (!onMove) return;
    const step = STEP_M * (e.shiftKey ? 5 : 1);
    const moves: Record<string, [number, number]> = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] };
    const d = moves[e.key];
    if (!d) return;
    e.preventDefault();
    onMove(mid.x + d[0], mid.y + d[1]);
  }

  const interactive = Boolean(onMove);
  const mono = { fontFamily: "var(--ghost-mono), ui-monospace, monospace", fontSize: font, letterSpacing: "0.12em" };
  const ws = COURT.half_width_m;
  const wd = COURT.doubles_half_m;
  const lines: [number, number, number, number][] = [
    [-wd, COURT.baseline_m, wd, COURT.baseline_m],
    [-wd, -OWN_M, -wd, COURT.baseline_m],
    [wd, -OWN_M, wd, COURT.baseline_m],
    [-ws, -OWN_M, -ws, COURT.baseline_m],
    [ws, -OWN_M, ws, COURT.baseline_m],
    [-ws, COURT.service_m, ws, COURT.service_m],
    [-ws, -COURT.service_m, ws, -COURT.service_m],
    [0, -COURT.service_m, 0, COURT.service_m],
  ];
  return (
    <svg
      ref={svg}
      viewBox={`0 0 ${W} ${H + PAD.top + PAD.bottom}`}
      className={className}
      role={interactive ? "application" : "img"}
      aria-roledescription={interactive ? "target placer" : undefined}
      aria-label={label}
      tabIndex={interactive ? 0 : undefined}
      onKeyDown={interactive ? onKey : undefined}
      onPointerDown={
        interactive
          ? (e) => {
              dragging.current = true;
              e.currentTarget.setPointerCapture(e.pointerId);
              place(e);
            }
          : undefined
      }
      onPointerMove={interactive ? (e) => dragging.current && place(e) : undefined}
      onPointerUp={interactive ? () => (dragging.current = false) : undefined}
      onPointerCancel={interactive ? () => (dragging.current = false) : undefined}
      style={interactive ? { touchAction: "none", cursor: "crosshair" } : undefined}
    >
      <rect x={sx(-wd)} y={sy(COURT.baseline_m)} width={2 * wd * CM} height={(COURT.baseline_m + OWN_M) * CM} fill="#0b0b0b" />
      <g stroke="var(--line-strong)" strokeWidth={line}>
        {lines.map(([a, b, c, d], i) => (
          <line key={i} x1={sx(a)} y1={sy(b)} x2={sx(c)} y2={sy(d)} vectorEffect="non-scaling-stroke" />
        ))}
      </g>
      <line x1={sx(-wd - 0.5)} x2={sx(wd + 0.5)} y1={sy(0)} y2={sy(0)} stroke="var(--foreground)" strokeWidth={big ? 4 : 3} vectorEffect="non-scaling-stroke" />
      <rect
        x={sx(zone.side_from_m)}
        y={sy(zone.depth_to_m)}
        width={(zone.side_to_m - zone.side_from_m) * CM}
        height={(zone.depth_to_m - zone.depth_from_m) * CM}
        fill={GHOST_COLOUR}
        fillOpacity={big ? 0.24 : 0.18}
        stroke={GHOST_COLOUR}
        strokeWidth={big ? 3 : 2}
        vectorEffect="non-scaling-stroke"
      />
      <g stroke="var(--foreground)" strokeWidth={line}>
        <line x1={sx(mid.x) - 18} x2={sx(mid.x) + 18} y1={sy(mid.y)} y2={sy(mid.y)} vectorEffect="non-scaling-stroke" />
        <line x1={sx(mid.x)} x2={sx(mid.x)} y1={sy(mid.y) - 18} y2={sy(mid.y) + 18} vectorEffect="non-scaling-stroke" />
      </g>
      <g fill="var(--muted-foreground)" {...mono}>
        <text x={sx(0)} y={sy(COURT.baseline_m) - 22} textAnchor="middle">
          BASELINE
        </text>
        <text x={sx(-ws) + 14} y={sy(COURT.service_m) - 14}>
          SERVICE LINE
        </text>
        <text x={sx(-wd - 0.5)} y={sy(0) - 14}>
          NET
        </text>
        <text x={sx(0)} y={sy(-OWN_M) + font + 22} textAnchor="middle" fill="var(--soft)">
          YOU
        </text>
        <text x={sx(-wd)} y={sy(-OWN_M) + font + 22}>
          ← LEFT
        </text>
        <text x={sx(wd)} y={sy(-OWN_M) + font + 22} textAnchor="end">
          RIGHT →
        </text>
      </g>
    </svg>
  );
}
