"use client";

// The far service box from above, as the server sees it from behind the baseline: the net at the bottom, the
// service line at the top, the box you serve into drawn bright and a strip of the other box dim beside it. The
// target zone is cyan (the fix, what to aim at), cut off at the box's lines. Drawn to scale in centimetres. With
// `onMove` it is a control: tap or drag to put the zone's middle there, or focus it and use the arrow keys (Shift
// for bigger steps). services/serve/practice.py draws the report's box the same way round.

import { useRef, type KeyboardEvent, type PointerEvent } from "react";
import { GHOST_COLOUR } from "../colours";
import { BOX, SERVE_STEP_M, describeServe, drawnZone, wideSign, type ServeTarget, type Side } from "./serve-target";

const CM = 100;
const BESIDE_M = 0.6; // beyond the sideline
const OTHER_M = 1.3; // of the other box
const PAD = { top: 64, bottom: 64 };

type Props = {
  target: ServeTarget;
  side: Side;
  /** Makes the box a control. Gets the new middle in box metres (the caller keeps it in the box). */
  onMove?: (from_centre_m: number, from_net_m: number) => void;
  /** The on-court view: heavier lines and bigger words. */
  big?: boolean;
  className?: string;
  /** Names the control for screen readers. */
  label?: string;
};

export function ServeCourt({ target, side, onMove, big = false, className, label }: Props) {
  const svg = useRef<SVGSVGElement>(null);
  const dragging = useRef(false);
  const w = wideSign(side);
  // The drawing runs left to right across the court as the server sees it; court x = w * from_centre.
  const xMin = side === "deuce" ? -(BOX.width_m + BESIDE_M) : -OTHER_M;
  const xMax = side === "deuce" ? OTHER_M : BOX.width_m + BESIDE_M;
  const W = (xMax - xMin) * CM;
  const H = BOX.service_from_net_m * CM;
  const sx = (from_centre_m: number) => (w * from_centre_m - xMin) * CM;
  const sy = (from_net_m: number) => PAD.top + H - from_net_m * CM;
  const z = drawnZone(target);
  const zx = [sx(z.side_lo_m), sx(z.side_hi_m)].sort((a, b) => a - b);
  const font = big ? 30 : 26;
  const line = big ? 2 : 1;
  const cx = sx(target.from_centre_m);
  const cy = sy(target.from_net_m);
  const sideline = sx(BOX.width_m);
  const centre = sx(0);
  const other = sx(-OTHER_M);

  function toBox(e: PointerEvent<SVGSVGElement>): [number, number] | null {
    const el = svg.current;
    const m = el?.getScreenCTM();
    if (!el || !m) return null;
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
    const courtX = p.x / CM + xMin;
    return [w * courtX, (PAD.top + H - p.y) / CM];
  }

  function place(e: PointerEvent<SVGSVGElement>) {
    const at = toBox(e);
    if (at && onMove) onMove(at[0], at[1]);
  }

  function onKey(e: KeyboardEvent<SVGSVGElement>) {
    if (!onMove) return;
    const step = SERVE_STEP_M * (e.shiftKey ? 5 : 1);
    // Left and right move across the court as the server sees it; up is deeper, towards the service line.
    const moves: Record<string, [number, number]> = {
      ArrowLeft: [-step * w, 0],
      ArrowRight: [step * w, 0],
      ArrowUp: [0, step],
      ArrowDown: [0, -step],
    };
    const d = moves[e.key];
    if (!d) return;
    e.preventDefault();
    onMove(target.from_centre_m + d[0], target.from_net_m + d[1]);
  }

  const interactive = Boolean(onMove);
  const mono = { fontFamily: "var(--ghost-mono), ui-monospace, monospace", fontSize: font, letterSpacing: "0.12em" };
  const sidelineAnchor = side === "deuce" ? "start" : "end";
  const sidelineText = sideline + (side === "deuce" ? 12 : -12);
  return (
    <svg
      ref={svg}
      viewBox={`0 0 ${W} ${H + PAD.top + PAD.bottom}`}
      className={className}
      role={interactive ? "application" : "img"}
      aria-roledescription={interactive ? "target placer" : undefined}
      aria-label={label ?? `The ${side} service box from behind you, net at the bottom, with the target zone: ${describeServe(target, side)}`}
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
      {/* 1 m grid in the box you serve into */}
      <g stroke="var(--line)" strokeWidth={1}>
        {[1, 2, 3].map((m) => (
          <line key={`x${m}`} x1={sx(m)} x2={sx(m)} y1={sy(0)} y2={sy(BOX.service_from_net_m)} vectorEffect="non-scaling-stroke" />
        ))}
        {[1, 2, 3, 4, 5, 6].map((m) => (
          <line key={`y${m}`} x1={Math.min(centre, sideline)} x2={Math.max(centre, sideline)} y1={sy(m)} y2={sy(m)} vectorEffect="non-scaling-stroke" />
        ))}
      </g>
      {/* The other box, dim: its service line runs off the edge */}
      <line x1={centre} x2={other} y1={sy(BOX.service_from_net_m)} y2={sy(BOX.service_from_net_m)} stroke="var(--line)" strokeWidth={line} vectorEffect="non-scaling-stroke" />
      {/* This box: sideline, centre service line, service line; then the net, the heaviest line */}
      <g stroke="var(--line-strong)" strokeWidth={line} vectorEffect="non-scaling-stroke">
        <line x1={sideline} x2={sideline} y1={sy(0)} y2={sy(BOX.service_from_net_m)} vectorEffect="non-scaling-stroke" />
        <line x1={centre} x2={centre} y1={sy(0)} y2={sy(BOX.service_from_net_m)} vectorEffect="non-scaling-stroke" />
        <line x1={centre} x2={sideline} y1={sy(BOX.service_from_net_m)} y2={sy(BOX.service_from_net_m)} vectorEffect="non-scaling-stroke" />
      </g>
      <line x1={0} x2={W} y1={sy(0)} y2={sy(0)} stroke="var(--foreground)" strokeWidth={big ? 4 : 3} vectorEffect="non-scaling-stroke" />
      <g fill="var(--muted-foreground)" {...mono}>
        <text x={sidelineText} y={sy(BOX.service_from_net_m) - 18} textAnchor={sidelineAnchor}>
          SERVICE LINE
        </text>
        <text x={centre} y={sy(BOX.service_from_net_m) - 18} textAnchor="middle">
          T
        </text>
        {/* Under the net: this box's name under it, and NET under the strip of the other box (named at its top) */}
        <text x={(centre + sideline) / 2} y={sy(0) + font + 18} textAnchor="middle" fill="var(--soft)">
          {side === "deuce" ? "DEUCE BOX" : "AD BOX"}
        </text>
        <text x={(centre + other) / 2} y={sy(0) + font + 18} textAnchor="middle">
          NET
        </text>
        <text x={(centre + other) / 2} y={sy(BOX.service_from_net_m) + font + 22} textAnchor="middle" opacity={0.6}>
          {side === "deuce" ? "AD" : "DEUCE"}
        </text>
        <text x={sidelineText} y={sy(0.35)} textAnchor={sidelineAnchor} fill="var(--soft)">
          {side === "deuce" ? "← WIDE" : "WIDE →"}
        </text>
      </g>
      {/* The zone, and its middle as a white cross */}
      <rect
        x={zx[0]}
        y={sy(z.depth_hi_m)}
        width={zx[1] - zx[0]}
        height={(z.depth_hi_m - z.depth_lo_m) * CM}
        fill={GHOST_COLOUR}
        fillOpacity={big ? 0.22 : 0.16}
        stroke={GHOST_COLOUR}
        strokeWidth={big ? 3 : 2}
        vectorEffect="non-scaling-stroke"
      />
      <g stroke="var(--foreground)" strokeWidth={line} vectorEffect="non-scaling-stroke">
        <line x1={cx - 16} x2={cx + 16} y1={cy} y2={cy} vectorEffect="non-scaling-stroke" />
        <line x1={cx} x2={cx} y1={cy - 16} y2={cy + 16} vectorEffect="non-scaling-stroke" />
      </g>
    </svg>
  );
}
