"use client";

// The front wall with the target box (cyan: the fix, what to aim at). Drawn to scale in centimetres as the player
// sees it facing the front wall, so for a right-hander the forehand side wall is on the right. With `onMove` it is
// a control: tap or drag to put the target there, or focus it and use the arrow keys (Shift for bigger steps).
// The box stops 0.15 m above the tin, where shotq stops counting a drive (target.ts drawnBox). With `seen` false
// (the camera can't see all of it from the chosen spot, so it would not be scored) it is drawn grey and dashed.

import { useRef, type KeyboardEvent, type PointerEvent } from "react";
import { GHOST_COLOUR } from "../colours";
import { STEP_M, WALL, describe, drawnBox, type Target } from "./target";

const CM = 100;
const W = WALL.width_m * CM;
const H = WALL.out_line_m * CM;
const PAD = { left: 8, right: 8, top: 8, bottom: 40 };

type Props = {
  target: Target;
  hand: "right" | "left";
  /** Makes the wall a control. Gets the new centre in metres (the caller keeps it on the wall). */
  onMove?: (x_m: number, y_m: number) => void;
  /** The on-court view: heavier lines and bigger names. */
  big?: boolean;
  className?: string;
  /** Names the control for screen readers. */
  label?: string;
  /** False when the camera can't see all of the box: drawn grey and dashed. */
  seen?: boolean;
};

export function TargetWall({ target, hand, onMove, big = false, className, label, seen = true }: Props) {
  const svg = useRef<SVGSVGElement>(null);
  const dragging = useRef(false);
  const right = hand === "right";
  const sx = (x_m: number) => PAD.left + (right ? W - x_m * CM : x_m * CM);
  const sy = (y_m: number) => PAD.top + H - y_m * CM;
  const box = drawnBox(target);
  const bx0 = Math.min(sx(box.left_m), sx(box.right_m));
  const bw = Math.abs(sx(box.right_m) - sx(box.left_m));
  const font = big ? 22 : 20;
  const line = big ? 2 : 1;

  function toWall(e: PointerEvent<SVGSVGElement>): [number, number] | null {
    const el = svg.current;
    const m = el?.getScreenCTM();
    if (!el || !m) return null;
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
    const xFromLeft = (p.x - PAD.left) / CM;
    return [right ? WALL.width_m - xFromLeft : xFromLeft, (PAD.top + H - p.y) / CM];
  }

  function place(e: PointerEvent<SVGSVGElement>) {
    const at = toWall(e);
    if (at && onMove) onMove(at[0], at[1]);
  }

  function onKey(e: KeyboardEvent<SVGSVGElement>) {
    if (!onMove) return;
    const step = STEP_M * (e.shiftKey ? 5 : 1);
    // Left and right move across the wall as the player sees it.
    const across = right ? -1 : 1;
    const moves: Record<string, [number, number]> = {
      ArrowLeft: [-step * across, 0],
      ArrowRight: [step * across, 0],
      ArrowUp: [0, step],
      ArrowDown: [0, -step],
    };
    const d = moves[e.key];
    if (!d) return;
    e.preventDefault();
    onMove(target.x_m + d[0], target.y_m + d[1]);
  }

  const interactive = Boolean(onMove);
  return (
    <svg
      ref={svg}
      viewBox={`0 0 ${W + PAD.left + PAD.right} ${H + PAD.top + PAD.bottom}`}
      className={className}
      role={interactive ? "application" : "img"}
      aria-roledescription={interactive ? "target placer" : undefined}
      aria-label={label ?? `Front wall with the target box: ${describe(target)}`}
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
      <defs>
        <pattern id={big ? "tin-big" : "tin"} width="14" height="14" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <line x1="0" y1="0" x2="0" y2="14" stroke="var(--line-strong)" strokeWidth="1.5" />
        </pattern>
      </defs>
      {/* 1 m grid */}
      <g stroke="var(--line)" strokeWidth={1} vectorEffect="non-scaling-stroke">
        {[1, 2, 3, 4, 5, 6].map((m) => (
          <line key={`x${m}`} x1={sx(m)} x2={sx(m)} y1={PAD.top} y2={PAD.top + H} vectorEffect="non-scaling-stroke" />
        ))}
        {[1, 2, 3, 4].map((m) => (
          <line key={`y${m}`} x1={PAD.left} x2={PAD.left + W} y1={sy(m)} y2={sy(m)} vectorEffect="non-scaling-stroke" />
        ))}
      </g>
      <rect x={PAD.left} y={sy(WALL.tin_m)} width={W} height={WALL.tin_m * CM} fill={`url(#${big ? "tin-big" : "tin"})`} />
      <rect x={PAD.left} y={PAD.top} width={W} height={H} fill="none" stroke="var(--line-strong)" strokeWidth={line} vectorEffect="non-scaling-stroke" />
      <g stroke="var(--line-strong)" strokeWidth={line} vectorEffect="non-scaling-stroke">
        <line x1={PAD.left} x2={PAD.left + W} y1={sy(WALL.tin_m)} y2={sy(WALL.tin_m)} vectorEffect="non-scaling-stroke" />
        <line x1={PAD.left} x2={PAD.left + W} y1={sy(WALL.service_line_m)} y2={sy(WALL.service_line_m)} vectorEffect="non-scaling-stroke" />
      </g>
      <g fill="var(--muted-foreground)" fontFamily="var(--ghost-mono), ui-monospace, monospace" fontSize={font} letterSpacing="0.12em">
        <text x={right ? PAD.left + 10 : PAD.left + W - 10} y={sy(WALL.service_line_m) - 8} textAnchor={right ? "start" : "end"}>
          SERVICE LINE
        </text>
        <text x={right ? PAD.left + 10 : PAD.left + W - 10} y={sy(WALL.tin_m / 2) + font / 3} textAnchor={right ? "start" : "end"}>
          TIN
        </text>
        <text x={right ? PAD.left + W : PAD.left} y={PAD.top + H + font + 12} textAnchor={right ? "end" : "start"}>
          {right ? "FOREHAND SIDE WALL →" : "← FOREHAND SIDE WALL"}
        </text>
      </g>
      {/* The target box, and its centre as a white cross */}
      <rect
        x={bx0}
        y={sy(box.top_m)}
        width={bw}
        height={(box.top_m - box.bottom_m) * CM}
        fill={seen ? GHOST_COLOUR : "none"}
        fillOpacity={big ? 0.22 : 0.16}
        stroke={seen ? GHOST_COLOUR : "var(--muted-foreground)"}
        strokeWidth={big ? 3 : 2}
        strokeDasharray={seen ? undefined : "14 10"}
        vectorEffect="non-scaling-stroke"
      />
      <g stroke="var(--foreground)" strokeWidth={line} vectorEffect="non-scaling-stroke">
        <line x1={sx(target.x_m) - 12} x2={sx(target.x_m) + 12} y1={sy(target.y_m)} y2={sy(target.y_m)} vectorEffect="non-scaling-stroke" />
        <line x1={sx(target.x_m)} x2={sx(target.x_m)} y1={sy(target.y_m) - 12} y2={sy(target.y_m) + 12} vectorEffect="non-scaling-stroke" />
      </g>
    </svg>
  );
}
