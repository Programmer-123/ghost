"use client";

// The floor from above with the floor landing zone for the first bounce (cyan: what to aim at; grey and dashed
// when the camera can't see it from the chosen spot, so it would not be scored). Drawn to scale in centimetres,
// the front wall at the top, and the forehand side wall on the same side as on the front-wall view (the right for a
// right-hander). With `onMove` it is a control: tap or drag to put the zone's centre there, or focus it and use the
// arrow keys (Shift for bigger steps). The camera spot, when given, is marked where the tripod stands.

import { useRef, type KeyboardEvent, type PointerEvent } from "react";
import { GHOST_COLOUR } from "../colours";
import { FLOOR, STEP_M, describeFloor, drawnFloor, type Floor } from "./target";

const CM = 100;
const W = FLOOR.width_m * CM;
const L = FLOOR.length_m * CM;
const PAD = { left: 8, right: 8, top: 40, bottom: 8 };

type Props = {
  floor: Floor;
  hand: "right" | "left";
  onMove?: (x_m: number, z_m: number) => void;
  /** False when the camera can't see all of the zone: drawn grey and dashed. */
  seen?: boolean;
  /** The tripod's spot, [from the forehand wall, from the front wall], metres. */
  camera?: readonly [number, number];
  big?: boolean;
  className?: string;
  label?: string;
};

export function FloorZone({ floor, hand, onMove, seen = true, camera, big = false, className, label }: Props) {
  const svg = useRef<SVGSVGElement>(null);
  const dragging = useRef(false);
  const right = hand === "right";
  const sx = (x_m: number) => PAD.left + (right ? W - x_m * CM : x_m * CM);
  const sy = (z_m: number) => PAD.top + z_m * CM;
  const d = drawnFloor(floor);
  const zx0 = Math.min(sx(d.lo_m), sx(d.hi_m));
  const zw = Math.abs(sx(d.hi_m) - sx(d.lo_m));
  const font = big ? 26 : 22;
  const line = big ? 2 : 1;

  function toFloor(e: PointerEvent<SVGSVGElement>): [number, number] | null {
    const el = svg.current;
    const m = el?.getScreenCTM();
    if (!el || !m) return null;
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
    const xFromLeft = (p.x - PAD.left) / CM;
    return [right ? FLOOR.width_m - xFromLeft : xFromLeft, (p.y - PAD.top) / CM];
  }

  function place(e: PointerEvent<SVGSVGElement>) {
    const at = toFloor(e);
    if (at && onMove) onMove(at[0], at[1]);
  }

  function onKey(e: KeyboardEvent<SVGSVGElement>) {
    if (!onMove) return;
    const step = STEP_M * (e.shiftKey ? 5 : 1);
    const across = right ? -1 : 1; // left and right move across the court as the player sees it
    const moves: Record<string, [number, number]> = {
      ArrowLeft: [-step * across, 0],
      ArrowRight: [step * across, 0],
      ArrowUp: [0, -step], // towards the front wall, at the top
      ArrowDown: [0, step],
    };
    const mv = moves[e.key];
    if (!mv) return;
    e.preventDefault();
    onMove(floor.x_m + mv[0], floor.z_m + mv[1]);
  }

  const interactive = Boolean(onMove);
  const half = FLOOR.width_m / 2;
  const box = FLOOR.box_m;
  return (
    <svg
      ref={svg}
      viewBox={`0 0 ${W + PAD.left + PAD.right} ${L + PAD.top + PAD.bottom}`}
      className={className}
      role={interactive ? "application" : "img"}
      aria-roledescription={interactive ? "floor zone placer" : undefined}
      aria-label={label ?? `The floor from above with the floor zone: ${describeFloor(floor)}`}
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
      {/* 1 m grid */}
      <g stroke="var(--line)" strokeWidth={1}>
        {[1, 2, 3, 4, 5, 6].map((m) => (
          <line key={`x${m}`} x1={sx(m)} x2={sx(m)} y1={PAD.top} y2={PAD.top + L} vectorEffect="non-scaling-stroke" />
        ))}
        {[1, 2, 3, 4, 5, 6, 7, 8, 9].map((m) => (
          <line key={`z${m}`} x1={PAD.left} x2={PAD.left + W} y1={sy(m)} y2={sy(m)} vectorEffect="non-scaling-stroke" />
        ))}
      </g>
      <rect x={PAD.left} y={PAD.top} width={W} height={L} fill="none" stroke="var(--line-strong)" strokeWidth={line} vectorEffect="non-scaling-stroke" />
      {/* the front wall, the short line, the half-court line and the service boxes */}
      <g stroke="var(--line-strong)" strokeWidth={line} fill="none" vectorEffect="non-scaling-stroke">
        <line x1={PAD.left} x2={PAD.left + W} y1={PAD.top} y2={PAD.top} strokeWidth={line * 4} vectorEffect="non-scaling-stroke" />
        <line x1={PAD.left} x2={PAD.left + W} y1={sy(FLOOR.short_line_m)} y2={sy(FLOOR.short_line_m)} vectorEffect="non-scaling-stroke" />
        <line x1={sx(half)} x2={sx(half)} y1={sy(FLOOR.short_line_m)} y2={PAD.top + L} vectorEffect="non-scaling-stroke" />
        <rect x={Math.min(sx(0), sx(box))} y={sy(FLOOR.short_line_m)} width={box * CM} height={box * CM} vectorEffect="non-scaling-stroke" />
        <rect x={Math.min(sx(FLOOR.width_m - box), sx(FLOOR.width_m))} y={sy(FLOOR.short_line_m)} width={box * CM} height={box * CM} vectorEffect="non-scaling-stroke" />
      </g>
      <g fill="var(--muted-foreground)" fontFamily="var(--ghost-mono), ui-monospace, monospace" fontSize={font} letterSpacing="0.12em">
        <text x={PAD.left + W / 2} y={PAD.top - 12} textAnchor="middle">
          FRONT WALL
        </text>
        <text x={right ? PAD.left + W - 10 : PAD.left + 10} y={sy(FLOOR.short_line_m) - 10} textAnchor={right ? "end" : "start"}>
          SHORT LINE
        </text>
      </g>
      {camera && (
        <g aria-hidden>
          <rect x={sx(camera[0]) - 16} y={sy(camera[1]) - 16} width={32} height={32} fill="var(--foreground)" />
          <text
            x={sx(camera[0])}
            y={sy(camera[1]) - 26}
            textAnchor="middle"
            fill="var(--foreground)"
            fontFamily="var(--ghost-mono), ui-monospace, monospace"
            fontSize={font}
            letterSpacing="0.12em"
          >
            CAMERA
          </text>
        </g>
      )}
      <rect
        x={zx0}
        y={sy(d.near_m)}
        width={zw}
        height={(d.far_m - d.near_m) * CM}
        fill={seen ? GHOST_COLOUR : "none"}
        fillOpacity={big ? 0.22 : 0.16}
        stroke={seen ? GHOST_COLOUR : "var(--muted-foreground)"}
        strokeWidth={big ? 3 : 2}
        strokeDasharray={seen ? undefined : "14 10"}
        vectorEffect="non-scaling-stroke"
      />
      <g stroke="var(--foreground)" strokeWidth={line} vectorEffect="non-scaling-stroke">
        <line x1={sx(floor.x_m) - 12} x2={sx(floor.x_m) + 12} y1={sy(floor.z_m)} y2={sy(floor.z_m)} vectorEffect="non-scaling-stroke" />
        <line x1={sx(floor.x_m)} x2={sx(floor.x_m)} y1={sy(floor.z_m) - 12} y2={sy(floor.z_m) + 12} vectorEffect="non-scaling-stroke" />
      </g>
    </svg>
  );
}
