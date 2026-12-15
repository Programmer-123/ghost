"use client";

// The pitch from above with the block's target zone (cyan: what to aim at), as the bowler sees it running in: the
// batter's stumps at the top, the bowler's left on the left, so a right-hand batter's off side is on the left. It
// is drawn wider than to scale (STRETCH) so the line can be seen at all. With `onMove` it is a control: tap or drag
// to put the zone's centre there, or focus it and use the arrow keys (Shift for bigger steps).

import { useRef, type KeyboardEvent, type PointerEvent } from "react";
import { GHOST_COLOUR } from "../../colours";
import {
  MAX_LENGTH_M,
  PITCH_HALF_WIDTH_M,
  POPPING_M,
  RETURN_HALF_M,
  STEP_LENGTH_M,
  STEP_LINE_M,
  STUMP_X_M,
  describe,
  offSign,
  type Target,
} from "./bowl";

const CM = 100;
const STRETCH = 2.5;
const HALF_M = 1.75; // drawn either side of the middle-stump line
const BEHIND_M = 1.0; // drawn behind the batter's stumps
const SHOWN_M = MAX_LENGTH_M + 0.5;
const PAD = { left: 56, right: 56, top: 64, bottom: 56 };
const W = 2 * HALF_M * CM * STRETCH;
const H = (SHOWN_M + BEHIND_M) * CM;

type Props = {
  target: Target;
  /** Makes the pitch a control. Gets the new centre: metres from the batter's stumps, metres to the off side. */
  onMove?: (length_m: number, off_m: number) => void;
  /** The on-the-nets view: heavier lines and bigger words. */
  big?: boolean;
  className?: string;
  /** Names the control for screen readers. */
  label?: string;
};

export function PitchMap({ target, onMove, big = false, className, label }: Props) {
  const svg = useRef<SVGSVGElement>(null);
  const dragging = useRef(false);
  const sign = offSign(target.batter);
  const sx = (x_m: number) => PAD.left + (Math.max(-HALF_M, Math.min(HALF_M, x_m)) + HALF_M) * CM * STRETCH;
  const sy = (y_m: number) => PAD.top + (y_m + BEHIND_M) * CM;
  const fromOff = (off: number) => sign * off;
  const x0 = Math.min(sx(fromOff(target.line_from_m)), sx(fromOff(target.line_to_m)));
  const x1 = Math.max(sx(fromOff(target.line_from_m)), sx(fromOff(target.line_to_m)));
  const font = big ? 30 : 26;
  const line = big ? 2 : 1;
  const offLeft = sign < 0;

  function toPitch(e: PointerEvent<SVGSVGElement>): [number, number] | null {
    const el = svg.current;
    const m = el?.getScreenCTM();
    if (!el || !m) return null;
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
    const x = (p.x - PAD.left) / (CM * STRETCH) - HALF_M;
    const y = (p.y - PAD.top) / CM - BEHIND_M;
    return [y, sign * x];
  }

  function place(e: PointerEvent<SVGSVGElement>) {
    const at = toPitch(e);
    if (at && onMove) onMove(at[0], at[1]);
  }

  function onKey(e: KeyboardEvent<SVGSVGElement>) {
    if (!onMove) return;
    const k = e.shiftKey ? 5 : 1;
    const cl = (target.length_from_m + target.length_to_m) / 2;
    const cn = (target.line_from_m + target.line_to_m) / 2;
    // Up is towards the batter (fuller); left and right move across the pitch as drawn.
    const moves: Record<string, [number, number]> = {
      ArrowUp: [-STEP_LENGTH_M * k, 0],
      ArrowDown: [STEP_LENGTH_M * k, 0],
      ArrowLeft: [0, -STEP_LINE_M * k * sign],
      ArrowRight: [0, STEP_LINE_M * k * sign],
    };
    const d = moves[e.key];
    if (!d) return;
    e.preventDefault();
    onMove(cl + d[0], cn + d[1]);
  }

  const interactive = Boolean(onMove);
  const marks = [2, 4, 6, 8, 10, 12].filter((m) => m <= SHOWN_M);
  return (
    <svg
      ref={svg}
      viewBox={`0 0 ${W + PAD.left + PAD.right} ${H + PAD.top + PAD.bottom}`}
      className={className}
      role={interactive ? "application" : "img"}
      aria-roledescription={interactive ? "target placer" : undefined}
      aria-label={label ?? `The pitch from the bowler's end with the target zone: ${describe(target)}`}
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
      {/* The pitch strip, with a faint line every 2 m from the batter's stumps */}
      <rect x={sx(-PITCH_HALF_WIDTH_M)} y={sy(-BEHIND_M)} width={sx(PITCH_HALF_WIDTH_M) - sx(-PITCH_HALF_WIDTH_M)} height={H} fill="var(--panel, #07080b)" stroke="var(--line-strong)" strokeWidth={line} vectorEffect="non-scaling-stroke" />
      <g stroke="var(--line)" strokeWidth={1} vectorEffect="non-scaling-stroke">
        {marks.map((m) => (
          <line key={m} x1={sx(-PITCH_HALF_WIDTH_M)} x2={sx(PITCH_HALF_WIDTH_M)} y1={sy(m)} y2={sy(m)} strokeDasharray="6 8" vectorEffect="non-scaling-stroke" />
        ))}
      </g>
      {/* Creases at the batter's end: bowling crease through the stumps, popping crease, return creases */}
      <g stroke="var(--muted-foreground)" strokeWidth={line + 1} vectorEffect="non-scaling-stroke">
        <line x1={sx(-RETURN_HALF_M)} x2={sx(RETURN_HALF_M)} y1={sy(0)} y2={sy(0)} vectorEffect="non-scaling-stroke" />
        <line x1={sx(-HALF_M)} x2={sx(HALF_M)} y1={sy(POPPING_M)} y2={sy(POPPING_M)} vectorEffect="non-scaling-stroke" />
        <line x1={sx(-RETURN_HALF_M)} x2={sx(-RETURN_HALF_M)} y1={sy(-BEHIND_M)} y2={sy(POPPING_M)} vectorEffect="non-scaling-stroke" />
        <line x1={sx(RETURN_HALF_M)} x2={sx(RETURN_HALF_M)} y1={sy(-BEHIND_M)} y2={sy(POPPING_M)} vectorEffect="non-scaling-stroke" />
      </g>
      {/* The target zone */}
      <rect
        x={x0}
        y={sy(target.length_from_m)}
        width={Math.max(2, x1 - x0)}
        height={(target.length_to_m - target.length_from_m) * CM}
        fill={GHOST_COLOUR}
        fillOpacity={big ? 0.34 : 0.22}
        stroke={GHOST_COLOUR}
        strokeWidth={big ? 3 : 2}
        vectorEffect="non-scaling-stroke"
      />
      {/* The stumps */}
      <g fill="var(--foreground)">
        {[-STUMP_X_M, 0, STUMP_X_M].map((x) => (
          <circle key={x} cx={sx(x)} cy={sy(0)} r={big ? 9 : 7} />
        ))}
      </g>
      <g fill="var(--muted-foreground)" fontFamily="var(--ghost-mono), ui-monospace, monospace" fontSize={font} letterSpacing="0.12em">
        <text x={PAD.left} y={PAD.top - 22} textAnchor="start">
          {offLeft ? "OFF" : "LEG"}
        </text>
        <text x={PAD.left + W} y={PAD.top - 22} textAnchor="end">
          {offLeft ? "LEG" : "OFF"}
        </text>
        <text x={PAD.left + W / 2} y={PAD.top - 22} textAnchor="middle">
          BATTER
        </text>
        {marks.map((m) => (
          <text key={m} x={sx(PITCH_HALF_WIDTH_M) + 8} y={sy(m) + font / 3} textAnchor="start" fontSize={font * 0.8}>
            {m} M
          </text>
        ))}
        <text x={PAD.left + W / 2} y={PAD.top + H + font + 14} textAnchor="middle">
          ↓ YOU RUN IN FROM HERE
        </text>
      </g>
    </svg>
  );
}
