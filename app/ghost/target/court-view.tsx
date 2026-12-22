"use client";

// One picture of the court for the player: the front wall and the floor as seen from behind the back wall, with the
// box to hit on the wall and the box to land in on the floor (cyan: what to aim at). The part that counts is filled;
// a part that is only a guide is an outline. Drawn to scale through a simple pinhole camera behind and above the
// court, so the wall stays a flat rectangle. The forehand side wall is on the right for a right-hander.
// With `onWall` and `onFloor` it is a control: drag a box, tap the wall or the floor to put its box there, or focus a
// box and use the arrow keys (Shift for bigger steps). A finger that starts anywhere else still scrolls the page.

import { useEffect, useRef, useState, type KeyboardEvent, type MouseEvent, type PointerEvent } from "react";
import { GHOST_COLOUR } from "../colours";
import { FLOOR, STEP_M, WALL, drawnBox, drawnFloor, partsOf, type Part, type Target } from "./target";
import { depthWords, landWords, wallWords } from "./words";

const EYE = { back_m: 40, up_m: 11 }; // the picture's viewpoint, from the front wall and above the floor
const SCALE = 3000;
const SIDE_OUT_BACK_M = 2.13; // the side-wall out line at the back wall (services/physics/ball.py BACK_OUT_M)
export const MID = FLOOR.width_m / 2;
const PAD = 6;

/** A point on the picture from metres: left to right across the court, up from the floor, back from the front wall. */
export function project(x: number, up: number, back: number): [number, number] {
  const d = EYE.back_m - back;
  return [(SCALE * (x - MID)) / d, (SCALE * (EYE.up_m - up)) / d];
}

export const LOW_M = 2.9; // the picture stops here up the wall unless the box is higher, so a phone shows the boxes bigger
const FOOT = project(0, 0, 0)[1]; // where the front wall meets the floor
const [LEFT, BOTTOM] = project(0, 0, FLOOR.length_m);
function view(up_m: number): string {
  const top = project(0, up_m, 0)[1];
  return `${LEFT - PAD} ${top - PAD} ${-2 * LEFT + 2 * PAD} ${BOTTOM - top + 2 * PAD}`;
}

const line = (a: [number, number], b: [number, number]) => `M${a[0]} ${a[1]}L${b[0]} ${b[1]}`;
const ring = (pts: [number, number][]) => `M${pts.map((p) => p.join(" ")).join("L")}Z`;

type Props = {
  target: Target;
  hand: "right" | "left";
  /** The new centre in metres; the caller keeps it on the wall or the floor. */
  onWall?: (x_m: number, y_m: number) => void;
  onFloor?: (x_m: number, z_m: number) => void;
  /** The on-court view: heavier lines and bigger names. */
  big?: boolean;
  /** Leaves the wall box out, for a target that is only where the ball lands (the coach page). */
  landOnly?: boolean;
  className?: string;
};

export function CourtView({ target, hand, onWall, onFloor, big = false, landOnly = false, className }: Props) {
  const svg = useRef<SVGSVGElement>(null);
  const handles = useRef<Partial<Record<Part, SVGGElement | null>>>({});
  // The part being dragged, and how far from its centre the finger took hold, so the box doesn't jump.
  const drag = useRef<{ part: Part; dx: number; dy: number } | null>(null);
  const live = Boolean(onWall && onFloor);
  const right = hand === "right";
  const X = (from_forehand_m: number) => (right ? FLOOR.width_m - from_forehand_m : from_forehand_m);
  const counts = partsOf(target);

  // iOS scrolls the page from a touch that starts on a box unless that touch is refused; React's own touch
  // listeners can't refuse one.
  useEffect(() => {
    if (!live) return;
    const els = Object.values(handles.current).filter((g): g is SVGGElement => Boolean(g));
    const hold = (e: TouchEvent) => e.preventDefault();
    els.forEach((g) => g.addEventListener("touchstart", hold, { passive: false }));
    return () => els.forEach((g) => g.removeEventListener("touchstart", hold));
  }, [live]);

  const box = drawnBox(target);
  // The whole wall, or only its lower part. Held still during a drag, so the picture doesn't resize under the finger.
  const [held, setHeld] = useState<boolean | null>(null);
  const tall = held ?? (!landOnly && box.top_m > LOW_M - 0.3);
  const wallRing: [number, number][] = [
    project(X(box.left_m), box.top_m, 0),
    project(X(box.right_m), box.top_m, 0),
    project(X(box.right_m), box.bottom_m, 0),
    project(X(box.left_m), box.bottom_m, 0),
  ];
  const f = target.floor;
  const d = f && drawnFloor(f);
  const floorRing: [number, number][] = d
    ? [project(X(d.lo_m), 0, d.near_m), project(X(d.hi_m), 0, d.near_m), project(X(d.hi_m), 0, d.far_m), project(X(d.lo_m), 0, d.far_m)]
    : [];

  /** Where a screen point is on the front wall or on the floor: [from the forehand side wall, up or back]. */
  function metres(e: { clientX: number; clientY: number }, part?: Part): { part: Part; at: [number, number] } | null {
    const m = svg.current?.getScreenCTM();
    if (!m) return null;
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
    const on = part ?? (p.y <= FOOT ? "wall" : "floor");
    const depth = on === "wall" ? EYE.back_m : (SCALE * EYE.up_m) / Math.max(p.y, FOOT);
    const x = MID + (p.x * depth) / SCALE;
    return { part: on, at: [X(x), on === "wall" ? EYE.up_m - (p.y * depth) / SCALE : EYE.back_m - depth] };
  }

  const centre = (part: Part): [number, number] => (part === "wall" ? [target.x_m, target.y_m] : [f?.x_m ?? 0, f?.z_m ?? 0]);
  const move = (part: Part, a: number, b: number) => (part === "wall" ? onWall?.(a, b) : onFloor?.(a, b));

  function tap(e: MouseEvent<SVGSVGElement>) {
    const hit = metres(e);
    if (hit) move(hit.part, ...hit.at);
  }

  function letGo() {
    drag.current = null;
    setHeld(null);
  }

  function handle(part: Part, words: string) {
    if (!live) return {};
    return {
      ref: (g: SVGGElement | null) => {
        handles.current[part] = g;
      },
      tabIndex: 0,
      role: "application",
      "aria-roledescription": "target box",
      "aria-label": `${words} Arrow keys move it.`,
      style: { touchAction: "none", cursor: "grab" },
      onClick: (e: MouseEvent) => e.stopPropagation(),
      onPointerDown: (e: PointerEvent<SVGGElement>) => {
        const hit = metres(e, part);
        if (!hit) return;
        const [cx, cy] = centre(part);
        drag.current = { part, dx: cx - hit.at[0], dy: cy - hit.at[1] };
        setHeld(tall);
        e.currentTarget.setPointerCapture(e.pointerId);
      },
      onPointerMove: (e: PointerEvent<SVGGElement>) => {
        const now = drag.current;
        const hit = now?.part === part ? metres(e, part) : null;
        if (now && hit) move(part, hit.at[0] + now.dx, hit.at[1] + now.dy);
      },
      onPointerUp: letGo,
      onPointerCancel: letGo,
      onKeyDown: (e: KeyboardEvent) => {
        const step = STEP_M * (e.shiftKey ? 5 : 1);
        const across = right ? -step : step; // left and right as the player sees the court
        const up = part === "wall" ? step : -step; // up the wall, or towards the front wall
        const by: Record<string, [number, number]> = { ArrowLeft: [-across, 0], ArrowRight: [across, 0], ArrowUp: [0, up], ArrowDown: [0, -up] };
        const m = by[e.key];
        if (!m) return;
        e.preventDefault();
        const [cx, cy] = centre(part);
        move(part, cx + m[0], cy + m[1]);
      },
    };
  }

  const font = big ? 21 : 19;
  const thin = big ? 1.5 : 1;
  const W = FLOOR.width_m;
  const across = (up: number, back: number) => line(project(0, up, back), project(W, up, back));
  const service = (side: 0 | 1): [number, number][] => {
    const inner = FLOOR.box_m + FLOOR.line_m / 2; // every line is drawn along its middle
    const [a, b] = side ? [W - inner, W] : [0, inner];
    const [n, m] = [FLOOR.short_line_m, FLOOR.box_end_m - FLOOR.line_m / 2];
    return [project(a, 0, n), project(b, 0, n), project(b, 0, m), project(a, 0, m)];
  };
  const tin = [project(0, WALL.tin_m, 0), project(W, WALL.tin_m, 0), project(W, 0, 0), project(0, 0, 0)] as [number, number][];
  const words = landOnly && f ? `Land it ${depthWords(f)}.` : `Hit the wall ${wallWords(target)}.${f ? ` Land it ${landWords(f)}.` : ""}`;
  const name = (pts: [number, number][], text: string) => {
    // Beside the box, on the court's middle side, so it never runs off the picture.
    const mid = (pts[0][0] + pts[1][0]) / 2;
    const y = (pts[0][1] + pts[2][1]) / 2 + font * 0.36;
    const xs = pts.map((p) => p[0]);
    return (
      <text x={mid > 0 ? Math.min(...xs) - 12 : Math.max(...xs) + 12} y={y} textAnchor={mid > 0 ? "end" : "start"} fill={GHOST_COLOUR}>
        {text}
      </text>
    );
  };
  const drawn = (part: Part, pts: [number, number][], text: string) => (
    <g key={part} {...handle(part, `${text}: ${part === "wall" ? wallWords(target) : f ? landWords(f) : ""}.`)}>
      {live && <path d={ring(pts)} fill="transparent" stroke="transparent" strokeWidth={36} strokeLinejoin="round" />}
      <path
        d={ring(pts)}
        fill={GHOST_COLOUR}
        fillOpacity={counts.includes(part) ? 0.26 : 0}
        stroke={GHOST_COLOUR}
        strokeWidth={big ? 3 : 2}
        vectorEffect="non-scaling-stroke"
        pointerEvents={live ? "all" : undefined}
      />
      {name(pts, text)}
    </g>
  );

  return (
    <svg
      ref={svg}
      viewBox={view(tall ? WALL.out_line_m : LOW_M)}
      className={className}
      role={live ? "group" : "img"}
      aria-label={live ? `The court from behind. ${words} Tap the wall or the floor to move a box.` : `The court from behind. ${words}`}
      onClick={live ? tap : undefined}
      fontFamily="var(--ghost-mono), ui-monospace, monospace"
      fontSize={font}
      letterSpacing="0.12em"
    >
      {/* the side walls' out lines and the court's edges */}
      <g fill="none" stroke="var(--line-strong)" strokeWidth={thin}>
        <path vectorEffect="non-scaling-stroke" d={ring([project(0, 0, 0), project(W, 0, 0), project(W, 0, FLOOR.length_m), project(0, 0, FLOOR.length_m)])} />
        <path vectorEffect="non-scaling-stroke" stroke="var(--line)" d={line(project(0, WALL.out_line_m, 0), project(0, SIDE_OUT_BACK_M, FLOOR.length_m))} />
        <path vectorEffect="non-scaling-stroke" stroke="var(--line)" d={line(project(W, WALL.out_line_m, 0), project(W, SIDE_OUT_BACK_M, FLOOR.length_m))} />
        {/* the floor: the short line, the half-court line, the service boxes */}
        <path vectorEffect="non-scaling-stroke" d={across(0, FLOOR.short_line_m)} />
        <path vectorEffect="non-scaling-stroke" d={line(project(MID, 0, FLOOR.short_line_m), project(MID, 0, FLOOR.length_m))} />
        <path vectorEffect="non-scaling-stroke" d={ring(service(0))} />
        <path vectorEffect="non-scaling-stroke" d={ring(service(1))} />
        {/* the front wall: its edge, the service line, the tin */}
        <path vectorEffect="non-scaling-stroke" d={ring([project(0, WALL.out_line_m, 0), project(W, WALL.out_line_m, 0), project(W, 0, 0), project(0, 0, 0)])} />
        <path vectorEffect="non-scaling-stroke" d={across(WALL.service_line_m, 0)} />
        <path vectorEffect="non-scaling-stroke" d={ring(tin)} fill="var(--line)" />
      </g>
      <g fill="var(--muted-foreground)" aria-hidden>
        <text x={project(right ? 0.12 : W - 0.12, 0, 0)[0]} y={project(0, WALL.service_line_m, 0)[1] - 8} textAnchor={right ? "start" : "end"}>
          SERVICE LINE
        </text>
        <text x={project(right ? 0.12 : W - 0.12, 0, 0)[0]} y={project(0, WALL.tin_m / 2, 0)[1] + font * 0.36} textAnchor={right ? "start" : "end"}>
          TIN
        </text>
      </g>
      {!landOnly && drawn("wall", wallRing, "HIT")}
      {f && drawn("floor", floorRing, "LAND")}
    </svg>
  );
}
