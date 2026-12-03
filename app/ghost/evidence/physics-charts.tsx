"use client";

// The two charts of "Assumed against measured" on /ghost/evidence, as plain SVG like trial-scatter.tsx. They
// draw values results.json holds (physics_check.launch and physics_check.slope) and work nothing out beyond
// where to put a mark. Orange dots are the player's drives. A dot is not a keyboard stop: there are hundreds,
// and every number a chart marks is written out beside it.
//
//   LaunchDots   one dot per drive at its launch angle, stacked where they share a column, with the measured
//                median, its 80% interval and the ASSUMED angle.
//   RollScatter  forearm roll against launch angle, each with its block's mean taken off, with the FITTED
//                line, its 80% band and the ASSUMED line.

import { useEffect, useId, useRef, useState, type RefObject } from "react";
import { YOU_COLOUR } from "../colours";
import { plain, type Interval } from "./physics-check";

function useWidth(): [RefObject<HTMLDivElement | null>, number] {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(560);
  useEffect(() => {
    const box = ref.current;
    if (!box) return;
    const ro = new ResizeObserver(([e]) => setWidth(Math.max(260, Math.round(e.contentRect.width))));
    ro.observe(box);
    return () => ro.disconnect();
  }, []);
  return [ref, width];
}

/** About `n` round ticks covering [lo, hi]. */
function ticks(lo: number, hi: number, n = 5): number[] {
  const raw = (hi - lo) / n || 1;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? 10 * mag;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) out.push(Number(v.toFixed(6)));
  return out;
}

const AXIS_TEXT = "fill-muted-foreground text-[11px] tabular-nums";
const TITLE_TEXT = "fill-foreground text-[12px]";
const MARK_TEXT = "text-[11px] font-semibold";

function Swatch({ kind }: { kind: "dot" | "line" | "dashed" | "band" }) {
  return (
    <svg aria-hidden width="18" height="14" viewBox="0 0 18 14" className="shrink-0">
      {kind === "dot" && <circle cx="9" cy="7" r="4" fill={YOU_COLOUR} />}
      {kind === "line" && <line x1="1" y1="7" x2="17" y2="7" stroke="var(--foreground)" strokeWidth="2" strokeLinecap="round" />}
      {kind === "dashed" && <line x1="1" y1="7" x2="17" y2="7" stroke="var(--muted-foreground)" strokeWidth="2" strokeDasharray="4 3" />}
      {kind === "band" && <rect x="1" y="2" width="16" height="10" rx="2" fill="var(--foreground)" fillOpacity="0.16" />}
    </svg>
  );
}

function Key({ kind, children }: { kind: "dot" | "line" | "dashed" | "band"; children: React.ReactNode }) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <Swatch kind={kind} />
      {children}
    </span>
  );
}

// ---- (a) launch angles ---------------------------------------------------------------------------

const DOT_RADII = [4, 3.5, 3, 2.5, 2, 1.5];
const STACK_MAX = 170;

/** Each value's column and place in its stack, for the biggest dot whose tallest stack still fits. */
function stack(values: number[], lo: number, hi: number, plotW: number) {
  let chosen = { r: 1.5, columns: 1, pitchY: 4, tallest: 1, bins: [values] as number[][] };
  for (const r of DOT_RADII) {
    const pitch = 2 * r + 1;
    const columns = Math.max(1, Math.floor(plotW / pitch));
    const bins: number[][] = Array.from({ length: columns }, () => []);
    for (const v of values) bins[Math.min(columns - 1, Math.max(0, Math.floor(((v - lo) / (hi - lo)) * columns)))].push(v);
    const tallest = Math.max(1, ...bins.map((b) => b.length));
    chosen = { r, columns, pitchY: Math.min(pitch, STACK_MAX / tallest), tallest, bins };
    if (tallest * pitch <= STACK_MAX) break;
  }
  return chosen;
}

export function LaunchDots({
  values,
  assumed,
  median,
  interval,
  measuredLabel,
  summary,
}: {
  /** physics_check.launch.values_deg */
  values: number[];
  assumed: number;
  median: number;
  /** The 80% interval of the median. */
  interval: Interval;
  /** MEASURED, or MOCK when the drives are made up. */
  measuredLabel: string;
  /** The chart in words, for a screen reader. */
  summary: string;
}) {
  const [boxRef, W] = useWidth();
  const m = { l: 14, r: 14, t: 44, b: 44 };
  let lo = Math.min(assumed, interval[0], ...values);
  let hi = Math.max(assumed, interval[1], ...values);
  const pad = (hi - lo || 4) * 0.06;
  lo -= pad;
  hi += pad;
  const tickValues = ticks(lo, hi, W < 420 ? 5 : 10);
  const plotW = W - m.l - m.r;
  const s = stack(values, lo, hi, plotW);
  const plotH = Math.max(90, Math.ceil(s.tallest * s.pitchY) + 8);
  const H = m.t + plotH + m.b;
  const base = m.t + plotH;
  const x = (v: number) => m.l + ((v - lo) / (hi - lo)) * plotW;
  const side = (v: number) => (x(v) < W / 2 ? { anchor: "start" as const, dx: 6 } : { anchor: "end" as const, dx: -6 });
  const a = side(assumed);
  const md = side(median);

  return (
    <figure className="flex flex-col gap-3">
      <figcaption className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-muted-foreground">
        <Key kind="dot">One drive, {measuredLabel}</Key>
        <Key kind="line">Median of the drives</Key>
        <Key kind="band">Its 80% interval</Key>
        <Key kind="dashed">ASSUMED by the hackathon</Key>
      </figcaption>
      <div ref={boxRef} className="w-full">
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} className="block h-auto max-w-full" role="img" aria-label={summary}>
          <rect x={x(interval[0])} y={m.t} width={Math.max(1, x(interval[1]) - x(interval[0]))} height={plotH} fill="var(--foreground)" fillOpacity={0.12} />
          {s.bins.map((bin, i) =>
            bin.map((_, k) => (
              <circle key={`${i}-${k}`} cx={m.l + ((i + 0.5) / s.columns) * plotW} cy={base - (k + 0.5) * s.pitchY} r={s.r} fill={YOU_COLOUR} fillOpacity={0.9} />
            )),
          )}
          <line x1={m.l} x2={W - m.r} y1={base} y2={base} stroke="var(--border)" strokeWidth={1.5} />
          {tickValues.map((t) => (
            <g key={t}>
              <line x1={x(t)} x2={x(t)} y1={base} y2={base + 5} stroke="var(--border)" strokeWidth={1.5} />
              <text x={x(t)} y={base + 18} textAnchor="middle" className={AXIS_TEXT}>
                {plain(t)}°
              </text>
            </g>
          ))}
          <text x={(m.l + W - m.r) / 2} y={H - 6} textAnchor="middle" className={TITLE_TEXT}>
            Launch angle, degrees up from level
          </text>

          {/* the assumed angle, then the measured median: each label on its own row so they never collide */}
          <line x1={x(assumed)} x2={x(assumed)} y1={6} y2={base} stroke="var(--muted-foreground)" strokeWidth={1.5} strokeDasharray="5 4" />
          <text x={x(assumed) + a.dx} y={14} textAnchor={a.anchor} className={`${MARK_TEXT} fill-muted-foreground`}>
            ASSUMED {plain(assumed)}°
          </text>
          <line x1={x(median)} x2={x(median)} y1={22} y2={base} stroke="var(--foreground)" strokeWidth={2} />
          <text x={x(median) + md.dx} y={32} textAnchor={md.anchor} className={`${MARK_TEXT} fill-foreground`}>
            {measuredLabel} median {plain(median)}°
          </text>
        </svg>
      </div>
    </figure>
  );
}

// ---- (b) forearm roll against launch, within blocks ----------------------------------------------

export function RollScatter({
  points,
  slope,
  interval,
  assumed,
  measuredLabel,
  summary,
}: {
  /** physics_check.slope.points: [roll, launch], each with its block's mean taken off. */
  points: Array<[number, number]>;
  slope: number;
  interval: Interval;
  assumed: number;
  /** MEASURED, or MOCK when the drives are made up. */
  measuredLabel: string;
  summary: string;
}) {
  const [boxRef, W] = useWidth();
  const clipId = useId();
  const H = Math.round(Math.min(440, Math.max(290, W * 0.7)));
  const m = { l: 50, r: 14, t: 12, b: 44 };
  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  let x0 = Math.min(0, ...xs);
  let x1 = Math.max(0, ...xs);
  let y0 = Math.min(0, ...ys);
  let y1 = Math.max(0, ...ys);
  const px = (x1 - x0 || 10) * 0.06;
  const py = (y1 - y0 || 10) * 0.06;
  x0 -= px;
  x1 += px;
  y0 -= py;
  y1 += py;
  const xt = ticks(x0, x1, W < 420 ? 4 : 6);
  const yt = ticks(y0, y1, 5);
  const x = (v: number) => m.l + ((v - x0) / (x1 - x0)) * (W - m.l - m.r);
  const y = (v: number) => H - m.b - ((v - y0) / (y1 - y0)) * (H - m.t - m.b);
  const line = (k: number) => ({ x1: x(x0), y1: y(k * x0), x2: x(x1), y2: y(k * x1) });
  const wedge = (edge: number) => `${x(0)},${y(0)} ${x(edge)},${y(interval[0] * edge)} ${x(edge)},${y(interval[1] * edge)}`;

  return (
    <figure className="flex flex-col gap-3">
      <figcaption className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-muted-foreground">
        <Key kind="dot">One drive, {measuredLabel}</Key>
        <Key kind="line">FITTED slope</Key>
        <Key kind="band">Its 80% interval</Key>
        <Key kind="dashed">ASSUMED slope</Key>
      </figcaption>
      <div ref={boxRef} className="w-full">
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} className="block h-auto max-w-full" role="img" aria-label={summary}>
          <defs>
            <clipPath id={clipId}>
              <rect x={m.l} y={m.t} width={W - m.l - m.r} height={H - m.t - m.b} />
            </clipPath>
          </defs>
          {xt.map((t) => (
            <g key={`x${t}`}>
              <line x1={x(t)} x2={x(t)} y1={m.t} y2={H - m.b} stroke="var(--border)" strokeWidth={t === 0 ? 1.5 : 1} />
              <text x={x(t)} y={H - m.b + 16} textAnchor="middle" className={AXIS_TEXT}>
                {plain(t)}
              </text>
            </g>
          ))}
          {yt.map((t) => (
            <g key={`y${t}`}>
              <line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} stroke="var(--border)" strokeWidth={t === 0 ? 1.5 : 1} />
              <text x={m.l - 8} y={y(t) + 4} textAnchor="end" className={AXIS_TEXT}>
                {plain(t)}
              </text>
            </g>
          ))}
          <text x={(m.l + W - m.r) / 2} y={H - 6} textAnchor="middle" className={TITLE_TEXT}>
            Forearm roll, ° from the block&apos;s mean
          </text>
          <text transform={`translate(13 ${(m.t + H - m.b) / 2}) rotate(-90)`} textAnchor="middle" className={TITLE_TEXT}>
            Launch angle, ° from the block&apos;s mean
          </text>

          <g clipPath={`url(#${clipId})`}>
            <polygon points={wedge(x0)} fill="var(--foreground)" fillOpacity={0.14} />
            <polygon points={wedge(x1)} fill="var(--foreground)" fillOpacity={0.14} />
            {points.map((p, i) => (
              <circle key={i} cx={x(p[0])} cy={y(p[1])} r={2.6} fill={YOU_COLOUR} fillOpacity={0.6} />
            ))}
            <line {...line(assumed)} stroke="var(--muted-foreground)" strokeWidth={1.75} strokeDasharray="6 4" />
            <line {...line(slope)} stroke="var(--foreground)" strokeWidth={2.25} strokeLinecap="round" />
          </g>
        </svg>
      </div>
    </figure>
  );
}
