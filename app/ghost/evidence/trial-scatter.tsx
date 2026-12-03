"use client";

// C1's scatter: one dot per trial with a prediction and a retest, the PREDICTED change in miss across and the
// MEASURED change up, both from results.json c1.trials (predicted_gain_cm, measured_gain_cm). The cyan line
// through a dot is that trial's predicted range when the file has one. The diagonal is "measured equals
// predicted". Hover or keyboard focus shows a dot's numbers; the table under the chart has every one too.

import { useEffect, useId, useRef, useState } from "react";
import { cn } from "@/lib/utils";
import { LabelTag } from "../agent-values";
import { GHOST_COLOUR, YOU_COLOUR } from "../colours";
import { look } from "../look";

export type ScatterPoint = {
  trial: string;
  /** "Late contact", ... */
  instruction: string;
  predicted: number;
  measured: number;
  low: number | null;
  high: number | null;
  se: number | null;
  /** The logged fix named the injected fault (filled dot); false or null: hollow. */
  named: boolean | null;
  fix: string | null;
};

/** Signed as written: 14.3 -> "+14.3". */
function signed(v: number): string {
  return v > 0 ? `+${v}` : v < 0 ? `−${Math.abs(v)}` : "0";
}

/** About five round ticks covering [lo, hi]. */
function ticks(lo: number, hi: number): number[] {
  const raw = (hi - lo) / 5;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? 10 * mag;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(Number(v.toFixed(6)));
  return out;
}

function describe(p: ScatterPoint, rangeWords: string): string {
  const range = p.low !== null && p.high !== null ? ` (${rangeWords} ${signed(p.low)} to ${signed(p.high)})` : "";
  const se = p.se !== null ? ` (SE ${p.se})` : "";
  return `${p.trial}, ${p.instruction}: fix ${p.fix ?? "none"}; predicted ${signed(p.predicted)} cm${range}; measured ${signed(p.measured)} cm${se}`;
}

export function TrialScatter({
  points,
  mock,
  rangeWords,
  rangePath,
}: {
  points: ScatterPoint[];
  mock: boolean;
  /** What the cyan line is, e.g. "80% retest range". */
  rangeWords: string | null;
  /** Where the range lives, e.g. "c1.trials[i].retest_gain_low_cm / _high_cm". */
  rangePath: string | null;
}) {
  const boxRef = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(640);
  const [active, setActive] = useState<{ i: number; focus: boolean } | null>(null);
  const readoutId = useId();

  useEffect(() => {
    const box = boxRef.current;
    if (!box) return;
    const ro = new ResizeObserver(([e]) => setWidth(Math.max(280, Math.round(e.contentRect.width))));
    ro.observe(box);
    return () => ro.disconnect();
  }, []);

  const W = width;
  const H = Math.round(Math.min(460, Math.max(280, W * 0.62)));
  const m = { l: 52, r: 16, t: 16, b: 44 };
  const values = points.flatMap((p) => [p.predicted, p.measured, p.low, p.high].filter((v): v is number => v !== null));
  let lo = Math.min(0, ...values);
  let hi = Math.max(0, ...values);
  const pad = (hi - lo || 10) * 0.08;
  lo -= pad;
  hi += pad;
  const tickValues = ticks(lo, hi);
  lo = Math.min(lo, tickValues[0]);
  hi = Math.max(hi, tickValues.at(-1) ?? hi);
  const x = (v: number) => m.l + ((v - lo) / (hi - lo)) * (W - m.l - m.r);
  const y = (v: number) => H - m.b - ((v - lo) / (hi - lo)) * (H - m.t - m.b);
  const shown = active ? points[active.i] : null;
  const rangeText = rangeWords ?? "range";

  return (
    <figure className="flex flex-col gap-3">
      <figcaption className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-muted-foreground">
        <span className="inline-flex items-center gap-1.5">
          <svg aria-hidden width="14" height="14" viewBox="0 0 14 14"><circle cx="7" cy="7" r="5" fill={YOU_COLOUR} /></svg>
          Named the injected fault
        </span>
        <span className="inline-flex items-center gap-1.5">
          <svg aria-hidden width="14" height="14" viewBox="0 0 14 14"><circle cx="7" cy="7" r="4.5" fill="none" stroke={YOU_COLOUR} strokeWidth="2" /></svg>
          Another fix (a miss, or a false alarm when playing normally)
        </span>
        {rangeWords && (
          <span className="inline-flex items-center gap-1.5">
            <svg aria-hidden width="18" height="14" viewBox="0 0 18 14"><line x1="1" y1="7" x2="17" y2="7" stroke={GHOST_COLOUR} strokeWidth="2" strokeLinecap="round" /></svg>
            Predicted {rangeWords}
          </span>
        )}
        <span className="inline-flex items-center gap-1.5">
          <svg aria-hidden width="18" height="14" viewBox="0 0 18 14"><line x1="1" y1="13" x2="17" y2="1" stroke="currentColor" strokeWidth="1" /></svg>
          Measured = predicted
        </span>
        {mock && <LabelTag label="MOCK" />}
      </figcaption>

      <div ref={boxRef} className="relative w-full">
        <svg
          width={W}
          height={H}
          viewBox={`0 0 ${W} ${H}`}
          className="block h-auto max-w-full overflow-visible"
          role="group"
          aria-label={`Predicted against measured change in miss for ${points.length} trials. Each dot can be focused; the table below lists every trial.`}
          onPointerLeave={() => setActive((a) => (a?.focus ? a : null))}
        >
          {/* grid and zero lines */}
          {tickValues.map((t) => (
            <g key={t}>
              <line x1={x(t)} x2={x(t)} y1={m.t} y2={H - m.b} stroke="var(--border)" strokeWidth={t === 0 ? 1.5 : 1} />
              <line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} stroke="var(--border)" strokeWidth={t === 0 ? 1.5 : 1} />
              <text x={x(t)} y={H - m.b + 16} textAnchor="middle" className="fill-muted-foreground text-[11px] tabular-nums">
                {signed(t)}
              </text>
              <text x={m.l - 8} y={y(t) + 4} textAnchor="end" className="fill-muted-foreground text-[11px] tabular-nums">
                {signed(t)}
              </text>
            </g>
          ))}
          <line x1={x(lo)} y1={y(lo)} x2={x(hi)} y2={y(hi)} stroke="var(--muted-foreground)" strokeOpacity={0.55} strokeWidth={1} />
          <text x={(m.l + W - m.r) / 2} y={H - 6} textAnchor="middle" className="fill-foreground text-[12px]">
            PREDICTED change in miss, cm (+ = closer)
          </text>
          <text
            transform={`translate(13 ${(m.t + H - m.b) / 2}) rotate(-90)`}
            textAnchor="middle"
            className="fill-foreground text-[12px]"
          >
            MEASURED change in miss, cm
          </text>

          {/* ranges under the dots */}
          {points.map((p) =>
            p.low !== null && p.high !== null ? (
              <line
                key={`r-${p.trial}`}
                x1={x(p.low)}
                x2={x(p.high)}
                y1={y(p.measured)}
                y2={y(p.measured)}
                stroke={GHOST_COLOUR}
                strokeOpacity={shown && shown.trial !== p.trial ? 0.3 : 0.7}
                strokeWidth={2}
                strokeLinecap="round"
              />
            ) : null,
          )}
          {points.map((p, i) => {
            const isActive = shown?.trial === p.trial;
            return (
              <g key={p.trial}>
                <circle
                  cx={x(p.predicted)}
                  cy={y(p.measured)}
                  r={p.named ? 5.5 : 4.5}
                  fill={p.named ? YOU_COLOUR : "var(--panel)"}
                  stroke={p.named ? "var(--panel)" : YOU_COLOUR}
                  strokeWidth={2}
                  opacity={shown && !isActive ? 0.5 : 1}
                />
                {isActive && (
                  <circle
                    cx={x(p.predicted)}
                    cy={y(p.measured)}
                    r={10}
                    fill="none"
                    stroke={active?.focus ? "var(--ring)" : "var(--foreground)"}
                    strokeWidth={2}
                  />
                )}
                {/* the hit target: bigger than the mark, and the keyboard stop */}
                <circle
                  cx={x(p.predicted)}
                  cy={y(p.measured)}
                  r={12}
                  fill="transparent"
                  tabIndex={0}
                  role="img"
                  aria-label={describe(p, rangeText)}
                  aria-describedby={readoutId}
                  className="cursor-pointer"
                  // the drawn ring below is the focus indicator; the box outline the page gives [tabindex] would sit on top of it
                  style={{ outline: "none" }}
                  onPointerEnter={() => setActive((a) => (a?.focus ? a : { i, focus: false }))}
                  onFocus={() => setActive({ i, focus: true })}
                  onBlur={() => setActive(null)}
                />
              </g>
            );
          })}
        </svg>
      </div>

      <p id={readoutId} aria-live="polite" className={cn("min-h-10 rounded-xl border bg-(--media) px-3 py-2 text-xs leading-relaxed", !shown && "text-muted-foreground")}>
        {shown ? (
          <>
            <span className="font-semibold text-foreground">{shown.trial}</span> · {shown.instruction} · fix{" "}
            <code className="font-mono">{shown.fix ?? "none"}</code> · predicted{" "}
            <span className={cn(look.value, "font-semibold")}>{signed(shown.predicted)} cm</span>
            {shown.low !== null && shown.high !== null && (
              <> ({rangeText} {signed(shown.low)} to {signed(shown.high)})</>
            )}{" "}
            <LabelTag label={mock ? "MOCK" : "PREDICTED"} /> · measured{" "}
            <span className={cn(look.value, "font-semibold")}>{signed(shown.measured)} cm</span>
            {shown.se !== null && <> (SE {shown.se})</>} <LabelTag label={mock ? "MOCK" : "MEASURED"} />
          </>
        ) : (
          <>Hover or tab to a dot for its numbers. Every trial is also in the table below.</>
        )}
      </p>
      <p className="font-mono text-[11px] leading-4 break-all text-muted-foreground">
        c1.trials[i].predicted_gain_cm, c1.trials[i].measured_gain_cm{rangePath ? `, ${rangePath}` : ""}
      </p>
    </figure>
  );
}
