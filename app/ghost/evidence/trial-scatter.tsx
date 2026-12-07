"use client";

// C1's scatter: one mark per trial with a prediction and a retest, the PREDICTED change in miss across and the
// MEASURED change up, both from results.json c1.trials (predicted_gain_cm, measured_gain_cm). The cyan line
// through a mark is that trial's predicted range when the file has one. The diagonal is "measured equals
// predicted". Hover or keyboard focus shows a mark's numbers; the table under the chart has every one too.
// Drawn as an instrument plot: hairline axes, a faint grid, mono ticks, crosses and hollow rings, thin lines.

import { useEffect, useId, useRef, useState } from "react";
import { HonestyTag } from "@/components/ghost/blocks";
import { cn } from "@/lib/utils";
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
  /** The logged fix named the injected fault (a cross); false or null: a hollow ring. */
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

const MONO = { fontFamily: "var(--ghost-mono), ui-monospace, monospace" } as const;

/** A trial's mark: a cross when the logged fix named the injected fault, else a hollow ring. */
function Mark({ cx, cy, named, opacity = 1 }: { cx: number; cy: number; named: boolean; opacity?: number }) {
  return named ? (
    <g stroke={YOU_COLOUR} strokeWidth={1.5} opacity={opacity}>
      <line x1={cx - 4.5} y1={cy - 4.5} x2={cx + 4.5} y2={cy + 4.5} />
      <line x1={cx - 4.5} y1={cy + 4.5} x2={cx + 4.5} y2={cy - 4.5} />
    </g>
  ) : (
    <circle cx={cx} cy={cy} r={4} fill="var(--panel)" stroke={YOU_COLOUR} strokeWidth={1.25} opacity={opacity} />
  );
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
  const H = Math.round(Math.min(480, Math.max(280, W * 0.5)));
  const m = { l: 54, r: 16, t: 16, b: 48 };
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
    <figure className="flex flex-col gap-4">
      <figcaption className="flex flex-wrap items-center gap-x-6 gap-y-2 text-[12.5px] text-muted-foreground">
        <span className="inline-flex items-center gap-2">
          <svg aria-hidden width="14" height="14" viewBox="0 0 14 14">
            <g stroke={YOU_COLOUR} strokeWidth="1.5">
              <line x1="2.5" y1="2.5" x2="11.5" y2="11.5" />
              <line x1="2.5" y1="11.5" x2="11.5" y2="2.5" />
            </g>
          </svg>
          Named the injected fault
        </span>
        <span className="inline-flex items-center gap-2">
          <svg aria-hidden width="14" height="14" viewBox="0 0 14 14"><circle cx="7" cy="7" r="4" fill="none" stroke={YOU_COLOUR} strokeWidth="1.25" /></svg>
          Another fix (a miss, or a false alarm when playing normally)
        </span>
        {rangeWords && (
          <span className="inline-flex items-center gap-2">
            <svg aria-hidden width="18" height="14" viewBox="0 0 18 14">
              <g stroke={GHOST_COLOUR} strokeWidth="1">
                <line x1="1" y1="7" x2="17" y2="7" />
                <line x1="1" y1="4.5" x2="1" y2="9.5" />
                <line x1="17" y1="4.5" x2="17" y2="9.5" />
              </g>
            </svg>
            Predicted {rangeWords}
          </span>
        )}
        <span className="inline-flex items-center gap-2">
          <svg aria-hidden width="18" height="14" viewBox="0 0 18 14"><line x1="1" y1="13" x2="17" y2="1" stroke="currentColor" strokeWidth="1" strokeDasharray="3 2" /></svg>
          Measured = predicted
        </span>
        {mock && <HonestyTag label="MOCK" />}
      </figcaption>

      <div ref={boxRef} className="relative w-full border-y py-3">
        <svg
          width={W}
          height={H}
          viewBox={`0 0 ${W} ${H}`}
          className="block h-auto max-w-full overflow-visible"
          role="group"
          aria-label={`Predicted against measured change in miss for ${points.length} trials. Each mark can be focused; the table below lists every trial.`}
          onPointerLeave={() => setActive((a) => (a?.focus ? a : null))}
        >
          {/* a faint grid, the zero lines a little stronger, mono ticks */}
          {tickValues.map((t) => (
            <g key={t}>
              <line x1={x(t)} x2={x(t)} y1={m.t} y2={H - m.b} stroke={t === 0 ? "var(--line-strong)" : "var(--line)"} strokeOpacity={t === 0 ? 1 : 0.55} strokeWidth={1} />
              <line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} stroke={t === 0 ? "var(--line-strong)" : "var(--line)"} strokeOpacity={t === 0 ? 1 : 0.55} strokeWidth={1} />
              <text x={x(t)} y={H - m.b + 17} textAnchor="middle" className="fill-muted-foreground text-[10.5px] tabular-nums" style={MONO}>
                {signed(t)}
              </text>
              <text x={m.l - 10} y={y(t) + 3.5} textAnchor="end" className="fill-muted-foreground text-[10.5px] tabular-nums" style={MONO}>
                {signed(t)}
              </text>
            </g>
          ))}
          {/* the frame: hairline axes on the left and bottom */}
          <line x1={m.l} x2={W - m.r} y1={H - m.b} y2={H - m.b} stroke="var(--line-strong)" strokeWidth={1} />
          <line x1={m.l} x2={m.l} y1={m.t} y2={H - m.b} stroke="var(--line-strong)" strokeWidth={1} />
          <line x1={x(lo)} y1={y(lo)} x2={x(hi)} y2={y(hi)} stroke="var(--muted-foreground)" strokeOpacity={0.7} strokeWidth={1} strokeDasharray="4 4" />
          <text x={(m.l + W - m.r) / 2} y={H - 8} textAnchor="middle" className="fill-foreground text-[11px]" style={{ ...MONO, letterSpacing: "0.04em" }}>
            PREDICTED change in miss, cm (+ = closer)
          </text>
          <text
            transform={`translate(13 ${(m.t + H - m.b) / 2}) rotate(-90)`}
            textAnchor="middle"
            className="fill-foreground text-[11px]"
            style={{ ...MONO, letterSpacing: "0.04em" }}
          >
            MEASURED change in miss, cm
          </text>

          {/* ranges under the marks: a thin cyan line with end ticks */}
          {points.map((p) =>
            p.low !== null && p.high !== null ? (
              <g key={`r-${p.trial}`} stroke={GHOST_COLOUR} strokeOpacity={shown && shown.trial !== p.trial ? 0.25 : 0.75} strokeWidth={1}>
                <line x1={x(p.low)} x2={x(p.high)} y1={y(p.measured)} y2={y(p.measured)} />
                <line x1={x(p.low)} x2={x(p.low)} y1={y(p.measured) - 3} y2={y(p.measured) + 3} />
                <line x1={x(p.high)} x2={x(p.high)} y1={y(p.measured) - 3} y2={y(p.measured) + 3} />
              </g>
            ) : null,
          )}
          {points.map((p, i) => {
            const isActive = shown?.trial === p.trial;
            return (
              <g key={p.trial}>
                <Mark cx={x(p.predicted)} cy={y(p.measured)} named={p.named === true} opacity={shown && !isActive ? 0.45 : 1} />
                {isActive && (
                  <rect
                    x={x(p.predicted) - 10}
                    y={y(p.measured) - 10}
                    width={20}
                    height={20}
                    fill="none"
                    stroke={active?.focus ? "var(--ring)" : "var(--foreground)"}
                    strokeWidth={1}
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
                  // the drawn square above is the focus indicator; the box outline the page gives [tabindex] would sit on top of it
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

      <p id={readoutId} aria-live="polite" className={cn("min-h-10 border-l border-(--line-strong) py-1 pl-4 text-xs leading-relaxed", shown ? "text-(--soft)" : "text-muted-foreground")}>
        {shown ? (
          <>
            <span className="font-mono text-foreground">{shown.trial}</span> · {shown.instruction} · fix{" "}
            <code className="font-mono text-foreground">{shown.fix ?? "none"}</code> · predicted{" "}
            <span className={cn(look.value, "text-foreground")}>{signed(shown.predicted)} cm</span>
            {shown.low !== null && shown.high !== null && (
              <> ({rangeText} {signed(shown.low)} to {signed(shown.high)})</>
            )}{" "}
            <HonestyTag label={mock ? "MOCK" : "PREDICTED"} /> · measured{" "}
            <span className={cn(look.value, "text-foreground")}>{signed(shown.measured)} cm</span>
            {shown.se !== null && <> (SE {shown.se})</>} <HonestyTag label={mock ? "MOCK" : "MEASURED"} />
          </>
        ) : (
          <>Hover or tab to a mark for its numbers. Every trial is also in the table below.</>
        )}
      </p>
      <p className="font-mono text-[10.5px] leading-4 break-all text-muted-foreground">
        c1.trials[i].predicted_gain_cm, c1.trials[i].measured_gain_cm{rangePath ? `, ${rangePath}` : ""}
      </p>
    </figure>
  );
}
