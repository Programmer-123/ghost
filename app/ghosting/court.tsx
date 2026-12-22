"use client";

// The court from above, front wall or net at the top, as the player sees it facing that way. Cyan is where to go. With
// `onTap` every position is a button; without it, a picture.

import { cn } from "@/lib/utils";
import { SPORTS, namesOf, type SpotId } from "./courts";
import type { Drill } from "./drill";

const M = 100; // drawing units in a metre
const EDGE = 0.35; // metres round the court

type Props = {
  drill: Pick<Drill, "sport" | "spots" | "order" | "say" | "hand">;
  /** The call that's on now. */
  lit?: SpotId | null;
  onTap?: (id: SpotId) => void;
  className?: string;
};

export function CourtPlan({ drill, lit, onTap, className }: Props) {
  const c = SPORTS[drill.sport];
  const [w, h] = [(c.half + EDGE) * 2, c.length + EDGE * 2];
  const X = (x: number) => (x + c.half + EDGE) * M;
  const Z = (z: number) => (z + EDGE) * M;
  const places = (id: SpotId) => drill.spots.flatMap((s, i) => (s === id ? [i + 1] : []));
  const lined = drill.order === "set" && lit === undefined;
  const at = (id: SpotId) => c.spots.find((s) => s.id === id)!;
  const words = `The court from above. ${lit ? `Go ${namesOf(drill, lit).join(" ")}.` : `Positions: ${drill.spots.map((s) => namesOf(drill, s).join(" ")).join(", ") || "none yet"}.`}`;
  return (
    <div className={cn("relative", className)} style={{ aspectRatio: `${w} / ${h}` }}>
      <svg viewBox={`0 0 ${w * M} ${h * M}`} role={onTap ? undefined : "img"} aria-hidden={onTap ? true : undefined} aria-label={onTap ? undefined : words} className="absolute inset-0 size-full">
        <g fill="none" stroke="var(--line-strong)" strokeWidth={1}>
          {drill.sport === "squash" && <rect vectorEffect="non-scaling-stroke" x={X(-c.half)} y={Z(0)} width={c.half * 2 * M} height={c.length * M} />}
          {c.lines.map((l, i) => (
            <path key={i} vectorEffect="non-scaling-stroke" d={`M${X(l[0])} ${Z(l[1])}L${X(l[2])} ${Z(l[3])}`} />
          ))}
          <path vectorEffect="non-scaling-stroke" stroke="var(--foreground)" strokeWidth={3} d={`M${X(-c.half)} ${Z(0)}L${X(c.half)} ${Z(0)}`} />
        </g>
        <text x={X(0)} y={Z(0) + 46} textAnchor="middle" fill="var(--muted-foreground)" fontFamily="var(--ghost-mono), ui-monospace, monospace" fontSize={30} letterSpacing="0.12em">
          {c.top.toUpperCase()}
        </text>
        {(lit ? [lit] : [...new Set(drill.spots)]).map((id) => (
          <path key={id} vectorEffect="non-scaling-stroke" d={`M${X(c.base.x)} ${Z(c.base.z)}L${X(at(id).x)} ${Z(at(id).z)}`} stroke="var(--ghost)" strokeWidth={lit ? 4 : 1} opacity={lit ? 1 : 0.45} />
        ))}
        <circle cx={X(c.base.x)} cy={Z(c.base.z)} r={16} fill="var(--foreground)" />
        {!onTap && c.spots.map((s) => {
          const used = drill.spots.includes(s.id);
          const hot = lit === s.id;
          return (
            <g key={s.id}>
              <circle cx={X(s.x)} cy={Z(s.z)} r={hot ? 74 : 44} fill={hot ? "var(--ghost)" : "#000"} stroke={used ? "var(--ghost)" : "var(--faint)"} strokeWidth={hot ? 0 : 1.5} vectorEffect="non-scaling-stroke" />
              {lined && used && (
                <text x={X(s.x)} y={Z(s.z) + 13} textAnchor="middle" fill="var(--foreground)" fontFamily="var(--ghost-mono), ui-monospace, monospace" fontSize={36}>
                  {places(s.id).slice(0, 1)}
                </text>
              )}
            </g>
          );
        })}
      </svg>
      {onTap && c.spots.map((s) => {
        const n = places(s.id);
        const [depth, side] = namesOf(drill, s.id);
        return (
          <button
            key={s.id}
            type="button"
            aria-pressed={n.length > 0}
            aria-label={`${depth} ${side}${drill.order === "set" && n.length ? `, number ${n.join(" and ")}` : ""}`}
            onClick={() => onTap(s.id)}
            style={{ left: `${(X(s.x) / (w * M)) * 100}%`, top: `${(Z(s.z) / (h * M)) * 100}%` }}
            className={cn("absolute flex size-16 -translate-1/2 flex-col items-center justify-center rounded-full border bg-black text-center transition-colors", n.length ? "border-(--ghost)! text-(--ghost)" : "border-(--line-strong)! text-(--soft)")}
          >
            <span className="font-mono text-[11px] leading-tight">{depth}</span>
            {drill.order === "set" && n.length > 0 ? <span className="font-mono text-[14px] leading-tight text-foreground">{n.join(",")}</span> : <span className="font-mono text-[10px] leading-tight">{side}</span>}
          </button>
        );
      })}
    </div>
  );
}
