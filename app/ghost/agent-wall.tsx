// The front wall as the agent's show tool sends it: the target, this hit and the rest of its
// block where they struck (orange, what the player did), the PREDICTED point with the fix
// (cyan, the ghost), and with the reference tools on, the reference player's clean hits (violet,
// REFERENCE · MEASURED). Positions come from the tool result as distances from the forehand side
// wall; this file only draws them. Lines: tin top, service line, out line (standard court).

import { GHOST_COLOUR, REFERENCE_COLOUR, YOU_COLOUR } from "./colours";
import type { ShowDisplay } from "./agent-events";

const SCALE = 100; // svg units per metre
const PAD = { left: 28, right: 28, top: 22, bottom: 30 };

type Wall = NonNullable<ShowDisplay["wall"]>;

function fmt(v: number): string {
  return v.toLocaleString("en-GB", { maximumFractionDigits: 2 });
}

export function AgentWall({ display }: { display: ShowDisplay }) {
  const wall = display.wall;
  if (!wall) return null;
  const width = wall.width_m * SCALE;
  const height = wall.out_line_m * SCALE;
  const right = display.hand === "right";
  // The player faces the front wall: for a right-hander the forehand wall is on the right.
  const sx = (fromForehand: number) => PAD.left + (right ? wall.width_m - fromForehand : fromForehand) * SCALE;
  const sy = (h: number) => PAD.top + height - h * SCALE;
  const dataLabel = wall.this_hit.label;
  const hit = wall.this_hit.wall_x_m !== null && wall.this_hit.wall_y_m !== null ? wall.this_hit : null;
  const pred = wall.predicted;
  const reference = wall.reference && wall.reference.points.length > 0 ? wall.reference : null;

  return (
    <figure className="flex flex-col gap-3">
      <svg
        viewBox={`0 0 ${width + PAD.left + PAD.right} ${height + PAD.top + PAD.bottom}`}
        className="w-full"
        role="img"
        aria-label={describe(wall, display, hit)}
      >
        <rect x={PAD.left} y={PAD.top} width={width} height={height} rx={4} className="fill-(--media) stroke-border" strokeWidth={2} />
        {/* Tin, service line, out line */}
        <rect x={PAD.left} y={sy(wall.tin_m)} width={width} height={wall.tin_m * SCALE} className="fill-muted" opacity={0.8} />
        <line x1={PAD.left} x2={PAD.left + width} y1={sy(wall.service_line_m)} y2={sy(wall.service_line_m)} className="stroke-muted-foreground" strokeWidth={2} strokeDasharray="10 8" opacity={0.6} />
        <text x={PAD.left + 8} y={sy(wall.tin_m) + 22} className="fill-muted-foreground text-[15px]">tin</text>
        <text x={PAD.left + 8} y={sy(wall.service_line_m) - 8} className="fill-muted-foreground text-[15px]">service line</text>
        <text x={PAD.left + 8} y={PAD.top + 20} className="fill-muted-foreground text-[15px]">out line</text>
        <text x={right ? PAD.left + width : PAD.left} y={PAD.top + height + 22} textAnchor={right ? "end" : "start"} className="fill-muted-foreground text-[15px]">
          forehand wall
        </text>

        {/* Target */}
        <g className="stroke-foreground" strokeWidth={3} strokeLinecap="round">
          <line x1={sx(wall.target.wall_x_m) - 11} x2={sx(wall.target.wall_x_m) + 11} y1={sy(wall.target.wall_y_m) - 11} y2={sy(wall.target.wall_y_m) + 11} />
          <line x1={sx(wall.target.wall_x_m) - 11} x2={sx(wall.target.wall_x_m) + 11} y1={sy(wall.target.wall_y_m) + 11} y2={sy(wall.target.wall_y_m) - 11} />
        </g>

        {/* The reference player's clean hits, under the player's own */}
        {reference?.points.map((p) => (
          <circle key={`ref-${p.hit_id}`} cx={sx(p.wall_x_m)} cy={sy(p.wall_y_m)} r={5} fill={REFERENCE_COLOUR} opacity={0.6} />
        ))}

        {/* The rest of the block, then this hit */}
        {wall.same_block.map((p) =>
          p.wall_x_m !== null && p.wall_y_m !== null ? (
            <circle key={p.hit_id} cx={sx(p.wall_x_m)} cy={sy(p.wall_y_m)} r={6} fill={YOU_COLOUR} opacity={0.35} />
          ) : null,
        )}
        {hit && pred && (
          <line
            x1={sx(hit.wall_x_m as number)}
            y1={sy(hit.wall_y_m as number)}
            x2={sx(pred.wall_x_m)}
            y2={sy(pred.wall_y_m)}
            stroke={GHOST_COLOUR}
            strokeWidth={2.5}
            strokeDasharray="6 6"
            opacity={0.8}
          />
        )}
        {hit && (
          <circle cx={sx(hit.wall_x_m as number)} cy={sy(hit.wall_y_m as number)} r={10} fill={YOU_COLOUR} stroke="var(--media)" strokeWidth={3} />
        )}
        {pred && (
          <g>
            {pred.range_wall_x_m.length === 2 && (
              <line
                x1={sx(pred.range_wall_x_m[0])}
                x2={sx(pred.range_wall_x_m[1])}
                y1={sy(pred.wall_y_m)}
                y2={sy(pred.wall_y_m)}
                stroke={GHOST_COLOUR}
                strokeWidth={6}
                strokeLinecap="round"
                opacity={0.35}
              />
            )}
            <circle cx={sx(pred.wall_x_m)} cy={sy(pred.wall_y_m)} r={10} fill="none" stroke={GHOST_COLOUR} strokeWidth={4} />
          </g>
        )}
      </svg>
      <figcaption className="flex flex-wrap gap-x-4 gap-y-1.5 text-xs text-muted-foreground">
        <Key colour={YOU_COLOUR} text={`This hit (${dataLabel})`} />
        <Key colour={YOU_COLOUR} faded text="Rest of the block" />
        {reference && (
          <Key
            colour={REFERENCE_COLOUR}
            text={`${reference.shown_as}${reference.player_id ? `: ${reference.player_id}'s clean hits` : ": clean hits"}`}
          />
        )}
        {pred && <Key colour={GHOST_COLOUR} ring text="With the fix (PREDICTED), bar = range" />}
        <span className="inline-flex items-center gap-1.5">
          <span aria-hidden className="text-sm leading-none text-foreground">×</span> Target ({wall.target.label})
        </span>
      </figcaption>
    </figure>
  );
}

function Key({ colour, text, faded, ring }: { colour: string; text: string; faded?: boolean; ring?: boolean }) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <span
        aria-hidden
        className="inline-block size-2.5 rounded-full"
        style={ring ? { boxShadow: `inset 0 0 0 2px ${colour}` } : { background: colour, opacity: faded ? 0.4 : 1 }}
      />
      {text}
    </span>
  );
}

function describe(wall: Wall, display: ShowDisplay, hit: Wall["this_hit"] | null): string {
  const parts = [`Front wall for hit ${display.hit_id}.`];
  if (hit) parts.push(`This hit struck ${fmt(hit.wall_x_m as number)} m from the forehand wall at ${fmt(hit.wall_y_m as number)} m high (${hit.label}).`);
  if (wall.predicted) parts.push(`With the fix it is predicted at ${fmt(wall.predicted.wall_x_m)} m from the forehand wall, ${fmt(wall.predicted.wall_y_m)} m high (PREDICTED).`);
  if (wall.reference && wall.reference.points.length > 0) {
    parts.push(`${wall.reference.points.length} of the reference player's clean hits are shown in violet (${wall.reference.shown_as}).`);
  }
  parts.push(`Target ${fmt(wall.target.wall_x_m)} m from the forehand wall at ${fmt(wall.target.wall_y_m)} m.`);
  return parts.join(" ");
}
