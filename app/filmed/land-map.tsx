"use client";

// Where one player's shots came down on the other side of the net, seen from above, each one where the video had it land.

import { useState } from "react";
import { Segment, Segments } from "@/components/ghost/blocks";
import { mono } from "@/components/ghost/mono";
import { Label } from "../coach/bits";
import { YOU_COLOUR } from "../ghost/colours";
import { COURT, landings, type Film, type Near } from "./film";

const { long, singles: S, net, service: V } = COURT, HALF = long - net;
/** Decimetres, with room round the court for the ones that missed. */
const u = (m: number) => m * 10, SIDE = 1.7, PAST = 3;

type Kind = "ourServe" | "theirShot" | "theirServe" | "ourShot";
export function LandMap({ film, us, names }: { film: Film; us: Near; names: { us: string; them: string } }) {
  const them: Near = us === "near" ? "far" : "near";
  const every: { id: Kind; words: string; at: ReturnType<typeof landings>; ours: boolean; serve: boolean }[] = [
    { id: "ourServe", words: "Their serves", at: landings(film, us, true), ours: true, serve: true },
    { id: "ourShot", words: "Their shots", at: landings(film, us, false), ours: true, serve: false },
    { id: "theirServe", words: `${names.them}'s serves`, at: landings(film, them, true), ours: false, serve: true },
    { id: "theirShot", words: `${names.them}'s shots`, at: landings(film, them, false), ours: false, serve: false },
  ];
  const all = every.map((k) => (k.ours ? { ...k, words: `${names.us}'s ${k.serve ? "serves" : "shots"}` } : k)).filter((k) => k.at.length >= 8);
  const [pick, setPick] = useState<Kind | null>(null);
  const on = all.find((k) => k.id === pick) ?? all[0];
  if (!on) return null;
  const inside = on.at.filter((p) => Math.abs(p.x) <= S + 0.05 && p.y <= HALF + 0.05), short = inside.filter((p) => p.y < V);
  const colour = on.ours ? YOU_COLOUR : "var(--foreground)";
  const w = u((S + SIDE) * 2), h = u(HALF + PAST) + 6, X = (x: number) => u(x + S + SIDE), Y = (y: number) => u(HALF + PAST - y);
  const line = { stroke: "var(--line-strong)", strokeWidth: 0.4, fill: "none" };
  return (
    <section className="flex flex-col gap-5">
      <div className="flex flex-col gap-2">
        <h2 className="text-[21px] leading-tight">Where they landed</h2>
        <p className="max-w-[60ch] text-[16px] leading-relaxed text-pretty text-(--soft)">
          {on.serve ? `${on.at.length} serves seen landing.` : `${on.at.length} shots seen landing. ${short.length} of the ${inside.length} that went in came down short of the service line.`} The ones the camera didn&apos;t see aren&apos;t here.
        </p>
      </div>
      <Segments aria-label="Whose, and which" className="grid! w-full max-w-[420px] grid-cols-2">
        {all.map((k) => <Segment key={k.id} pressed={k.id === on.id} onClick={() => setPick(k.id)}>{k.words}</Segment>)}
      </Segments>
      <svg viewBox={`0 0 ${w} ${h}`} role="img" aria-label={`${on.words}: ${on.at.length} landings on the far half of the court, seen from above.`} className="block h-auto w-full max-w-[420px]">
        <path d={`M${X(-S)} ${Y(0)}V${Y(HALF)}H${X(S)}V${Y(0)}M${X(-S)} ${Y(V)}H${X(S)}M${X(0)} ${Y(0)}V${Y(V)}`} {...line} />
        <path d={`M0 ${Y(0)}H${w}`} stroke="var(--foreground)" strokeWidth={0.7} />
        {on.at.map((p, i) => <circle key={i} cx={Math.min(w - 3, Math.max(3, X(p.x)))} cy={Math.max(3, Y(p.y))} r={1.7} fill={colour} stroke="#000" strokeWidth={0.5} />)}
      </svg>
      <Label className={mono.label}>Measured from the video. The net is at the bottom.</Label>
    </section>
  );
}
