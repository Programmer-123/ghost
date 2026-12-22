"use client";

// Where the phone goes, from above, and what it should see. The picture of the court is the ball counter's own
// (app/film/kit.tsx). The second drawing is a frame with two lines and no figure in it: a drawn player would only teach
// a swing nobody meant to teach.

import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { Ground, type Court } from "../film/kit";
import { phoneSide, spotOf, type About } from "./spots";

type At = [x: number, y: number];
/** Where you and the phone are on the drawing (240 by 288, hitting up the page). */
function placed(a: About): { you: At; phone: At } {
  const right = phoneSide(a) === "right", way = right ? 1 : -1, across = (x: number) => (right ? x : 240 - x);
  if (a.sport === "squash") {
    const y = a.reach === "front" ? 122 : 196;
    return { you: [across(90), y], phone: [across(186), a.reach === "across" ? 130 : y] };
  }
  if (a.sport === "golf") return { you: [120 - 22 * way, 170], phone: [120 + 92 * way, 170] };
  const [x, y] = a.sport === "tennis" ? [120 + 8 * way, 236] : [120, 190];
  return { you: [x, y], phone: [x + (a.reach === "high" ? 84 : 66) * way, y] };
}

const MONO = { fontFamily: "var(--ghost-mono), ui-monospace, monospace" };

export function WherePlan({ about, court, className }: { about: About; court?: Court; className?: string }) {
  const { you, phone } = placed(about), spot = spotOf(about);
  const look = (Math.atan2(you[0] - phone[0], phone[1] - you[1]) * 180) / Math.PI;
  return (
    <svg viewBox="0 0 240 288" role="img" aria-label={`From above. ${spot.where} ${spot.steps} away.`} className={cn("mx-auto block h-auto w-full max-w-[300px]", className)}>
      <Ground sport={about.sport} court={court} />
      <g transform={`translate(${phone[0]} ${phone[1]})`}>
        <path d="M0 0L-26 -62M0 0L26 -62" stroke="var(--foreground)" strokeOpacity={0.35} transform={`rotate(${look})`} />
        <rect x={-9} y={-5} width={18} height={10} fill="var(--foreground)" transform={`rotate(${look})`} />
        <text y={24} textAnchor="middle" fontSize={9.5} letterSpacing="0.12em" fill="var(--foreground)" style={MONO}>
          PHONE
        </text>
      </g>
      <circle cx={you[0]} cy={you[1]} r={6} fill="var(--you)" />
      <text x={you[0]} y={you[1] + 24} textAnchor="middle" fontSize={9.5} letterSpacing="0.12em" fill="var(--you)" style={MONO}>
        YOU
      </text>
    </svg>
  );
}

/** What the phone's screen should show: head and feet inside it, about half its height apart, with room either side. */
export function FrameGuide({ className }: { className?: string }) {
  const line = { stroke: "var(--foreground)", strokeWidth: 1 };
  return (
    <svg viewBox="0 0 320 180" role="img" aria-label="What the phone should see: your head a quarter of the way down, your feet a quarter of the way up, and room for the swing either side." className={cn("block h-auto w-full", className)}>
      <rect x={0.5} y={0.5} width={319} height={179} fill="none" stroke="var(--line-strong)" />
      <g {...line}>
        <path d="M128 42H192M128 138H192" />
        <path d="M160 50V130" strokeOpacity={0.35} strokeDasharray="2 5" />
        <path d="M112 90H24M31 83L24 90L31 97M208 90H296M289 83L296 90L289 97" fill="none" strokeOpacity={0.35} />
      </g>
      <g fontSize={10} letterSpacing="0.12em" fill="var(--foreground)" textAnchor="middle" style={MONO}>
        <text x={160} y={34}>HEAD</text>
        <text x={160} y={154}>FEET</text>
      </g>
      <g fontSize={9} letterSpacing="0.1em" fill="var(--muted-foreground)" textAnchor="middle" style={MONO}>
        <text x={66} y={78}>ROOM TO SWING</text>
        <text x={254} y={78}>ROOM TO SWING</text>
      </g>
    </svg>
  );
}

export const Words = ({ rows }: { rows: readonly (readonly [string, string])[] }) => (
  <dl className="flex flex-col">
    {rows.map(([k, v]) => (
      <div key={k} className="grid grid-cols-[84px_1fr] items-baseline gap-3 border-t py-3 last:border-b">
        <dt className={cn(mono.label, "text-muted-foreground")}>{k}</dt>
        <dd className="text-[15px] leading-relaxed text-pretty">{v}</dd>
      </div>
    ))}
  </dl>
);
