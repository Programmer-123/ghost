"use client";

// One video, looked at on this phone before anybody relies on it: can the body be read, and if not, the one thing to
// change. It reads the clip the way the body check does (app/swing), so it says yes to the same videos. Nothing is
// kept and nothing is sent.

import { useEffect, useMemo } from "react";
import { Tag } from "@/components/ghost/blocks";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { GHOST_COLOUR, YOU_COLOUR } from "../ghost/colours";
import { BONES, DRAWN, bodyOf, type Body } from "../swing/body";
import { METRICS, whyNot, type Hand } from "../swing/measure";
import { frameAt, readClip, type Step } from "../swing/tracker";
import { TROUBLE, type Why } from "../swing/trouble";
import { factsOf, verdictOf, type Verdict } from "./check";
import { lightOf } from "./light";

const DISPLAY = "ghost-swing-display";

export type Checked = { verdict: Verdict; body: Body; frame: Blob };
/** Reads a video and says what's wrong with it. `side` is the fix for one filmed from somewhere else. */
export async function checkClip(file: File, hand: Hand, side: string, onStep: (s: Step) => void): Promise<Checked> {
  let light = 0;
  const clip = await readClip(file, onStep, { onPicture: (picture) => { light += lightOf(picture); } });
  const lost = clip.pictures.filter((p) => !p.body).map((p) => p.t);
  const facts = factsOf({ poses: clip.poses, lost, hits: clip.hits, aspect: clip.aspect, light: light / Math.max(1, clip.pictures.length) }, hand);
  const body = bodyOf(clip.poses, clip.hits, hand, clip.aspect, clip.fps, clip.byHand);
  return { verdict: verdictOf(facts, side), body, frame: await frameAt(file, body.shown?.t ?? clip.hits[0]) };
}

/** Why a video couldn't even be opened, or had no hits in it. */
export const troubleOf = (e: unknown): string => TROUBLE[(e as { why?: Why } | null)?.why ?? "video"] ?? TROUBLE.video;

export function stepWords(s: Step | null): string {
  if (!s) return "Starting";
  if (s.stage === "load") return s.share < 1 ? `Getting the body tracker ready, ${Math.round(s.share * 100)}%` : "Starting the body tracker";
  if (s.stage === "listen") return "Finding each hit by its sound";
  return `Looking at swing ${s.hit} of ${s.of}`;
}

export function Result({ verdict, body, frame }: Checked) {
  const url = useMemo(() => URL.createObjectURL(frame), [frame]);
  useEffect(() => () => URL.revokeObjectURL(url), [url]);
  const { fault, stops, reason, fix } = verdict;
  return (
    <section aria-label="What it found" className="ghost-hud grid grid-cols-[minmax(0,1fr)] gap-8 p-6 sm:p-10 lg:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)] lg:gap-14">
      <div className="flex flex-col items-start gap-6">
        <Tag tone={stops ? "error" : "plain"}>{stops ? "FILM IT AGAIN" : fault ? "PARTLY READABLE" : "GOOD TO USE"}</Tag>
        <h2 className={cn(DISPLAY, "text-[clamp(34px,9.4vw,56px)] leading-[1.04] text-balance")}>{reason}</h2>
        {fix && (
          <p className="text-[19px] leading-snug text-pretty" style={{ color: GHOST_COLOUR }}>
            {fix}
          </p>
        )}
        {!stops && (
          <dl className="flex w-full flex-col">
            {METRICS.map((m) => {
              const s = body.summary.find((x) => x.id === m.id);
              if (!s) return null;
              return (
                <div key={m.id} className="flex flex-col gap-1 border-t py-3 text-[15px] last:border-b">
                  <dt className="flex items-baseline justify-between gap-4">
                    {m.name}
                    <span className={cn(mono.value, "shrink-0 text-(--soft)")}>{s.read} of {s.of} swings</span>
                  </dt>
                  {s.middle === null && <dd className="text-[13.5px] leading-relaxed text-muted-foreground">Can&apos;t be used: {whyNot(m.id, s.why ?? "unseen")}.</dd>}
                </div>
              );
            })}
          </dl>
        )}
      </div>
      <figure className="flex min-w-0 flex-col gap-3">
        <div className="relative border">
          {/* eslint-disable-next-line @next/next/no-img-element -- a frame from a video on this phone */}
          <img src={url} alt={body.shown ? "One of your hits, with the body the tracker found drawn on it" : "One of your hits"} className="block w-full" />
          {body.shown && (
            <svg aria-hidden viewBox={`0 0 ${body.aspect} 1`} preserveAspectRatio="none" className="absolute inset-0 size-full">
              {BONES.map(([a, b]) => {
                const p = body.shown!.points;
                if (p[a].v < DRAWN || p[b].v < DRAWN) return null;
                return <line key={`${a}-${b}`} x1={p[a].x * body.aspect} y1={p[a].y} x2={p[b].x * body.aspect} y2={p[b].y} stroke={YOU_COLOUR} strokeWidth={0.004} strokeLinecap="round" />;
              })}
            </svg>
          )}
        </div>
        <figcaption className="text-[13.5px] leading-relaxed text-(--soft)">What the tracker saw at one hit. If the lines aren&apos;t on you, film it again.</figcaption>
      </figure>
    </section>
  );
}
