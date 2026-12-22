"use client";

// Where a coach (or a player on their own) sets the drill: start from one, tap the positions, set the pace, the calls and
// the rest, and send it. Every number stays inside the limits in drill.ts, whichever is changed.

import { useId } from "react";
import { Minus, Plus, Undo2 } from "lucide-react";
import { Segment, Segments, Summary, Tag } from "@/components/ghost/blocks";
import { Button, Input } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { DISPLAY, LinkButton, SendBox } from "../coach/bits";
import { FIELD, Field, Part } from "../coach/fix-fields";
import { linkUrl } from "../front/pages";
import { useBase } from "../front/share";
import { CourtPlan } from "./court";
import { SPORTS, knowsRallies, namesOf, type SpotId, type Sport } from "./courts";
import { FAST, LIMITS, PACE_STEP, REST_STEP, encodeDrill, fit, leastRest, lengthOf, mostCalls, mostSets, ready, speedOf, workOf, type Drill } from "./drill";
import { PRESETS, drillFrom } from "./presets";
import { drillMessage, minutes, secs } from "./words";

/** Metres a second, elite men on average: README.md. */
const PRO_RALLY_SPEED = 1.4;

export function SetUp({ drill: d, onDrill }: { drill: Drill; onDrill: (d: Drill) => void }) {
  const base = useBase();
  const ids = { name: useId(), cue: useId(), from: useId() };
  const court = SPORTS[d.sport];
  const set = (patch: Partial<Drill>) => onDrill(fit({ ...d, ...patch }));
  // Called at random, a tap puts a position in or takes it out. In an order, each tap adds the next one.
  const tap = (id: SpotId) => {
    if (d.order === "set") return d.spots.length < LIMITS.order && set({ spots: [...d.spots, id] });
    set({ spots: d.spots.includes(id) ? d.spots.filter((s) => s !== id) : [...d.spots, id] });
  };
  const used = court.spots.filter((s) => d.spots.includes(s.id));
  const ok = ready(d);
  const code = encodeDrill(d);
  const tooFast = d.sport === "squash" && speedOf(d) > PRO_RALLY_SPEED;
  return (
    <div className="mx-auto grid w-full max-w-[1240px] flex-1 grid-cols-[minmax(0,1fr)] content-start gap-10 px-(--ghost-gutter) pt-6 pb-16 lg:grid-cols-2 lg:gap-x-20">
      <div className="flex min-w-0 flex-col gap-9">
        <div className="flex flex-col gap-4">
          <Tag className="self-start">NEW · BEING TESTED</Tag>
          <h1 className={cn(DISPLAY, "text-[clamp(40px,11vw,64px)] leading-none text-balance")}>Movement, called out loud.</h1>
          <p className="max-w-[34em] text-[16px] leading-relaxed text-pretty text-(--soft)">Set a {court.what} drill and send it. Their phone calls each position, and they move there and back with no ball. It keeps the time and the rest.</p>
        </div>
        <Part title="Start from one">
          <Segments aria-label="Sport" className="[&>*]:flex-1">
            {(Object.keys(SPORTS) as Sport[]).map((s) => (
              <Segment key={s} pressed={d.sport === s} onClick={() => s !== d.sport && onDrill(fit(drillFrom(s, PRESETS[s].find((p) => p.id === "called")!, d)))}>
                {SPORTS[s].label}
              </Segment>
            ))}
          </Segments>
          <div role="group" aria-label="Drills to start from" className="flex flex-col">
            {PRESETS[d.sport].map((p) => {
              const on = encodeDrill(drillFrom(d.sport, p, d)) === code;
              return (
                <button key={p.id} type="button" aria-pressed={on} onClick={() => onDrill(fit(drillFrom(d.sport, p, d)))} className="flex min-h-[60px] items-center justify-between gap-4 border-t py-3 text-left last:border-b hover:bg-(--accent)">
                  <span className="flex min-w-0 flex-col gap-0.5">
                    <span className={cn("text-[16.5px]", on && "text-(--ghost)")}>{p.name}</span>
                    <span className="text-[14px] text-(--soft)">{p.about}</span>
                  </span>
                  <span className={cn(mono.value, "shrink-0 text-[13px] text-(--soft)")}>{p.sets} × {p.calls}, {secs(p.pace)}</span>
                </button>
              );
            })}
          </div>
        </Part>
        <Part title="Where they go">
          <Segments aria-label="Order" className="[&>*]:min-w-0! [&>*]:flex-1 [&>*]:px-2!">
            <Segment pressed={d.order === "called"} onClick={() => set({ order: "called" })}>Random</Segment>
            {knowsRallies(d.sport) && <Segment pressed={d.order === "rally"} onClick={() => set({ order: "rally" })}>Rally</Segment>}
            <Segment pressed={d.order === "set"} onClick={() => set({ order: "set" })}>In order</Segment>
          </Segments>
          <CourtPlan drill={d} onTap={tap} className="mx-auto w-full max-w-[340px]" />
          <div className="flex min-h-11 flex-wrap items-center justify-between gap-x-4">
            <p className="text-[14px] leading-relaxed text-(--soft)">{d.order === "set" ? "Tap them in the order you want. The order repeats." : d.order === "rally" ? "Called at random, mostly to the back, as in professional men's matches." : "Tap a position to add it or take it out."}</p>
            {d.order === "set" && (
              <Button variant="ghost" disabled={!d.spots.length} onClick={() => set({ spots: d.spots.slice(0, -1) })} className="px-0!">
                <Undo2 aria-hidden /> Undo
              </Button>
            )}
          </div>
          {!ok && <p role="alert" className="text-[14px] text-destructive">Pick at least two positions.</p>}
          <Segments aria-label="What the phone says" className="[&>*]:min-w-0! [&>*]:flex-1 [&>*]:px-2!">
            <Segment pressed={d.say === "sides"} onClick={() => set({ say: "sides" })}>Left, right</Segment>
            <Segment pressed={d.say === "strokes"} onClick={() => set({ say: "strokes" })} className="whitespace-normal!">Forehand, backhand</Segment>
          </Segments>
          {d.say === "strokes" && (
            <Segments aria-label="Which hand they play with" className="[&>*]:flex-1">
              {(["right", "left"] as const).map((h) => (
                <Segment key={h} pressed={d.hand === h} onClick={() => set({ hand: h })}>{h}-handed</Segment>
              ))}
            </Segments>
          )}
          {used.length > 0 && (
            <details open={Object.keys(d.shots).length > 0 || undefined}>
              <Summary>Name a shot for each</Summary>
              <div className="grid grid-cols-[minmax(0,1fr)] gap-3 pt-2 min-[380px]:grid-cols-2">
                {used.map((s) => (
                  <Field key={s.id} id={`${ids.name}-${s.id}`} label={namesOf(d, s.id).join(" ")}>
                    <Input id={`${ids.name}-${s.id}`} value={d.shots[s.id] ?? ""} maxLength={LIMITS.shot} autoComplete="off" placeholder={s.depth === "back" || s.depth === "deep" ? "drive" : s.depth === "middle" ? "volley" : "drop"} className={cn("ghost-field", FIELD)} onChange={(e) => set({ shots: { ...d.shots, [s.id]: e.target.value } })} />
                  </Field>
                ))}
              </div>
            </details>
          )}
        </Part>
      </div>
      <div className="flex min-w-0 flex-col gap-9">
        <Part title="How fast, how long">
          <div className="flex flex-col">
            <Step label="A call every" value={d.pace} words={secs(d.pace)} by={PACE_STEP} min={LIMITS.pace[0]} max={LIMITS.pace[1]} on={(pace) => set({ pace })} />
            <Step label="Calls in a set" value={d.calls} by={1} min={LIMITS.calls[0]} max={mostCalls(d.pace)} on={(calls) => set({ calls })} />
            <Step label="Sets" value={d.sets} by={1} min={LIMITS.sets[0]} max={mostSets(d)} on={(sets) => set({ sets })} />
            <Step label="Rest between" value={d.rest} words={secs(d.rest)} by={REST_STEP} min={leastRest(d)} max={LIMITS.rest[1]} on={(rest) => set({ rest })} />
          </div>
          <p role="status" className="text-[15.5px] leading-relaxed">
            {minutes(workOf(d))} of moving in each set. About {minutes(lengthOf(d))} in all.
          </p>
          <p className="text-[14px] leading-relaxed text-pretty text-(--soft)">
            There and back in that time, balanced. If they can&apos;t stay balanced, it&apos;s too fast. New to it: about two seconds slower. Under 12: three seconds slower, and three sets at most.{d.pace < FAST && " This fast, sets stay under a minute and the rest is at least as long as the work."}
          </p>
          {tooFast && <p className="text-[14px] leading-relaxed text-pretty text-foreground">That&apos;s quicker than professional men move on average in a rally.</p>}
        </Part>
        <Part title="Your words">
          <Field id={ids.cue} label="One thing to think about (optional)">
            <Input id={ids.cue} value={d.cue} maxLength={LIMITS.cue} autoComplete="off" placeholder="One short cue" className={cn("ghost-field", FIELD)} onChange={(e) => set({ cue: e.target.value })} />
          </Field>
          <Field id={ids.name} label="Name of the drill">
            <Input id={ids.name} value={d.name} maxLength={LIMITS.name} autoComplete="off" className={cn("ghost-field", FIELD)} onChange={(e) => set({ name: e.target.value })} />
          </Field>
          <Field id={ids.from} label="Your name, as they know you (optional)">
            <Input id={ids.from} value={d.from} maxLength={LIMITS.from} autoComplete="name" className={cn("ghost-field", FIELD)} onChange={(e) => set({ from: e.target.value })} />
          </Field>
        </Part>
        {ok && (
          <Part title="Send it, or do it yourself">
            <SendBox text={drillMessage(d, linkUrl("drill", code, base))} label="Send the drill" />
            <LinkButton variant="outline" href={`#drill=${code}`} className="h-14">Open it on this phone</LinkButton>
          </Part>
        )}
      </div>
    </div>
  );
}

function Step({ label, value, words, by, min, max, on }: { label: string; value: number; words?: string; by: number; min: number; max: number; on: (v: number) => void }) {
  const id = useId();
  return (
    <div role="group" aria-labelledby={id} className="flex items-center justify-between gap-3 border-t py-2 last:border-b">
      <span id={id} className="text-[15.5px]">{label}</span>
      <span className="flex items-center gap-1">
        <Button variant="outline" aria-label={`${label}: less`} disabled={value <= min} onClick={() => on(value - by)} className="size-12! px-0!"><Minus aria-hidden /></Button>
        <span aria-live="polite" className={cn(DISPLAY, "w-[78px] text-center text-[26px] leading-none")}>{words ?? value}</span>
        <Button variant="outline" aria-label={`${label}: more`} disabled={value >= max} onClick={() => on(value + by)} className="size-12! px-0!"><Plus aria-hidden /></Button>
      </span>
    </div>
  );
}
