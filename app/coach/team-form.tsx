"use client";

// Setting a whole team up at once: its name, the shot everyone counts, and whether there is a fix to work on.
// Saving makes the one link the captain sends. Changing it later keeps the team and everyone's counts.

import { useId, useState, type FormEvent } from "react";
import { Segment, Segments } from "@/components/ghost/blocks";
import { Button, Input } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { DISPLAY, LinkButton } from "./bits";
import { FIELD, Field, FixFields, Part, needWords } from "./fix-fields";
import { Back } from "./menu";
import { GAPS, LIMITS, START_GAP, applied, clean, clock, newId, type Plan, type Team } from "./plan";
import { ShotFields, aimOf, shotDraftOf, shotGap, type ShotDraft } from "./shot-fields";

/** What the players are asked for besides their count, and what each choice means for the captain. */
const ASKS = {
  count: ["Just count", "They count now, and again at the re-test. Nothing for you to answer."],
  fix: ["One fix", "Everyone works on the same thing in between."],
  video: ["Their videos", "Each player sends you a video with their first count, and you answer them one at a time."],
} as const;
type Ask = keyof typeof ASKS;

type Draft = { ask: Ask } & ShotDraft & Pick<Plan, "fix" | "cue" | "drill" | "gap" | "coach"> & { name: string };

const draftOf = (from: Team | undefined, coach: string): Draft => ({ ask: from?.cue ? "fix" : from && !from.noVideo ? "video" : "count", ...shotDraftOf(from), name: from?.team.name ?? "", fix: from?.fix ?? null, cue: from?.cue ?? "", drill: from?.drill ?? "", gap: from?.gap ?? START_GAP, coach: from?.coach || coach });

function teamFrom(d: Draft, id: string): Team {
  const aim = aimOf(d);
  const fix = d.ask === "fix";
  return {
    id, team: { id, name: clean(d.name, LIMITS.team) }, made: clock(), coach: clean(d.coach, LIMITS.coach), player: "", hand: "right", aim, fix: fix && aim.on === "court" ? d.fix : null, cue: fix ? clean(d.cue, LIMITS.cue) : "", drill: fix ? clean(d.drill, LIMITS.drill) : "", gap: d.gap, other: "", counts: [], remote: true,
    noVideo: d.ask !== "video" || undefined,
  };
}

export function TeamForm({ coach, from, onSave }: { coach: string; /** The team being changed. */ from?: Team; onSave: (t: Team) => void }) {
  const [opened] = useState(from); // as it was when the form was filled in: another device may change it meanwhile
  const [d, setD] = useState<Draft>(() => draftOf(from, coach));
  const [missing, setMissing] = useState<string | null>(null);
  const ids = { name: useId(), coach: useId(), shot: useId(), target: useId(), cue: useId(), drill: useId() };
  const set = (patch: Partial<Draft>) => {
    setD({ ...d, ...patch });
    setMissing(null);
  };
  const aim = aimOf(d);
  const save = (e: FormEvent) => {
    e.preventDefault();
    const team = teamFrom(d, from?.id ?? newId());
    const gap = !team.team.name ? ids.name : (shotGap(aim, ids) ?? (d.ask === "fix" && !team.cue ? ids.cue : null));
    setMissing(gap);
    if (gap) return document.getElementById(gap)?.focus();
    onSave(from ? { ...applied(from, teamFrom(draftOf(opened ?? from, coach), from.id), team), made: team.made } : team);
  };
  return (
    <form onSubmit={save} noValidate className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-9 px-(--ghost-gutter) pt-2">
      <div className="flex flex-col gap-3">
        <Back href={from ? `#/team/${from.id}` : "#/players"}>{from ? from.team.name : "Players"}</Back>
        <h1 className={cn(DISPLAY, "text-[clamp(40px,11vw,60px)] leading-none text-balance")}>{from ? "Change the shot." : "Set up a team."}</h1>
      </div>
      <div className="grid grid-cols-[minmax(0,1fr)] gap-10 lg:grid-cols-2 lg:gap-x-20">
        <div className="flex min-w-0 flex-col gap-9">
          <Part title="Which team">
            <Field id={ids.name} label="Name">
              <Input id={ids.name} value={d.name} maxLength={LIMITS.team} autoComplete="off" autoCapitalize="words" placeholder="As they know it" className={FIELD} onChange={(e) => set({ name: e.target.value })} {...(missing === ids.name ? { "aria-invalid": true, "aria-describedby": `${ids.name}-need` } : {})} />
              {needWords(missing, ids.name, "Give the team a name.")}
            </Field>
          </Part>
          <Part title="The shot everyone counts">
            <ShotFields d={d} onShot={set} onSport={(sport) => set({ sport, fix: null, ...(d.fix ? { cue: "", drill: "" } : {}) })} hand="right" ids={ids} missing={missing} />
          </Part>
        </div>
        <div className="flex min-w-0 flex-col gap-9">
          <Part title="What you want from them">
            <Segments aria-label="What you want from them" className="[&>*]:flex-1">
              {(Object.keys(ASKS) as Ask[]).map((a) => (
                <Segment key={a} pressed={d.ask === a} onClick={() => set({ ask: a })}>
                  {ASKS[a][0]}
                </Segment>
              ))}
            </Segments>
            <p className="text-[14px] leading-relaxed text-(--soft)">{ASKS[d.ask][1]}</p>
            {d.ask === "fix" && <FixFields aim={aim} fix={d} onFix={set} missing={missing} ids={ids} tucked />}
          </Part>
          <Part title="Count again in">
            <Segments aria-label="Weeks until the re-test" className="[&>*]:flex-1">
              {GAPS.map((w) => (
                <Segment key={w} pressed={d.gap === w} onClick={() => set({ gap: w })}>
                  {w === 1 ? "1 week" : `${w} weeks`}
                </Segment>
              ))}
            </Segments>
          </Part>
          <Field id={ids.coach} label="Your name, as they know you">
            <Input id={ids.coach} value={d.coach} maxLength={LIMITS.coach} autoComplete="name" autoCapitalize="words" className={FIELD} onChange={(e) => set({ coach: e.target.value })} />
          </Field>
        </div>
      </div>
      <div className="sticky bottom-0 z-10 -mx-(--ghost-gutter) mt-auto flex gap-2.5 border-t bg-black px-(--ghost-gutter) pt-3 pb-[max(12px,env(safe-area-inset-bottom))]">
        <Button type="submit" className="h-14 flex-1 text-[12px]! sm:max-w-sm">
          {from ? "Save, and get the new link" : "Get the team link"}
        </Button>
        <LinkButton variant="outline" href={from ? `#/team/${from.id}` : "#/players"} className="h-14">
          Cancel
        </LinkButton>
      </div>
    </form>
  );
}
