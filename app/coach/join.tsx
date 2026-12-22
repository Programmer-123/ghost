"use client";

// What a player sees from their team's link: a name, and they're in. Each phone keeps who it belongs to, so the same
// link brings them back to their own counts next time, and a shared phone can hold more than one player.

import { useId, useState, type FormEvent } from "react";
import { Segment, Segments } from "@/components/ghost/blocks";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";
import { look } from "../ghost/look";
import { Aim, Cue, DISPLAY, Label } from "./bits";
import { FIELD, Field, needWords } from "./fix-fields";
import { LIMITS, TEST_BALLS, clean, joined, joinedBefore, sameName, type Hand, type Plan, type Store, type Team } from "./plan";
import { coachName, shotWords } from "./words";

/** The name typed is somebody else's on this phone. */
const TAKEN = "taken";

export function JoinScreen({ team, mine, onJoin }: { team: Team; mine: Store; onJoin: (p: Plan) => void }) {
  const id = useId();
  const before = joinedBefore(mine, team);
  // Somebody here last time, when the team was on another shot.
  const known = mine.plans.filter((p) => p.team?.id === team.id).at(-1);
  const [name, setName] = useState(before.length ? "" : (known?.player ?? ""));
  const [hand, setHand] = useState<Hand>(known?.hand ?? "right");
  const [missing, setMissing] = useState<string | null>(null);
  const [another, setAnother] = useState(false);
  const court = team.aim.on === "court";
  const coach = coachName(team);
  const start = (e: FormEvent) => {
    e.preventDefault();
    const player = clean(name, LIMITS.name);
    if (!player) {
      setMissing(id);
      return document.getElementById(id)?.focus();
    }
    if (before.some((p) => sameName(p.player, player))) {
      setMissing(TAKEN);
      return document.getElementById(id)?.focus();
    }
    onJoin(joined(team, player, hand));
  };
  // A fix set for the whole team since they joined reaches a player who doesn't have one of their own yet.
  const back = (p: Plan) => onJoin(p.cue ? p : { ...p, fix: team.fix, cue: team.cue, drill: team.drill, ...(team.noVideo ? { noVideo: true } : {}) });
  return (
    <div className="mx-auto grid w-full max-w-[1240px] flex-1 grid-cols-[minmax(0,1fr)] content-start gap-10 px-(--ghost-gutter) pt-6 pb-12 lg:grid-cols-2 lg:gap-x-20">
      <div className="flex min-w-0 flex-col gap-7">
        <div className="flex flex-col gap-4">
          <Label>{team.coach ? `From ${team.coach}` : "Your team"}</Label>
          <h1 className={cn(DISPLAY, "text-[clamp(44px,12.4vw,76px)] leading-[0.98] text-balance wrap-anywhere")}>{team.team.name}</h1>
          <p className="max-w-[30em] text-[17px] leading-relaxed text-pretty text-(--soft)">
            How many of your next {TEST_BALLS} go in? Count your {shotWords(team)} now, and again in {team.gap === 1 ? "a week" : `${team.gap} weeks`}, and see if it moved.
          </p>
        </div>
        {before.length > 0 && (
          <div className="flex flex-col gap-2.5">
            {before.slice(0, 5).map((p) => (
              <Button key={p.id} type="button" onClick={() => back(p)} className="h-14 w-full sm:max-w-sm">
                Carry on as {p.player}
              </Button>
            ))}
            {!another && (
              <Button type="button" variant="ghost" onClick={() => setAnother(true)} className="self-start px-0!">
                Someone else on this phone
              </Button>
            )}
          </div>
        )}
        {(before.length === 0 || another) && (
          <form onSubmit={start} noValidate className="flex flex-col gap-4 sm:max-w-sm">
            <Field id={id} label="Your first name">
              <Input
                id={id}
                value={name}
                maxLength={LIMITS.name}
                autoComplete="given-name"
                autoCapitalize="words"
                className={FIELD}
                onChange={(e) => {
                  setName(e.target.value);
                  setMissing(null);
                }}
                {...(missing ? { "aria-invalid": true, "aria-describedby": `${id}-need` } : {})}
              />
              {needWords(missing && id, id, missing === TAKEN ? `${clean(name, LIMITS.name)} is already on this phone. Carry on as them above, or add a letter.` : `So ${coach} knows whose count it is.`)}
            </Field>
            {court && (
              <Segments aria-label="Which hand you play with" className="[&>*]:flex-1">
                {(["right", "left"] as const).map((h) => (
                  <Segment key={h} pressed={hand === h} onClick={() => setHand(h)}>
                    {h}-handed
                  </Segment>
                ))}
              </Segments>
            )}
            <Button type="submit" className="h-14 w-full">
              Start
            </Button>
          </form>
        )}
        <dl className="flex flex-col">
          {[
            ["Phone", "One is enough, leant on a bag or in a friend's hand. Two or three show you every side at once. Or don't film, and just tap."],
            ["Watch", "Not needed. An Apple Watch adds what your wrist did on each ball."],
            ["Private", `Nothing is uploaded. ${coach[0].toUpperCase()}${coach.slice(1)} sees your count when you send it, and not before.`],
          ].map(([k, v]) => (
            <div key={k} className="grid grid-cols-[72px_1fr] items-baseline gap-3 border-t py-3 last:border-b">
              <dt className={cn(look.label, "text-muted-foreground")}>{k}</dt>
              <dd className="text-[15px] leading-relaxed text-pretty">{v}</dd>
            </div>
          ))}
        </dl>
      </div>
      <div className="flex min-w-0 flex-col gap-6">
        <Cue plan={team} />
        <Aim plan={{ aim: team.aim, hand }} className="max-w-[520px]" />
      </div>
    </div>
  );
}
