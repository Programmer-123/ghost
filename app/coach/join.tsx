"use client";

// What a player sees from their team's link: a name, and they're in. Each phone keeps who it belongs to, so the same
// link brings them back to their own counts next time, and a shared phone can hold more than one player. Anyone on it
// can take themselves off again.

import { useId, useState, type FormEvent } from "react";
import { Segment, Segments } from "@/components/ghost/blocks";
import { Button, Input } from "@/components/ghost/controls";
import { Trash2 } from "lucide-react";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { Aim, Cue, DISPLAY, Label } from "./bits";
import { FIELD, Field, needWords } from "./fix-fields";
import { LIMITS, TEST_BALLS, asTeam, clean, joined, joinedBefore, onThisPhone, sameName, type Hand, type Plan, type Store, type Team } from "./plan";
import { coachName, shotWords } from "./words";

/** The name typed is somebody else's on this phone. */
const TAKEN = "taken";

/** No hand picked yet. */
const HANDLESS = "hand";

export function JoinScreen({ team, mine, onJoin, onForget, runs, onRun }: { team: Team; mine: Store; onJoin: (p: Plan) => void; /** Takes one player's name and counts off this phone. */ onForget: (p: Plan) => void; /** This phone has the captain's list for it. */ runs: boolean; onRun: () => void }) {
  const id = useId();
  const before = joinedBefore(mine, team);
  // Everyone it has kept, with anybody from when the team was on another shot.
  const all = onThisPhone(mine, team);
  const [name, setName] = useState(before.length ? "" : (all[0]?.player ?? ""));
  const [picked, setHand] = useState<Hand | null>(null);
  const [missing, setMissing] = useState<string | null>(null);
  const [another, setAnother] = useState(false);
  const [removing, setRemoving] = useState(false);
  const [removed, setRemoved] = useState("");
  const court = team.aim.on === "court";
  // Known for a name that has been here. A new one says which: guessed wrong, the box is on the wrong side of the court,
  // or in another sport their drills are the wrong way round.
  const hand = picked ?? all.find((p) => sameName(p.player, name))?.hand ?? null;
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
    if (!hand) {
      setMissing(HANDLESS);
      return document.getElementById(`${id}-hand`)?.querySelector("button")?.focus();
    }
    onJoin(joined(team, player, hand));
  };
  // What the captain has asked for since they joined reaches a player who doesn't have a fix of their own yet. Another
  // name for the captain, or a new number, reaches everyone.
  const back = (p: Plan) => onJoin({ ...asTeam(p, team), ...(team.coach ? { coach: team.coach } : {}), ...(team.by ? { by: team.by } : {}) });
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
        {runs && !removing && (
          <Button type="button" onClick={onRun} className="h-14 w-full sm:max-w-sm">
            Open your list
          </Button>
        )}
        {removed && (
          <p role="status" className="text-[15px] leading-relaxed text-(--soft)">
            {removed} is off this phone, counts and all. Any they&apos;ve sent are still with {coach}.
          </p>
        )}
        {removing && all.length > 0 && (
          <div className="flex flex-col gap-2.5">
            <h2 className="text-[21px] leading-tight">Take who off this phone?</h2>
            <p className="max-w-[34em] text-[15px] leading-relaxed text-(--soft)">Their name and counts go from here. Send any count you want {coach} to have first.</p>
            {all.map((p) => (
              <Button
                key={p.id}
                variant="outline"
                className="h-14 w-full sm:max-w-sm"
                onClick={() => {
                  onForget(p);
                  setRemoved(p.player);
                  setRemoving(false);
                  if (sameName(p.player, name)) setName("");
                }}
              >
                <Trash2 aria-hidden /> <span className="truncate">Remove {p.player}</span>
              </Button>
            ))}
            <Button variant="ghost" onClick={() => setRemoving(false)} className="self-start px-0!">
              Keep everyone
            </Button>
          </div>
        )}
        {!removing && before.length > 0 && (
          <div className="flex flex-col gap-2.5">
            {before.slice(0, 5).map((p) => (
              <Button key={p.id} type="button" variant={runs ? "outline" : "default"} onClick={() => back(p)} className="h-14 w-full sm:max-w-sm">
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
        {!removing && (before.length === 0 || another) && (
          <form onSubmit={start} noValidate className="flex flex-col gap-4 sm:max-w-sm">
            <Field id={id} label="Your first name">
              <Input
                id={id}
                value={name}
                maxLength={LIMITS.name}
                autoComplete="given-name"
                autoCapitalize="words"
                placeholder="Add an initial if you share it"
                className={FIELD}
                onChange={(e) => {
                  setName(e.target.value);
                  setMissing(null);
                }}
                {...(missing && missing !== HANDLESS ? { "aria-invalid": true, "aria-describedby": `${id}-need` } : {})}
              />
              {needWords(missing && missing !== HANDLESS ? id : null, id, missing === TAKEN ? `${clean(name, LIMITS.name)} is already on this phone. Carry on as them above, or add a letter.` : `So ${coach} knows whose count it is.`)}
            </Field>
            <div id={`${id}-hand`} className="flex flex-col gap-2">
              <Segments aria-label="Which hand you play with" className="[&>*]:flex-1">
                {(["right", "left"] as const).map((h) => (
                  <Segment
                    key={h}
                    pressed={hand === h}
                    onClick={() => {
                      setHand(h);
                      if (missing === HANDLESS) setMissing(null);
                    }}
                  >
                    {h}-handed
                  </Segment>
                ))}
              </Segments>
              {missing === HANDLESS && (
                <p role="alert" className="text-[13px] text-destructive">
                  {court ? "Which hand? It decides which side of the court you aim at." : "Which hand do you play with?"}
                </p>
              )}
            </div>
            <Button type="submit" variant={runs ? "outline" : "default"} className="h-14 w-full">
              Start
            </Button>
          </form>
        )}
        {!removing && all.length > 0 && (
          <Button variant="ghost" onClick={() => setRemoving(true)} className="self-start px-0!">
            <Trash2 aria-hidden /> Remove {all.length === 1 ? all[0].player : "a name"} from this phone
          </Button>
        )}
        <dl className="flex flex-col">
          {[
            ["Phone", "One is enough, leant on a bag or in a friend's hand. Two or three show you every side at once. Or don't film, and just tap."],
            ["Watch", "Not needed. An Apple Watch adds what your wrist did on each ball."],
            ["Private", `Nothing is uploaded. ${coach[0].toUpperCase()}${coach.slice(1)} sees your count when you send it, and not before.`],
          ].map(([k, v]) => (
            <div key={k} className="grid grid-cols-[72px_1fr] items-baseline gap-3 border-t py-3 last:border-b">
              <dt className={cn(mono.label, "text-muted-foreground")}>{k}</dt>
              <dd className="text-[15px] leading-relaxed text-pretty">{v}</dd>
            </div>
          ))}
        </dl>
        {!runs && (
          <Button type="button" variant="ghost" onClick={onRun} className="self-start px-0!">
            Running this team? Keep its list here
          </Button>
        )}
      </div>
      <div className="flex min-w-0 flex-col gap-6">
        <Cue plan={team} />
        <Aim plan={{ aim: team.aim, hand: hand ?? "right" }} className="max-w-[520px]" />
      </div>
    </div>
  );
}
