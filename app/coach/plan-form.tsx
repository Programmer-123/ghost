"use client";

// Setting a player up: who, which shot, where it has to land, and the one thing to work on. A coach does this between
// two balls, so only what changes from player to player is on show; the rest has an answer already, said in a line,
// and folds away. Squash shots come with a box on the court and a list of fixes to start from; every other sport is in
// the coach's own words. The same form sets a player's next fix, and rewords one that is already being practised (its
// shot and target are then fixed, because the counts so far were taken at them).

import { useId, useMemo, useState, type FormEvent } from "react";
import { Segment, Segments, Summary } from "@/components/ghost/blocks";
import { Button, Input } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { DISPLAY, LinkButton } from "./bits";
import { FIELD, Field, FixFields, Part, needWords } from "./fix-fields";
import { Back } from "./menu";
import { GAPS, LIMITS, PRACTICE_BALLS, START_GAP, TEST_BALLS, applied, carryOver, clean, clock, firstOf, newId, type Plan } from "./plan";
import { saidBefore } from "./said";
import { Hands, ShotFields, aimOf, shotDraftOf, shotGap, type ShotDraft } from "./shot-fields";
import { FILM_SWINGS, capital, sportOf, who } from "./words";

type Draft = Omit<Plan, "id" | "made" | "counts" | "aim" | "practice"> & ShotDraft & { changes: boolean };

function draftOf(p: Plan | undefined, coach: string, next: boolean, like: Plan | undefined): Draft {
  return {
    coach: p?.coach || coach, player: p?.player ?? "", hand: p?.hand ?? "right",
    ...shotDraftOf(p),
    ...(!p && like ? { sport: sportOf(like) } : {}),
    fix: next ? null : (p?.fix ?? null), cue: next ? "" : (p?.cue ?? ""), drill: next ? "" : (p?.drill ?? ""), gap: p?.gap ?? like?.gap ?? START_GAP, other: p?.other ?? "", changes: !p || next || Boolean(p.practice), remote: p?.remote ?? false,
  };
}

/** The plan a draft makes. A plan being reworded (`old`) keeps everything the form doesn't ask about. */
function planFrom(d: Draft, old: Plan | undefined, at: number): Plan {
  const aim = aimOf(d);
  return {
    ...(old ?? { id: newId(), made: at, counts: [] }),
    coach: clean(d.coach, LIMITS.coach),
    player: clean(d.player, LIMITS.name),
    hand: d.hand,
    aim,
    fix: aim.on === "court" ? d.fix : null,
    cue: clean(d.cue, LIMITS.cue),
    drill: clean(d.drill, LIMITS.drill),
    gap: d.gap,
    other: clean(d.other, LIMITS.shot),
    remote: d.remote || undefined,
    noVideo: (d.remote && old?.noVideo) || undefined,
    practice: d.changes ? (old?.practice ?? { at, step: null }) : undefined,
  };
}

type Props = { coach: string; /** The player's last plan (`next`), or the one being reworded. */ from?: Plan; next?: boolean; /** The last player they set up: a new one starts in the same sport, with the same weeks between counts. */ like?: Plan; /** Everybody on this phone, for what the coach has said before. */ plans: readonly Plan[]; onSave: (p: Plan) => void };

export function PlanForm({ coach, from, next = false, like, plans, onSave }: Props) {
  const [d, setD] = useState(() => draftOf(from, coach, next, like));
  const [opened] = useState(from); // as it was when the form was filled in: another device may change it meanwhile
  const [unfolded] = useState(Boolean(d.other)); // as it starts: emptying the field mustn't shut it under their thumb
  const [missing, setMissing] = useState<string | null>(null);
  const ids = { player: useId(), coach: useId(), shot: useId(), target: useId(), cue: useId(), drill: useId(), other: useId() };
  const set = (patch: Partial<Draft>) => {
    setD({ ...d, ...patch });
    setMissing(null);
  };
  const locked = Boolean(from && !next && from.counts.length > 0);
  const noVideo = Boolean(d.remote && from && !next && from.noVideo);
  const aim = aimOf(d);
  const carried = from && next ? carryOver(from, aim)[0] : undefined;
  // Their first count is in. With no fix yet, that is what the coach has come to write, so it goes first.
  const counted = Boolean(from && !next && firstOf(from));
  const answering = Boolean(counted && opened && firstOf(opened) && !opened.cue); // as it opened: a count that comes in now mustn't move what they're typing in
  const said = useMemo(() => (answering && from ? saidBefore(plans, from) : []), [answering, plans, from]);

  const save = (e: FormEvent) => {
    e.preventDefault();
    const player = clean(d.player, LIMITS.name);
    const cue = clean(d.cue, LIMITS.cue);
    const gap = !player ? ids.player : shotGap(aim, ids) ?? (!cue && !d.remote ? ids.cue : null);
    setMissing(gap);
    if (gap) return document.getElementById(gap)?.focus();
    const at = clock();
    if (from && !next) {
      const made = planFrom(d, from, at);
      const same = planFrom(draftOf(opened ?? from, coach, false, undefined), from, at);
      return onSave(applied(from, same, locked ? { ...made, aim: same.aim } : made));
    }
    onSave({ ...planFrom(d, undefined, at), counts: from ? carryOver(from, aim) : [], sample: from?.sample, team: from?.team });
  };
  const gone = (id: string) => (missing === id ? { "aria-invalid": true, "aria-describedby": `${id}-need` } : {});
  const need = (id: string, words: string) => needWords(missing, id, words);

  const name = clean(d.player, LIMITS.name);
  const settled = `${d.changes ? "Practice changes with their counts" : `${PRACTICE_BALLS} balls, twice a week`}. Count again in ${d.gap === 1 ? "1 week" : `${d.gap} weeks`}.`;
  const yourName = (
    <Field id={ids.coach} label="Your name, as they know you">
      <Input id={ids.coach} value={d.coach} maxLength={LIMITS.coach} autoComplete="name" autoCapitalize="words" className={FIELD} onChange={(e) => set({ coach: e.target.value })} />
    </Field>
  );
  const whoIt = !next && (
    <Part title="Who">
      <Field id={ids.player} label="First name">
        <Input id={ids.player} value={d.player} maxLength={LIMITS.name} autoComplete="off" autoCapitalize="words" className={FIELD} onChange={(e) => set({ player: e.target.value })} {...gone(ids.player)} />
        {need(ids.player, "Give them a name.")}
      </Field>
      {/* On a squash court the hand decides which box they aim at, so it stays with the counts taken there. */}
      {!(locked && aim.on === "court") && <Hands hand={d.hand} onHand={(hand) => set({ hand })} />}
    </Part>
  );
  const theFix = (
    <Part title="The one fix">
      <FixFields aim={aim} fix={d} onFix={set} missing={missing} ids={ids} optional={d.remote && !noVideo && !counted} said={said} />
    </Part>
  );
  return (
    <form onSubmit={save} noValidate className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-9 px-(--ghost-gutter) pt-2">
      <div className="flex flex-col gap-3">
        <Back href={from ? `#/p/${from.id}` : "#/players"}>{from ? who(from) : "Players"}</Back>
        <h1 className={cn(DISPLAY, "text-[clamp(40px,11vw,60px)] leading-none text-balance")}>{next && from ? `${from.player}'s next fix.` : answering && from ? `${from.player}'s fix.` : from ? "Change the words." : "Set up a player."}</h1>
      </div>

      <div className="grid grid-cols-[minmax(0,1fr)] gap-10 lg:grid-cols-2 lg:gap-x-20">
        <div className="flex min-w-0 flex-col gap-9">
          {answering ? theFix : whoIt}

          {!locked && (
            <Part title="Shot and target">
              <ShotFields d={d} onShot={set} onSport={(sport) => set({ sport, fix: null, ...(d.fix ? { cue: "", drill: "" } : {}) })} hand={d.hand} onHand={next ? (hand) => set({ hand }) : undefined} ids={ids} missing={missing} />
            </Part>
          )}
        </div>

        <div className="flex min-w-0 flex-col gap-9">
          {answering && whoIt}

          <Part title={carried || counted ? "How they count" : "Their first count"}>
            <Segments aria-label={carried || counted ? "How they count" : "How the first count is done"} className="[&>*]:flex-1">
              <Segment pressed={!d.remote} onClick={() => set({ remote: false })}>
                With you
              </Segment>
              <Segment pressed={Boolean(d.remote)} onClick={() => set({ remote: true })}>
                {from && !next && from.noVideo ? "On their own" : "On video"}
              </Segment>
            </Segments>
            <p className="text-[14px] leading-relaxed text-(--soft)">
              {carried || counted ? `${carried ? `${carried.hit} out of ${carried.of}, from their last re-test, is where this fix starts. ` : ""}${d.remote ? `They count the next ${TEST_BALLS} on their own${noVideo ? "" : ", and can film for you"}.` : `You count the next ${TEST_BALLS} together, on court.`}` : noVideo ? `They count ${TEST_BALLS} on their own and send you the number.` : d.remote ? `They film ${FILM_SWINGS} swings and count ${TEST_BALLS} on their own, then send you both. You answer on the video.` : `You count ${TEST_BALLS} balls together, on court. Fewer can't tell progress from luck.`}
            </p>
          </Part>

          {!answering && theFix}

          {!coach && yourName}

          <details className="border-y" open={unfolded}>
            <Summary className="w-full!">
              <span className="flex min-w-0 flex-col gap-1 py-3.5">
                Practice and dates
                <span className="font-sans text-[14px] leading-relaxed tracking-normal text-(--soft) normal-case">{settled}</span>
              </span>
            </Summary>
            <div className="flex flex-col gap-9 pt-3 pb-7">
              <Part title="Practice in between">
                <Segments aria-label="What decides their practice" className="[&>*]:flex-1">
                  <Segment pressed={d.changes} onClick={() => set({ changes: true })}>
                    Changes with counts
                  </Segment>
                  <Segment pressed={!d.changes} onClick={() => set({ changes: false })}>
                    Always the same
                  </Segment>
                </Segments>
                <p className="text-[14px] leading-relaxed text-(--soft)">{d.changes ? "It starts from their first count, then gets easier, harder or more varied. You can pick a step or hold one on their page." : `${PRACTICE_BALLS} balls at your target, twice a week.`}</p>
              </Part>

              <Part title="Count again in">
                <Segments aria-label="Weeks until the re-test" className="[&>*]:flex-1">
                  {GAPS.map((w) => (
                    <Segment key={w} pressed={d.gap === w} onClick={() => set({ gap: w })}>
                      {w === 1 ? "1 week" : `${w} weeks`}
                    </Segment>
                  ))}
                </Segments>
                <p className="text-[14px] leading-relaxed text-(--soft)">Then once more after the same time again, to see if it stuck.</p>
              </Part>

              {Boolean(coach) && yourName}

              {!locked && (
                <Field id={ids.other} label="Compare with a shot you aren't working on (optional)">
                  <Input id={ids.other} value={d.other} maxLength={LIMITS.shot} autoComplete="off" placeholder="Name it" className={FIELD} onChange={(e) => set({ other: e.target.value })} />
                  <span className="text-[14px] leading-relaxed text-(--soft)">
                    You count {TEST_BALLS} of these as well, both times. If only the shot you coached goes up, that says more than one number can.
                  </span>
                </Field>
              )}
            </div>
          </details>
        </div>
      </div>

      <div className="sticky bottom-0 z-10 -mx-(--ghost-gutter) mt-auto flex gap-2.5 border-t bg-black px-(--ghost-gutter) pt-3 pb-[max(12px,env(safe-area-inset-bottom))]">
        <Button type="submit" className="h-14 min-w-0 flex-1 text-[12px]! sm:max-w-sm">
          <span className="truncate">{name ? `Save ${capital(name)}` : "Save"}</span>
        </Button>
        <LinkButton variant="outline" href={from ? `#/p/${from.id}` : "#/players"} className="h-14 shrink-0">
          Cancel
        </LinkButton>
      </div>
    </form>
  );
}
