"use client";

// Setting a player up: who, which shot, where it has to land, and the one thing to work on. Squash shots come with a
// box on the court and a list of fixes to start from; every other sport is in the coach's own words. The same form sets
// a player's next fix, and rewords one that is already being practised (its shot and target are then fixed, because
// the counts so far were taken at them).

import { useId, useState, type FormEvent, type ReactNode } from "react";
import { Segment, Segments, Summary } from "@/components/ghost/blocks";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";
import { SHOTS } from "../ghost/target/shots";
import { Aim, DISPLAY, Label, LinkButton } from "./bits";
import { FIXES, fixOf, type FixId } from "./fixes";
import { GAPS, LIMITS, SIZE_IDS, START_GAP, TEST_BALLS, carryOver, clean, clock, newId, type Plan, type Size } from "./plan";
import { capital, tapeWords } from "./words";

const FIELD = "h-12! px-3.5! text-[16px]!"; // 16 px, or an iPhone zooms the page when the field is tapped
const SPORTS = ["squash", "tennis", "golf", "other"] as const;
type Sport = (typeof SPORTS)[number];

/** Starting points in the sports with no court picture: a shot, and what counts as in. All theirs to reword. */
const EXAMPLES: Record<Exclude<Sport, "squash">, { shot: string; target: string }[]> = {
  tennis: [
    { shot: "first serve", target: "In the service box, wide half" },
    { shot: "backhand cross-court", target: "Past the service line, on the far side" },
    { shot: "second serve return", target: "Over the net and past the service line" },
  ],
  golf: [
    { shot: "7-iron", target: "Within 10 yards of the flag" },
    { shot: "driver", target: "Between the two markers" },
    { shot: "pitch from 40 yards", target: "Within 5 yards of the flag" },
  ],
  other: [
    { shot: "badminton low serve", target: "In, and within a foot of the short line" },
    { shot: "padel lob", target: "Past the service line, off the back glass" },
  ],
};

type Draft = Omit<Plan, "id" | "made" | "counts" | "aim"> & { sport: Sport; stroke: "forehand" | "backhand"; shot: (typeof SHOTS)[number]["id"]; size: Size; ownShot: string; ownTarget: string };

function draftOf(p: Plan | undefined, coach: string, next: boolean): Draft {
  const court = p?.aim.on === "court" ? p.aim : null;
  const words = p?.aim.on === "words" ? p.aim : null;
  return {
    coach: p?.coach || coach, player: p?.player ?? "", hand: p?.hand ?? "right",
    sport: words ? "other" : "squash", stroke: court?.stroke ?? "forehand", shot: court?.shot ?? "straight-drive", size: court?.size ?? "standard",
    ownShot: words?.shot ?? "", ownTarget: words?.target ?? "",
    fix: next ? null : (p?.fix ?? null), cue: next ? "" : (p?.cue ?? ""), drill: next ? "" : (p?.drill ?? ""), gap: p?.gap ?? START_GAP, other: p?.other ?? "",
  };
}
const aimOf = (d: Draft): Plan["aim"] =>
  d.sport === "squash" ? { on: "court", stroke: d.stroke, shot: d.shot, size: d.size } : { on: "words", shot: clean(d.ownShot, LIMITS.shot), target: clean(d.ownTarget, LIMITS.aim) };

type Props = { coach: string; /** The player's last plan (`next`), or the one being reworded. */ from?: Plan; next?: boolean; onSave: (p: Plan) => void };

export function PlanForm({ coach, from, next = false, onSave }: Props) {
  const [d, setD] = useState(() => draftOf(from, coach, next));
  const [missing, setMissing] = useState<string | null>(null);
  const ids = { player: useId(), coach: useId(), shot: useId(), target: useId(), cue: useId(), drill: useId(), other: useId() };
  const set = (patch: Partial<Draft>) => {
    setD({ ...d, ...patch });
    setMissing(null);
  };
  const locked = Boolean(from && !next && from.counts.length > 0);
  const aim = aimOf(d);
  const pick = (id: FixId) => {
    const f = fixOf(id);
    if (f) set({ fix: id, cue: f.cue, drill: f.drill });
  };

  const save = (e: FormEvent) => {
    e.preventDefault();
    const player = clean(d.player, LIMITS.name);
    const cue = clean(d.cue, LIMITS.cue);
    const gap = !player ? ids.player : aim.on === "words" && !aim.shot ? ids.shot : aim.on === "words" && !aim.target ? ids.target : !cue ? ids.cue : null;
    setMissing(gap);
    if (gap) return document.getElementById(gap)?.focus();
    const reword = from && !next;
    onSave({
      id: reword ? from.id : newId(),
      made: reword ? from.made : clock(),
      coach: clean(d.coach, LIMITS.coach),
      player,
      hand: d.hand,
      aim: locked && from ? from.aim : aim,
      fix: aim.on === "court" ? d.fix : null,
      cue,
      drill: clean(d.drill, LIMITS.drill),
      gap: d.gap,
      other: clean(d.other, LIMITS.shot),
      counts: reword ? from.counts : from ? carryOver(from, aim) : [],
      ...(from?.sample ? { sample: true } : {}),
    });
  };
  const gone = (id: string) => (missing === id ? { "aria-invalid": true, "aria-describedby": `${id}-need` } : {});
  const need = (id: string, words: string) =>
    missing === id && (
      <span id={`${id}-need`} role="alert" className="text-[13.5px] text-destructive">
        {words}
      </span>
    );

  const name = clean(d.player, LIMITS.name);
  const tape = tapeWords({ aim });
  return (
    <form onSubmit={save} noValidate className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-9 px-(--ghost-gutter) pt-6">
      <h1 className={cn(DISPLAY, "text-[clamp(40px,11vw,60px)] leading-none text-balance")}>{next && from ? `${from.player}'s next fix.` : from ? "Change the words." : "Set up a player."}</h1>

      <div className="grid grid-cols-[minmax(0,1fr)] gap-10 lg:grid-cols-2 lg:gap-x-20">
        <div className="flex min-w-0 flex-col gap-9">
          {!next && (
            <Part title="Who">
              <Field id={ids.player} label="First name">
                <Input id={ids.player} value={d.player} maxLength={LIMITS.name} autoComplete="off" autoCapitalize="words" className={FIELD} onChange={(e) => set({ player: e.target.value })} {...gone(ids.player)} />
                {need(ids.player, "Give them a name.")}
              </Field>
            </Part>
          )}

          {!locked && (
            <Part title="Shot and target">
              <Segments aria-label="Sport" className="[&>*]:min-w-0! [&>*]:flex-1 [&>*]:px-2!">
                {SPORTS.map((s) => (
                  <Segment key={s} pressed={d.sport === s} onClick={() => set({ sport: s, fix: null, ...(d.fix ? { cue: "", drill: "" } : {}) })}>
                    {s}
                  </Segment>
                ))}
              </Segments>
              {d.sport === "squash" ? (
                <>
                  <Segments aria-label="Which hand they play with" className="[&>*]:flex-1">
                    {(["right", "left"] as const).map((h) => (
                      <Segment key={h} pressed={d.hand === h} onClick={() => set({ hand: h })}>
                        {h}-handed
                      </Segment>
                    ))}
                  </Segments>
                  <Segments aria-label="Side" className="[&>*]:flex-1">
                    {(["forehand", "backhand"] as const).map((s) => (
                      <Segment key={s} pressed={d.stroke === s} onClick={() => set({ stroke: s })}>
                        {s}
                      </Segment>
                    ))}
                  </Segments>
                  <div role="group" aria-label="Shot" className="flex flex-wrap gap-2">
                    {SHOTS.map((s) => (
                      <Segment key={s.id} pressed={d.shot === s.id} onClick={() => set({ shot: s.id })} className="px-3.5!">
                        {s.words}
                      </Segment>
                    ))}
                  </div>
                  <Aim plan={{ aim, hand: d.hand }} className="max-w-[460px] self-center pt-1" />
                  <Segments aria-label="Size of the box" className="[&>*]:flex-1">
                    {SIZE_IDS.map((s) => (
                      <Segment key={s} pressed={d.size === s} onClick={() => set({ size: s })}>
                        {s}
                      </Segment>
                    ))}
                  </Segments>
                  <p className="text-[14px] leading-relaxed text-(--soft)">{tape}</p>
                </>
              ) : (
                <>
                  <div role="group" aria-label="Shots to start from" className="flex flex-wrap gap-2">
                    {EXAMPLES[d.sport].map((x) => (
                      <Segment key={x.shot} pressed={d.ownShot === x.shot && d.ownTarget === x.target} onClick={() => set({ ownShot: x.shot, ownTarget: x.target })} className="px-3.5!">
                        {x.shot}
                      </Segment>
                    ))}
                  </div>
                  <Field id={ids.shot} label="Shot">
                    <Input id={ids.shot} value={d.ownShot} maxLength={LIMITS.shot} autoComplete="off" placeholder="The shot, in your words" className={FIELD} onChange={(e) => set({ ownShot: e.target.value })} {...gone(ids.shot)} />
                    {need(ids.shot, "Name the shot.")}
                  </Field>
                  <Field id={ids.target} label="What counts as in">
                    <Input id={ids.target} value={d.ownTarget} maxLength={LIMITS.aim} autoComplete="off" placeholder="Where it has to finish" className={FIELD} onChange={(e) => set({ ownTarget: e.target.value })} {...gone(ids.target)} />
                    {need(ids.target, "Say what counts, so you both judge it the same way.")}
                  </Field>
                </>
              )}
            </Part>
          )}
        </div>

        <div className="flex min-w-0 flex-col gap-9">
          <Part title="The one fix">
            {d.sport === "squash" && (
              <div role="group" aria-label="Fixes to start from" className="flex flex-col border">
                {FIXES.map((f) => (
                  <button
                    key={f.id}
                    type="button"
                    aria-pressed={d.fix === f.id}
                    onClick={() => pick(f.id)}
                    className="flex min-h-12 items-center justify-between gap-3 border-t px-3.5 py-2.5 text-left text-[15px] text-(--soft) transition-colors first:border-t-0 hover:text-foreground aria-pressed:bg-(--accent) aria-pressed:text-foreground"
                  >
                    {f.title}
                    <span aria-hidden className={cn("size-2 shrink-0 border", d.fix === f.id ? "border-(--ghost) bg-(--ghost)" : "border-(--line-strong)")} />
                  </button>
                ))}
              </div>
            )}
            <Field id={ids.cue} label="What you'll say to them">
              <textarea id={ids.cue} rows={2} value={d.cue} maxLength={LIMITS.cue} placeholder="One short cue, in your words" className="ghost-field h-auto! resize-none px-3.5! py-3! text-[16px]! leading-snug!" onChange={(e) => set({ cue: e.target.value })} {...gone(ids.cue)} />
              {need(ids.cue, d.sport === "squash" ? "Pick a fix, or write your own cue." : "Write the one thing to work on.")}
            </Field>
            <Field id={ids.drill} label="How to practise it (optional)">
              <textarea id={ids.drill} rows={3} value={d.drill} maxLength={LIMITS.drill} className="ghost-field h-auto! resize-none px-3.5! py-3! text-[16px]! leading-snug!" onChange={(e) => set({ drill: e.target.value })} />
            </Field>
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

          <Field id={ids.coach} label="Your name, as they know you">
            <Input id={ids.coach} value={d.coach} maxLength={LIMITS.coach} autoComplete="name" autoCapitalize="words" className={FIELD} onChange={(e) => set({ coach: e.target.value })} />
          </Field>

          {!locked && (
            <details className="border-t" open={Boolean(d.other) || undefined}>
              <Summary>Compare with another shot</Summary>
              <Field id={ids.other} label="A shot you aren't working on" className="pt-1 pb-4">
                <Input id={ids.other} value={d.other} maxLength={LIMITS.shot} autoComplete="off" placeholder="Name it" className={FIELD} onChange={(e) => set({ other: e.target.value })} />
                <span className="text-[14px] leading-relaxed text-(--soft)">
                  You count {TEST_BALLS} of these as well, both times. If only the shot you coached goes up, that says more than one number can.
                </span>
              </Field>
            </details>
          )}
        </div>
      </div>

      <div className="sticky bottom-0 z-10 -mx-(--ghost-gutter) mt-auto flex gap-2.5 border-t bg-black px-(--ghost-gutter) pt-3 pb-[max(12px,env(safe-area-inset-bottom))]">
        <Button type="submit" className="h-14 flex-1 text-[12px]! sm:max-w-sm">
          {name ? `Save ${capital(name)}` : "Save"}
        </Button>
        <LinkButton variant="outline" href={from ? `#/p/${from.id}` : "#/players"} className="h-14">
          Cancel
        </LinkButton>
      </div>
    </form>
  );
}

function Part({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="flex min-w-0 flex-col gap-3.5">
      <h2 className="text-[21px] leading-tight">{title}</h2>
      {children}
    </section>
  );
}

function Field({ id, label, className, children }: { id: string; label: string; className?: string; children: ReactNode }) {
  return (
    <div className={cn("flex min-w-0 flex-col gap-2", className)}>
      <label htmlFor={id}>
        <Label>{label}</Label>
      </label>
      {children}
    </div>
  );
}
