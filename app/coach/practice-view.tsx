"use client";

// Practice between lessons, on both phones: what the player does next and why, and the coach's say over it.

import { useEffect, useId, useState } from "react";
import { Tag } from "@/components/ghost/blocks";
import { Button, Input } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { Aim, Label, LinkButton, SendBox } from "./bits";
import { libraryOf } from "./cues";
import { drillNow, drillsIn, others, type Drill } from "./drills";
import { useCards } from "./faults";
import { FIELD } from "./fix-fields";
import { LIMITS, PRACTICE_BALLS, TEST_BALLS, clean, clock, encode, type Plan } from "./plan";
import { AS_SET, STEPS, practiceNow, setStep, type Now, type Step } from "./practice";
import { coachWhy, drillMessage, forCoach, stepAim, stepMessage, stepWords, toldNow, whyWords } from "./practice-words";
import { useLink } from "./use-page";
import { who } from "./words";

/** The player's next practice, start to finish. */
export function NextPractice({ plan, now }: { plan: Plan; now: Now }) {
  const { name, how } = toldNow(plan, now);
  const aim = stepAim(plan, now.step);
  const rows: [string, string][] = [
    plan.drill ? ["Drill", plan.drill] : ["Start", "10 easy balls, thinking only of the words at the top."],
    ["Then", `30 balls like this. ${how}`],
    ["Count", `The next ${PRACTICE_BALLS}, done the same way.`],
  ];
  return (
    <section className="flex flex-col gap-4">
      <div className="flex flex-col gap-1.5">
        <h2 className={cn(mono.label, "text-muted-foreground")}>Your next practice</h2>
        <p className="text-[clamp(24px,6.4vw,30px)] leading-[1.15] text-balance text-(--ghost)">{name}</p>
        <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">{whyWords(plan, now)}</p>
      </div>
      <Aim plan={{ ...plan, aim }} />
      <Rows rows={rows} />
      <p className="text-[14px] leading-relaxed text-(--soft)">Do it on two different days this week. If something hurts, stop and tell your coach.</p>
    </section>
  );
}

function Rows({ rows }: { rows: [string, string][] }) {
  return (
    <dl className="flex flex-col">
      {rows.map(([k, v]) => (
        <div key={k} className="grid grid-cols-[72px_1fr] items-baseline gap-3 border-t py-3 last:border-b">
          <dt className={cn(mono.label, "text-muted-foreground")}>{k}</dt>
          <dd className="text-[15px] leading-relaxed text-pretty">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

/** The coach's say: where the player is, why, and any step they'd rather have. */
export function PracticeSteps({ plan, onPlan }: { plan: Plan; onPlan: (p: Plan) => void }) {
  const now = practiceNow(plan);
  const link = useLink();
  const [picked, setPicked] = useState<Step | null>(null);
  const [saved, setSaved] = useState<"step" | "drill" | null>(null);
  const drills = useDrills(plan);
  if (!plan.practice) {
    return (
      <Shell>
        <p className="text-[15px] leading-relaxed text-(--soft)">{who(plan)} counts {PRACTICE_BALLS} the same way each time. It can change with their counts instead: easier, harder or more varied. You can always pick.</p>
        <Button variant="outline" className="self-start" onClick={() => onPlan({ ...plan, practice: { at: clock(), step: AS_SET } })}>
          Let their counts change it
        </Button>
      </Shell>
    );
  }
  if (!now) return null;
  const told = toldNow(plan, now);
  const asks = now.why.startsWith("ask");
  return (
    <Shell>
      <div className="flex flex-col gap-1.5">
        <p className="flex flex-wrap items-baseline gap-x-3 gap-y-1 text-[21px] leading-tight">
          {forCoach(plan, now.step)} {now.why === "held" ? <Tag tone="plain">HELD</Tag> : asks ? <Tag tone="plain">YOUR CALL</Tag> : null}
        </p>
        <p className="text-[15px] leading-relaxed text-pretty text-(--soft)">{told.how}</p>
        <p className="text-[15px] leading-relaxed text-pretty text-(--soft)">{coachWhy(plan, now)}</p>
      </div>
      {saved && picked === null && <SendBox text={(saved === "drill" ? drillMessage : stepMessage)(plan, link("plan", encode(plan)))} label={`Send it to ${who(plan)}`} />}
      {picked === null ? (
        <div className="flex flex-wrap gap-2">
          <Button variant="outline" onClick={() => setPicked(now.step)}>
            Change it
          </Button>
          {now.why === "ask-done" && (
            <LinkButton variant="outline" href={`#/new/${plan.id}`}>
              Set the next fix
            </LinkButton>
          )}
        </div>
      ) : (
        <Pick
          plan={plan}
          step={picked}
          from={drills.now}
          onStep={setPicked}
          onCancel={() => setPicked(null)}
          onSave={(hold, own) => {
            onPlan(setStep(plan, clock(), picked, { hold, own }));
            setPicked(null);
            setSaved("step");
          }}
        />
      )}
      {picked === null && now.why !== "ask-done" && (
        <Drills
          others={drills.others}
          open={asks}
          onUse={(drill) => {
            // Back with the coach: the step starts again with the new drill, so its counts are the ones that decide.
            const next = { ...plan, drill };
            onPlan(asks ? setStep(next, clock(), now.step, { hold: false, own: plan.practice?.step === now.step ? (plan.practice.own ?? "") : "" }) : next);
            setSaved("drill");
          }}
        />
      )}
      <details className="text-[14px] leading-relaxed text-(--soft)">
        <summary className="cursor-pointer py-1.5">How it moves</summary>
        <p>Two practice counts on different days decide. 70% in or more, and it gets harder. 35% or less, and it gets easier. In between, it stays, and after four counts it comes back to you. The first count and the re-test are always {TEST_BALLS} at your target.</p>
        <p className="pt-2">These numbers are our starting point. No study says which share teaches best, and we haven&apos;t shown yet that practice that changes beats practice that doesn&apos;t. You know the player: overrule it whenever you like.</p>
      </details>
    </Shell>
  );
}

/** The drills for this player's fix, once they are read: the one they have, if it's from the list, and the others. */
function useDrills(plan: Plan): { now: Drill | undefined; others: readonly Drill[] } {
  const cards = useCards(plan.aim);
  const library = libraryOf(plan.aim);
  const { hand } = plan;
  const [read, setRead] = useState<{ library: string; hand: Plan["hand"]; all: readonly Drill[] } | null>(null);
  useEffect(() => {
    if (!library) return;
    let here = true;
    drillsIn(library, hand).catch(() => []).then((all) => here && setRead({ library, hand, all }));
    return () => {
      here = false;
    };
  }, [library, hand]);
  const all = read?.library === library && read.hand === hand ? read.all : [];
  return { now: drillNow(all, plan), others: cards ? others(all, plan, cards) : [] };
}

/** Another way to practise the same fix, one tap each. */
function Drills({ others: list, open, onUse }: { others: readonly Drill[]; open: boolean; onUse: (drill: string) => void }) {
  if (list.length === 0) return null;
  return (
    <details open={open || undefined} className="border-t pt-1">
      <summary className="cursor-pointer py-2.5 text-[15.5px]">Try another drill for this fix</summary>
      <p className="pb-2 text-[14px] leading-relaxed text-(--soft)">Drills coaches teach, in our words. No coach has checked these for us, so read one before you use it.</p>
      <ul className="flex flex-col">
        {list.map((d) => (
          <li key={d.drill} className="flex flex-col items-start gap-2.5 border-t py-3.5">
            <p className="text-[15px] leading-relaxed text-pretty">{d.drill}</p>
            <Button variant="outline" aria-label={`Use this drill: ${d.drill}`} onClick={() => onUse(d.drill)}>
              Use this
            </Button>
          </li>
        ))}
      </ul>
    </details>
  );
}

function Shell({ children }: { children: React.ReactNode }) {
  return (
    <section aria-label="Practice between lessons" className="flex flex-col gap-4">
      <Label>Practice between lessons</Label>
      {children}
    </section>
  );
}

function Pick({ plan, step, from, onStep, onCancel, onSave }: { plan: Plan; step: Step; /** The drill they have, when it's from the list. */ from: Drill | undefined; onStep: (s: Step) => void; onCancel: () => void; onSave: (hold: boolean, own: string) => void }) {
  const [hold, setHold] = useState(Boolean(plan.practice?.hold));
  const [own, setOwn] = useState(plan.practice?.own ?? "");
  const id = useId();
  // Only what goes with the drill they have: "a little faster" means nothing without it.
  const way = step === 0 ? from?.easier : step === 4 ? from?.harder : "";
  return (
    <form
      className="flex flex-col gap-4"
      onSubmit={(e) => {
        e.preventDefault();
        onSave(hold, clean(own, LIMITS.step));
      }}
    >
      <fieldset className="flex flex-col">
        <legend className="pb-2 text-[15px]">{`${who(plan)}'s next practice, easiest first`}</legend>
        {STEPS.map((s) => (
          <label key={s} className="flex min-h-11 cursor-pointer items-start gap-3 border-t py-3 last:border-b">
            <input type="radio" name={`${id}-step`} checked={s === step} onChange={() => { onStep(s); setOwn(""); }} className="mt-1 size-4 shrink-0 accent-(--ghost)" />
            <span className="flex min-w-0 flex-col gap-0.5">
              <span className="text-[15.5px]">{forCoach(plan, s)}</span>
              <span className="text-[14px] leading-relaxed text-(--soft)">{stepWords(plan, s).how}</span>
            </span>
          </label>
        ))}
      </fieldset>
      <div className="flex flex-col gap-2">
        <label htmlFor={`${id}-own`} className="text-[15px]">Say it your way, if you like</label>
        <Input id={`${id}-own`} value={own} maxLength={LIMITS.step} autoComplete="off" placeholder={stepWords(plan, step).how} className={FIELD} onChange={(e) => setOwn(e.target.value)} />
        {way && own !== way && (
          <button type="button" onClick={() => setOwn(way)} className="min-h-11 py-1.5 text-left text-[14px] leading-relaxed text-(--soft) hover:text-foreground">
            From their drill: {way} <span className="text-(--ghost)">Use it</span>
          </button>
        )}
      </div>
      <label className="flex min-h-11 cursor-pointer items-center gap-3 text-[15px]">
        <input type="checkbox" checked={hold} onChange={(e) => setHold(e.target.checked)} className="size-4 shrink-0 accent-(--ghost)" />
        Keep them on this one, whatever they count
      </label>
      <div className="flex gap-2">
        <Button type="submit">Save</Button>
        <Button type="button" variant="outline" onClick={onCancel}>
          Cancel
        </Button>
      </div>
    </form>
  );
}
