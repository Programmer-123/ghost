"use client";

// Writing the lesson report and sending it. The coach adds a few words; the rest is already on their phone. What is
// shown is what is sent: the pages are drawn here, as they are typed, and nothing is uploaded.

import { useCallback, useEffect, useId, useMemo, useState, type ReactNode } from "react";
import { ArrowLeft, Send } from "lucide-react";
import { Segment, Segments } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { getBody } from "../swing/store";
import { DISPLAY, Label, LinkButton, MadeUp, SendBox } from "./bits";
import { Field, Part } from "./fix-fields";
import { sendFile } from "./picture";
import { LIMITS, TEST_BALLS, encode, nameless, putLesson, type Lesson, type Plan } from "./plan";
import { PARTS, PART_WORDS, has, lessonFor, starter, tidy, written, type PartId, type Sources } from "./report";
import { makeReport } from "./report-picture";
import { sampleLesson, sampleSwings } from "./sample-lesson";
import { urlOf } from "./stage";
import { getStill } from "./stills";
import { useCanShare, useLink } from "./use-page";
import { useMade } from "./use-stills";
import { coachName, planMessage, who } from "./words";

const AREA = "ghost-field h-auto! resize-none px-3.5! py-3! text-[16px]! leading-snug!";
/** How long to wait after a letter before drawing the pages again. */
const PAUSE_MS = 500;

/** The value once it has stopped changing. */
function useSettled<T>(value: T): T {
  const [settled, setSettled] = useState(value);
  useEffect(() => {
    const timer = window.setTimeout(() => setSettled(value), PAUSE_MS);
    return () => window.clearTimeout(timer);
  }, [value]);
  return settled;
}

/** Everything this phone has of the player's swing, or null while it is being read. */
function useSources(plan: Plan): Sources | null {
  const [src, setSrc] = useState<Sources | null>(null);
  useEffect(() => {
    let here = true;
    const made = sampleSwings(plan);
    void Promise.all([getBody(plan.id, "before"), getBody(plan.id, "after"), getStill(plan.id, "before"), getStill(plan.id, "after"), getStill(plan.id, "reply")]).then(
      ([a, b, before, after, reply]) => here && setSrc({ swings: { before: a ?? made.before, after: b ?? made.after }, stills: { before, after, reply } }),
    );
    return () => {
      here = false;
    };
    // The pictures change on other screens, never while this one is open.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [plan.id]);
  return src;
}

export function ReportScreen({ plan, now, onPlan }: { plan: Plan; now: number; onPlan: (p: Plan) => void }) {
  const src = useSources(plan);
  return src && <Writer plan={plan} src={src} now={now} onPlan={onPlan} />;
}

function Writer({ plan, src, now, onPlan }: { plan: Plan; src: Sources; now: number; onPlan: (p: Plan) => void }) {
  const [typed, setTyped] = useState<Lesson>(() => {
    const kept = lessonFor(plan, now);
    return written(plan, kept) ? kept : (sampleLesson(plan, kept.at) ?? kept);
  });
  const [out, setOut] = useState<ReadonlySet<PartId>>(() => new Set());
  const [photos, setPhotos] = useState(true);
  const [named, setNamed] = useState(true);
  const ids = { note: useId(), next: useId(), when: useId() };
  const link = useLink();
  const coarse = useCanShare();
  const settled = useSettled(typed);
  const lesson = useMemo(() => tidy(settled), [settled]);
  const there = has(plan, src);
  const set = (l: Partial<Lesson>) => setTyped({ ...typed, ...l, at: now });

  // Kept as it is written, so a phone that rings in the car park loses nothing.
  const keep = (l: Lesson) => {
    const said = tidy(l);
    if (!plan.sample && (written(plan, said) || plan.lessons)) onPlan(putLesson(plan, said));
  };

  // The pages say nothing of the lessons before, or of when this one was last kept, so keeping one doesn't redraw them.
  const shown = useMemo(() => (named ? plan : nameless(plan)), [plan, named]);
  const url = link("plan", encode(shown));
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const make = useCallback(() => makeReport(shown, lesson, src, { out, photos }, url), [url, lesson.note, lesson.next, lesson.when, src, out, photos]);
  const { made, fresh } = useMade(make);
  const ready = made && fresh && settled === typed ? made : null;
  const start = starter(plan);
  const picture = there.swing || there.drawing;
  const flip = (id: PartId) => setOut(new Set(out.has(id) ? [...out].filter((x) => x !== id) : [...out, id]));

  return (
    <>
      <div className="mx-auto grid w-full max-w-[1240px] flex-1 grid-cols-[minmax(0,1fr)] content-start gap-10 px-(--ghost-gutter) pt-2 pb-12 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] lg:gap-x-20">
        <div className="flex min-w-0 flex-col gap-9">
          <header className="flex flex-col gap-2">
            <a href={`#/p/${plan.id}`} className="ghost-inlineLink self-start">
              <ArrowLeft aria-hidden className="size-4" /> {who(plan)}
            </a>
            <h1 className={cn(DISPLAY, "text-[clamp(40px,11vw,64px)] leading-none text-balance")}>{plan.player ? `${plan.player}'s lesson.` : "Their lesson."}</h1>
            {plan.sample && <MadeUp className="mt-3" />}
          </header>

          <Part title={`What would you say to ${who(plan)}?`}>
            <Field id={ids.note} label="Your note">
              <textarea id={ids.note} rows={5} value={typed.note} maxLength={LIMITS.note} placeholder="What went well, and what to keep doing." className={AREA} onChange={(e) => set({ note: e.target.value })} onBlur={() => keep(typed)} />
            </Field>
            {!typed.note && start && (
              <Button variant="outline" onClick={() => set({ note: start })} className="self-start">
                Start it for me
              </Button>
            )}
            <Field id={ids.next} label="Until next time">
              <textarea id={ids.next} rows={3} value={typed.next} maxLength={LIMITS.drill} placeholder="What to practise, and how." className={AREA} onChange={(e) => set({ next: e.target.value })} onBlur={() => keep(typed)} />
            </Field>
            <Field id={ids.when} label="Next lesson">
              <input id={ids.when} value={typed.when} maxLength={LIMITS.when} autoComplete="off" placeholder="Tuesday 6 January, 6 pm" className="ghost-field h-12! px-3.5! text-[16px]!" onChange={(e) => set({ when: e.target.value })} onBlur={() => keep(typed)} />
            </Field>
          </Part>

          <Part title="What's in it">
            <ul className="flex flex-col">
              {PARTS.filter((id) => id !== "practise").map((id) => (
                <PartRow key={id} id={id} there={there[id]} on={!out.has(id)} onFlip={() => flip(id)}>
                  {missing(id, plan)}
                </PartRow>
              ))}
            </ul>
            {picture && !plan.sample && (
              <Either label="Their picture" on={photos} onPick={setPhotos} off="Only the lines">
                For anyone under 18, ask a parent before a picture of them goes anywhere.
              </Either>
            )}
            {plan.player && (
              <Either label="Their name on it" on={named} onPick={setNamed} off="Leave off">
                {!named && names(lesson, plan.player) && `You've written ${plan.player} in your own words. Take it out there too.`}
              </Either>
            )}
          </Part>
        </div>

        <div className="flex min-w-0 flex-col gap-9">
          <section aria-label="The report" className="flex flex-col gap-4">
            <Label>{made ? `What ${who(plan)} gets · ${made.pictures.length} ${made.pictures.length === 1 ? "page" : "pages"}` : fresh ? "No pages" : "Drawing the pages"}</Label>
            {fresh && !made && <p role="alert" className="text-[15px] leading-relaxed">The pages wouldn&apos;t draw on this phone. Leave a picture out, or close some other apps, and it tries again.</p>}
            <div className={cn("flex flex-col gap-4 transition-opacity", !ready && "opacity-60")}>
              {made?.pictures.map((p, i) => (
                // eslint-disable-next-line @next/next/no-img-element -- drawn on this phone, which no server can resize
                <img key={i} src={urlOf(p)} alt={`Page ${i + 1} of the report${i ? "" : `: ${who(plan)}'s name, their swing and their count`}`} className="h-auto w-full max-w-[460px] border" />
              ))}
            </div>
          </section>
          <section className="flex max-w-[460px] flex-col gap-4">
            <p className="text-[14px] leading-relaxed text-(--soft)">
              {coarse ? "Choose WhatsApp, then who it's for. It goes as a PDF." : "It saves as a PDF, ready to drop into WhatsApp or an email."} It&apos;s made here, and we never see it.
            </p>
            <Button variant="outline" disabled={!ready} onClick={() => ready && sendFile(...ready.pictures)} className="self-start">
              {coarse ? "Send it as pictures" : "Save it as pictures"}
            </Button>
          </section>
          <section className="flex max-w-[460px] flex-col gap-3.5">
            <h2 className="text-[21px] leading-tight">Then send the link they count from</h2>
            <SendBox text={planMessage(plan, url)} label="Send the plan" quiet />
            <p className="text-[14px] leading-relaxed text-(--soft)">The same link is behind the button in the report. This way it&apos;s in the chat too, for {coachName(plan) === plan.coach ? "you both" : "both of you"} to find.</p>
          </section>
        </div>
      </div>
      <div className="sticky bottom-0 z-10 border-t bg-black px-(--ghost-gutter) pt-3 pb-[max(12px,env(safe-area-inset-bottom))]">
        <div className="mx-auto w-full max-w-[1240px]">
          <Button
            disabled={!ready}
            onClick={() => {
              keep(typed);
              if (ready) void sendFile(ready.pdf);
            }}
            className="h-14 w-full text-[12px]! sm:max-w-md"
          >
            <Send aria-hidden /> {ready ? (coarse ? "Send the report" : "Save the report") : "Drawing the pages"}
          </Button>
        </div>
      </div>
    </>
  );
}

/** The name, as a word of its own, somewhere in what the coach typed. */
const names = (l: Lesson, player: string) => ` ${`${l.note} ${l.next}`.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ")} `.includes(` ${player.toLowerCase()} `);

/** Shown or not, with a line about it where one is needed. */
function Either({ label, on, onPick, off, children }: { label: string; on: boolean; onPick: (on: boolean) => void; off: string; children?: ReactNode }) {
  return (
    <div className="flex flex-col gap-2.5">
      <Label>{label}</Label>
      <Segments aria-label={label} className="[&>*]:flex-1">
        <Segment pressed={on} onClick={() => onPick(true)}>
          Show
        </Segment>
        <Segment pressed={!on} onClick={() => onPick(false)}>
          {off}
        </Segment>
      </Segments>
      {children && (
        <p role="status" className="text-[14px] leading-relaxed text-(--soft)">
          {children}
        </p>
      )}
    </div>
  );
}

/** What to do about a part there is nothing for yet. */
function missing(id: PartId, plan: Plan): ReactNode {
  const here = `#/p/${plan.id}`;
  if (id === "count") return plan.remote ? null : <LinkButton variant="outline" href={`${here}/count/first`}>Count {TEST_BALLS}</LinkButton>;
  if (id === "drawing") return <LinkButton variant="outline" href={`${here}/reply`}>Draw on it</LinkButton>;
  if (id === "swing") return <LinkButton variant="outline" href={`${here}/swing`}>Add videos</LinkButton>;
  return null; // the numbers come with the videos
}

function PartRow({ id, there, on, onFlip, children }: { id: PartId; there: boolean; on: boolean; onFlip: () => void; children: ReactNode }) {
  if (!there && !children) return null;
  return (
    <li className="flex min-h-[60px] items-center justify-between gap-4 border-t py-2 last:border-b">
      <span className={cn("min-w-0 text-[15.5px] leading-snug", !(there && on) && "text-(--soft)")}>{PART_WORDS[id]}</span>
      {there ? (
        <Button variant="outline" aria-pressed={on} aria-label={`${PART_WORDS[id]}: ${on ? "in the report" : "left out"}`} onClick={onFlip} className="w-[106px]">
          {on ? "In it" : "Left out"}
        </Button>
      ) : (
        children
      )}
    </li>
  );
}
