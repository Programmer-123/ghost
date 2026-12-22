"use client";

// Writing the lesson report and sending it. The coach adds a few words; the rest is already on their phone. What is
// shown is what is sent: the pages are drawn here, as they are typed, and nothing is uploaded.

import { useCallback, useEffect, useId, useMemo, useRef, useState, type ReactNode } from "react";
import { ArrowLeft, Check, Plus, Send } from "lucide-react";
import { Segment, Segments, Summary } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import type { MetricId } from "../swing/measure";
import { getBody } from "../swing/store";
import { DISPLAY, Label, LinkButton, MadeUp, SendBox } from "./bits";
import { FirstDetails } from "./by";
import { Field, Part } from "./fix-fields";
import { sendFile, sharesPdf } from "./picture";
import { LIMITS, TEST_BALLS, encode, lessonOn, putLesson, type Lesson, type Plan } from "./plan";
import { LEADS, flat, has, lessonFor, measured, names, pickerAt, pictured, shapeOf, tidy, written, type PartId, type Shape, type Sources } from "./report";
import { choiceWords, makeReport } from "./report-picture";
import { sampleLesson, sampleSwings } from "./sample-lesson";
import { forget, urlOf } from "./stage";
import { getStill } from "./stills";
import { useLink } from "./use-page";
import { useMade, usePhoto } from "./use-stills";
import { planMessage, who } from "./words";

const AREA = "ghost-field h-auto! resize-none px-3.5! py-3! text-[16px]! leading-snug! [field-sizing:content]";
const SMALL = "text-[14px] leading-relaxed text-(--soft)";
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

/** Keeps the lesson as it is written: on a pause, and when the phone is locked, the page is left or the app is closed. */
function useKeptLesson(plan: Plan, typed: Lesson, settled: Lesson, onPlan: (p: Plan) => void) {
  // The drill as it was when the page opened, since the homework typed here takes its place.
  const [was] = useState({ drill: plan.drill, had: Boolean(lessonOn(plan, typed.at)) });
  const keep = useRef(() => {});
  useEffect(() => {
    keep.current = () => {
      if (plan.sample) return;
      const said = tidy(typed);
      const kept = lessonOn(plan, said.at);
      const worth = written(was.had ? "" : was.drill, said);
      if (!worth && !kept) return;
      if (kept && worth && kept.note === said.note && kept.next === said.next && kept.when === said.when) return;
      const next = putLesson(plan, worth ? said : { ...said, next: "" });
      const newest = !plan.lessons?.some((l) => l.at > said.at);
      onPlan({ ...next, drill: !newest ? plan.drill : worth && said.next ? said.next : was.drill });
    };
  });
  useEffect(() => keep.current(), [settled]);
  useEffect(() => {
    const flush = () => keep.current();
    document.addEventListener("visibilitychange", flush);
    window.addEventListener("pagehide", flush);
    return () => {
      document.removeEventListener("visibilitychange", flush);
      window.removeEventListener("pagehide", flush);
      flush();
    };
  }, []);
}

export function ReportScreen({ plan, now, at, onPlan }: { plan: Plan; now: number; /** A lesson from before, to send again. */ at?: number; onPlan: (p: Plan) => void }) {
  const src = useSources(plan);
  const photo = usePhoto(Boolean(plan.by));
  return src && photo !== undefined && <Writer plan={plan} src={src} photo={photo} now={now} at={at} onPlan={onPlan} />;
}

function Writer({ plan, src, photo, now, at, onPlan }: { plan: Plan; src: Sources; photo: Blob | null; now: number; at?: number; onPlan: (p: Plan) => void }) {
  const [typed, setTyped] = useState<Lesson>(() => {
    const old = at === undefined ? undefined : plan.lessons?.find((l) => l.at === at);
    if (old) return old;
    const today = lessonFor(plan, now);
    return lessonOn(plan, now) ? today : (sampleLesson(plan, today.at) ?? today);
  });
  const [out, setOut] = useState<ReadonlySet<PartId>>(() => new Set());
  const [photos, setPhotos] = useState(true);
  const [picked, setPicked] = useState<MetricId | null>(null);
  const ids = { note: useId(), next: useId(), when: useId() };
  const noteBox = useRef<HTMLTextAreaElement>(null);
  const pages = useRef<HTMLElement>(null);
  const link = useLink();
  const [phone] = useState(sharesPdf);
  const settled = useSettled(typed);
  const lesson = useMemo(() => tidy(settled), [settled]);
  useKeptLesson(plan, typed, settled, onPlan);

  const real = useMemo(() => measured(src.swings), [src]);
  const top = real.find((c) => c.id === picked) ?? null;
  const shape = shapeOf(src, photos);
  const there = has(plan, src, photos);
  const named = !plan.nameOff;
  const set = (l: Partial<Lesson>) => setTyped({ ...typed, ...l });
  const flip = (id: PartId) => setOut(new Set(out.has(id) ? [...out].filter((x) => x !== id) : [...out, id]));

  /** A line of the note started for them, with the cursor after it. */
  const lead = (words: string) => {
    const note = `${typed.note.trimEnd()}${typed.note.trim() ? "\n" : ""}${words}: `;
    if (note.length > LIMITS.note) return;
    set({ note });
    requestAnimationFrame(() => {
      noteBox.current?.focus();
      noteBox.current?.setSelectionRange(note.length, note.length);
    });
  };

  // The plan as its link has it, with the homework in it: the same before and after that is kept, so keeping a lesson
  // doesn't draw the pages again.
  const code = encode({ ...plan, drill: lesson.next || plan.drill });
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const make = useCallback((stale: () => boolean) => makeReport(plan, lesson, src, { out, photos, named, top, photo }, (c) => link("plan", c), stale), [code, lesson.at, lesson.note, lesson.next, lesson.when, src, out, photos, named, top, photo]);
  const { made, fresh } = useMade(make);
  const ready = made && fresh && settled === typed ? made : null;
  useEffect(() => () => made?.pages.forEach(forget), [made]);

  const player = who(plan);
  const send = ready ? (phone ? "Send the report" : "Save the report") : fresh && !made ? "No pages to send" : "Drawing the pages";
  return (
    <>
      <div className="mx-auto grid w-full max-w-[1240px] flex-1 grid-cols-[minmax(0,1fr)] content-start gap-10 px-(--ghost-gutter) pt-2 pb-12 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] lg:gap-x-20">
        <div className="flex min-w-0 flex-col gap-9">
          <header className="flex flex-col gap-2">
            <a href={`#/p/${plan.id}`} className="ghost-inlineLink self-start">
              <ArrowLeft aria-hidden className="size-4" /> {player}
            </a>
            <h1 className={cn(DISPLAY, "text-[clamp(40px,11vw,64px)] leading-none text-balance")}>{plan.player ? `${plan.player}'s lesson.` : "Their lesson."}</h1>
            <FirstDetails plan={plan} photo={photo} from="report" />
            {plan.sample && <MadeUp className="mt-3" />}
          </header>

          <Part title={`What would you say to ${player}?`}>
            <Field id={ids.note} label="Your note">
              <textarea ref={noteBox} id={ids.note} rows={5} value={typed.note} maxLength={LIMITS.note} placeholder="In your own words." className={AREA} onChange={(e) => set({ note: e.target.value })} />
            </Field>
            <div role="group" aria-label="Start a line" className="flex flex-wrap gap-2">
              {LEADS.filter((l) => !typed.note.toLowerCase().includes(`${l.toLowerCase()}:`)).map((l) => (
                <Button key={l} variant="outline" onClick={() => lead(l)}>
                  <Plus aria-hidden /> {l}
                </Button>
              ))}
            </div>
            <Field id={ids.next} label="What to practise until next time">
              <textarea id={ids.next} rows={3} value={typed.next} maxLength={LIMITS.drill} placeholder="What to do, and how." className={AREA} onChange={(e) => set({ next: e.target.value })} />
            </Field>
            <Field id={ids.when} label="Next lesson (optional)">
              <input id={ids.when} type="datetime-local" step={300} min={pickerAt(now, 0, 0)} value={/T/.test(typed.when) ? typed.when : ""} className="ghost-field h-12! appearance-none px-3.5! text-[16px]! [color-scheme:dark]" onChange={(e) => set({ when: e.target.value })} />
            </Field>
          </Part>

          <Part title="What's in it">
            <ul className="flex flex-col">
              <PartRow id="swing" words={swingWords(shape)} there={there.swing} on={!out.has("swing")} onFlip={flip} missing={<LinkButton variant="outline" href={`#/p/${plan.id}/swing`}>Add videos</LinkButton>}>
                {shape?.kind === "both" && shape.lines && (
                  real.length ? (
                    <fieldset className="flex flex-col">
                      <legend className={cn(SMALL, "pb-1")}>A number under it, if it matches what you see. The body check is new, so it starts without one.</legend>
                      {[{ id: null, words: "No number" }, ...real.map((c) => ({ id: c.id, words: choiceWords(c) }))].map((c) => (
                        <label key={c.words} className="flex min-h-11 cursor-pointer items-center gap-3 text-[15px]">
                          <input type="radio" name={`${ids.note}-number`} checked={c.id === (top?.id ?? null)} onChange={() => setPicked(c.id)} className="size-4 shrink-0 accent-(--foreground)" />
                          {c.words}
                        </label>
                      ))}
                    </fieldset>
                  ) : (
                    <p className={SMALL}>No number under it. Nothing at the hit moved by more than their swings normally vary.</p>
                  )
                )}
              </PartRow>
              <PartRow id="count" words="The count" there={there.count} on={!out.has("count")} onFlip={flip} missing={!plan.remote && <LinkButton variant="outline" href={`#/p/${plan.id}/count/first`}>Count {TEST_BALLS}</LinkButton>}>
                {flat(plan) && <p className={SMALL}>It hasn&apos;t clearly gone up. Say why in your note, or leave it out.</p>}
              </PartRow>
              <PartRow id="drawing" words="Your drawing on their video" there={there.drawing} on={!out.has("drawing")} onFlip={flip} missing={photos && <LinkButton variant="outline" href={`#/p/${plan.id}/reply`}>Draw on it</LinkButton>} />
            </ul>
            {pictured(src) && (
              <Either label="Their picture" on={photos} onPick={setPhotos} off="Only the lines">
                For anyone under 18, ask a parent before a picture of them goes anywhere.
              </Either>
            )}
            {plan.player && (
              <Either label="Their name on it" on={named} onPick={(on) => onPlan({ ...plan, nameOff: on ? undefined : true })} off="Leave off">
                {!named && `${names(plan, lesson) ? "Their name is still in your own words. Take it out there too. " : ""}The button to count is left out as well, because its link has their name in it.`}
              </Either>
            )}
          </Part>
        </div>

        <div className="flex min-w-0 flex-col gap-9">
          <section ref={pages} aria-label="The report" className="flex scroll-mt-4 flex-col gap-4">
            <Label>{made ? `What ${player} gets · ${made.pages.length} ${made.pages.length === 1 ? "page" : "pages"}` : fresh ? "No pages" : "Drawing the pages"}</Label>
            {fresh && !made && <p role="alert" className="text-[15px] leading-relaxed">The pages wouldn&apos;t draw on this phone. Leave a picture out, or close some other apps, and it tries again.</p>}
            <div className={cn("flex flex-col gap-4 transition-opacity", !ready && "opacity-60")}>
              {made?.pages.map((p, i) => (
                // eslint-disable-next-line @next/next/no-img-element -- drawn on this phone, which no server can resize
                <img key={i} src={urlOf(p)} alt={i ? `Page ${i + 1} of the report` : `Page 1 of the report, with ${plan.player && named ? `${plan.player}'s name, ` : ""}the one thing and your note`} className="h-auto w-full max-w-[460px] border" />
              ))}
            </div>
          </section>
          <section className="flex max-w-[460px] flex-col gap-4">
            <p className={SMALL}>
              {phone ? "It goes as a PDF. Choose WhatsApp, then who it's for." : "It saves as a PDF, ready to drop into WhatsApp or an email."} It&apos;s made on this {phone ? "phone" : "computer"}, and we never see it.
            </p>
            <details>
              <Summary>Other ways to send it</Summary>
              <div className="flex flex-col gap-6 pt-3">
                <Button variant="outline" disabled={!ready} onClick={() => ready && void sendFile(...ready.pictures)} className="self-start">
                  {phone ? "Send it as pictures" : "Save it as pictures"}
                </Button>
                {/* The pictures have no button on them, so the link has to be in the chat. */}
                <div className="flex flex-col gap-3">
                  <p className={SMALL}>The pictures have no button to tap, so send this link too.</p>
                  <SendBox text={planMessage(plan, link("plan", code))} label="Send the link" quiet />
                </div>
              </div>
            </details>
          </section>
        </div>
      </div>
      <div className="sticky bottom-0 z-10 border-t bg-black">
        <div className="mx-auto flex w-full max-w-[1240px] items-center gap-3 px-(--ghost-gutter) pt-3 pb-[max(12px,env(safe-area-inset-bottom))] lg:justify-end">
          {made && (
            <button type="button" aria-label="See the pages" onClick={() => pages.current?.scrollIntoView()} className="h-14 w-10 shrink-0 overflow-hidden border border-(--line-strong) lg:hidden">
              {/* eslint-disable-next-line @next/next/no-img-element -- as above */}
              <img src={urlOf(made.pages[0])} alt="" className="h-full w-full object-cover object-top" />
            </button>
          )}
          <Button disabled={!ready} onClick={() => ready && void sendFile(ready.pdf)} className="h-14 flex-1 text-[12px]! lg:max-w-[460px]">
            <Send aria-hidden /> {send}
          </Button>
        </div>
      </div>
    </>
  );
}

const swingWords = (shape: Shape | null) => (shape?.kind === "one" ? "Their swing at the hit, and where they start from" : "The swing, before and after");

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
        <p role="status" className={SMALL}>
          {children}
        </p>
      )}
    </div>
  );
}

/** A part to tick, and what can be chosen about it. With nothing to show for it, the way to add it instead. */
function PartRow({ id, words, there, on, onFlip, missing, children }: { id: PartId; words: string; there: boolean; on: boolean; onFlip: (id: PartId) => void; missing?: ReactNode; children?: ReactNode }) {
  if (!there) {
    return missing ? (
      <li className="flex min-h-[60px] items-center justify-between gap-4 border-t py-2 last:border-b">
        <span className="min-w-0 text-[15.5px] leading-snug text-(--soft)">{words}</span>
        {missing}
      </li>
    ) : null;
  }
  return (
    <li className="border-t last:border-b">
      <label className="flex min-h-[60px] cursor-pointer items-center gap-3.5 py-2">
        <input type="checkbox" checked={on} onChange={() => onFlip(id)} className="peer sr-only" />
        <span aria-hidden className={cn("grid size-6 shrink-0 place-items-center border peer-focus-visible:outline peer-focus-visible:outline-offset-3 peer-focus-visible:outline-foreground", on ? "border-foreground bg-foreground text-black" : "border-(--line-strong)")}>
          {on && <Check className="size-4" strokeWidth={2.5} />}
        </span>
        <span className={cn("min-w-0 text-[15.5px] leading-snug", !on && "text-(--soft)")}>{words}</span>
      </label>
      {on && children && <div className="pb-4 pl-[38px]">{children}</div>}
    </li>
  );
}
