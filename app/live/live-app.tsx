"use client";

// Practise with live cues: the phone stands beside the player, watches each swing and says one thing, seldom. The
// coach sets the one thing here and sends it as a link, or the player sets it for themselves. Everything happens on
// this phone: the camera picture is read and thrown away, and the microphone is never asked for.

import { useEffect, useRef, useState, type ReactNode } from "react";
import { ArrowLeft, Volume2 } from "lucide-react";
import { Segment, Segments, Summary as Disclosure, Tag } from "@/components/ghost/blocks";
import { Button, Input } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { DISPLAY, Label, LinkButton, SendBox } from "../coach/bits";
import { Back } from "../coach/menu";
import { ago } from "../coach/words";
import { GHOST_COLOUR, YOU_COLOUR } from "../ghost/colours";
import { storedHook, useWakeLock } from "../ghost/target/on-court";
import { show } from "../swing/compare";
import { metric } from "../swing/measure";
import { Eyes, EyesError, SLOWEST_FPS, loadEyes, openCamera, type Trouble } from "./eyes";
import { QUIET, Session, WITH_CUES, type Phase, type Result, type Say } from "./session";
import { CHOICES, KEPT_KEY, LIMITS, START, choiceOf, encodeSetup, lastTime, parseMemory, type Past, type Setup } from "./setup";
import { Asking, STAND_WORDS, standing, type Stand } from "./stand";
import { Voice } from "./voice";
import { BEGIN, MOVED, TROUBLE, heard, type Heard } from "./words";

const useMemory = storedHook(KEPT_KEY, parseMemory);
type Problem = Trouble | "slow" | "ended";
type Finished = { result: Result; checks: boolean[]; fps: number; took: number; before: Past | undefined };

const Testing = () => <Tag className="self-start">NEW · BEING TESTED</Tag>;

/** Where leaving goes: the players for a coach, the front page for anyone else. */
type Out = { href: string; label: string };

export function LiveApp({ linked: link, back }: { linked?: Setup; back: Out }) {
  const [linked] = useState(link); // read once: the page above may draw again in the middle of a practice
  const [memory, setMemory] = useMemory();
  const [draft, setDraft] = useState<Setup | null>(null);
  const [step, setStep] = useState<"setup" | "place" | "run">(linked ? "place" : "setup");
  const [facing, setFacing] = useState<"user" | "environment">("user");
  const [problem, setProblem] = useState<Problem | null>(null);
  const [finished, setFinished] = useState<Finished | null>(null);
  const [voice] = useState(() => new Voice());
  const setup = draft ?? linked ?? memory.setup ?? START;

  useEffect(() => () => voice.stop(), [voice]);
  // Each step is a new screen, and starts at its top. The first stays where it is.
  const screen = finished ? "end" : step, shown = useRef(screen);
  useEffect(() => {
    if (shown.current !== screen) window.scrollTo(0, 0);
    shown.current = screen;
  }, [screen]);

  if (finished) return <Outcome back={back} setup={setup} f={finished} onAgain={() => { setFinished(null); setStep("place"); }} />;
  if (step === "run") {
    return (
      <Running
        setup={setup}
        voice={voice}
        facing={facing}
        onStop={(why) => {
          setProblem(why);
          setStep("place");
        }}
        onDone={(done) => {
          const { result: r } = done;
          setFinished({ ...done, before: lastTime(memory, setup) });
          setStep("place");
          if (r.before === null || r.after === null) return;
          const past: Past = { at: Date.now(), what: setup.what, way: setup.way, hand: setup.hand, before: r.before, after: r.after, real: r.real };
          setMemory({ setup, past: [...memory.past, past].slice(-30) });
        }}
      />
    );
  }
  if (step === "setup") {
    return <SetUp back={back} setup={setup} onSetup={(s) => { setDraft(s); setMemory({ ...memory, setup: s }); }} onNext={() => setStep("place")} past={memory.past.length > 0} onForget={() => { setDraft(null); setMemory({ setup: null, past: [] }); }} />;
  }
  return (
    <Place
      setup={setup}
      linked={Boolean(linked)}
      voice={voice}
      facing={facing}
      onFacing={setFacing}
      onHand={(hand) => setDraft({ ...setup, hand })}
      problem={problem}
      onBack={linked ? undefined : () => setStep("setup")}
      onStart={() => {
        voice.wake();
        setProblem(null);
        setStep("run");
      }}
    />
  );
}

/** `only` = what it shows is nowhere else, so site/offline leaves the page alone until they move on. */
const Page = ({ children, only }: { children: ReactNode; only?: boolean }) => <div data-only-here={only ? "" : undefined} className="mx-auto flex w-full max-w-[640px] flex-1 flex-col gap-8 px-(--ghost-gutter) pt-6 pb-16">{children}</div>;
const Title = ({ children }: { children: ReactNode }) => <h1 className={cn(DISPLAY, "text-[clamp(40px,11.5vw,64px)] leading-[1.02] text-balance")}>{children}</h1>;
const Says = ({ children, className }: { children: ReactNode; className?: string }) => <p className={cn("ghost-voice text-[34px] leading-tight text-balance break-words", className)} style={{ color: GHOST_COLOUR }}>{children}</p>;

// ---- what to listen for -------------------------------------------------------------------------------------------

function SetUp({ back, setup, onSetup, onNext, past, onForget }: { back: Out; setup: Setup; onSetup: (s: Setup) => void; onNext: () => void; past: boolean; onForget: () => void }) {
  const [sending, setSending] = useState(false);
  const chosen = choiceOf(setup), cue = setup.cue.trim() || chosen.cue;
  const clean = { ...setup, cue };
  return (
    <Page>
      <Back href={back.href} className="-mt-4 -mb-4">{back.label}</Back>
      <div className="flex flex-col gap-4">
        <Testing />
        <Title>One cue, while they swing.</Title>
        <p className="text-[16px] leading-relaxed text-pretty text-(--soft)">Stand the phone up side on. It watches each swing and says one thing, only now and then. Set it here, then use it yourself or send it to a player.</p>
      </div>
      <fieldset className="flex flex-col gap-3">
        <legend className="mb-3"><Label>What should change</Label></legend>
        <Segments vertical aria-label="What should change">
          {CHOICES.map((c) => (
            <Segment key={c.title} pressed={c === chosen} onClick={() => { onSetup({ ...setup, what: c.what, way: c.way, cue: setup.cue === chosen.cue ? c.cue : setup.cue }); setSending(false); }} className="min-h-13 justify-start! text-left whitespace-normal!">
              {c.title}
            </Segment>
          ))}
        </Segments>
        <p className="text-[14px] leading-relaxed text-(--soft)">{setup.what === "knee" ? "The knee is harder to see than the lean. In our tests the phone could read it on fewer than half the swings, so this one takes more of them." : "Only these for now. They're what one phone beside you can see well enough."}</p>
      </fieldset>
      <label className="flex flex-col gap-2">
        <Label>What the phone says</Label>
        <Input value={setup.cue} maxLength={LIMITS.cue} placeholder={chosen.cue} onChange={(e) => onSetup({ ...setup, cue: e.target.value })} className="h-12 px-3 text-[16px]!" />
      </label>
      <Hand setup={setup} onHand={(hand) => onSetup({ ...setup, hand })} label="They play" />
      <div className="flex flex-col gap-2.5 sm:flex-row">
        <Button onClick={() => { onSetup(clean); onNext(); }} className="h-14 sm:flex-1">Use it on this phone</Button>
        <Button variant="outline" aria-expanded={sending} onClick={() => setSending(!sending)} className="h-14 sm:flex-1">Send it to a player</Button>
      </div>
      {sending && (
        <section className="flex flex-col gap-4 border-t pt-6">
          <label className="flex flex-col gap-2">
            <Label>Your name, so they know who set it</Label>
            <Input value={setup.from} maxLength={LIMITS.from} onChange={(e) => onSetup({ ...setup, from: e.target.value })} className="h-12 px-3 text-[16px]!" />
          </label>
          <SendBox text={`Practise this with your phone beside you: "${cue}" It watches your swing and tells you now and then. Nothing is recorded. ${window.location.origin}${window.location.pathname}#live=${encodeSetup(clean)}`} label="Send it" />
        </section>
      )}
      <How />
      {past && <Button variant="ghost" onClick={onForget} className="self-start px-0!">Clear the practices kept on this phone</Button>}
    </Page>
  );
}

function Hand({ setup, onHand, label }: { setup: Setup; onHand: (h: Setup["hand"]) => void; label: string }) {
  return (
    <div className="flex flex-col gap-2">
      <Label>{label}</Label>
      <Segments aria-label={label}>
        {(["right", "left"] as const).map((h) => <Segment key={h} pressed={setup.hand === h} onClick={() => onHand(h)}>{h}-handed</Segment>)}
      </Segments>
    </div>
  );
}

// ---- standing the phone up ----------------------------------------------------------------------------------------

type PlaceProps = { setup: Setup; linked: boolean; voice: Voice; facing: "user" | "environment"; onFacing: (f: "user" | "environment") => void; onHand: (h: Setup["hand"]) => void; problem: Problem | null; onBack?: () => void; onStart: () => void };

function Place({ setup, linked, voice, facing, onFacing, onHand, problem, onBack, onStart }: PlaceProps) {
  const [tried, setTried] = useState<"spoke" | "beeped" | null>(null);
  const hear = () => {
    voice.wake();
    voice.say("cue", setup.cue);
    setTried(voice.speaks ? "spoke" : "beeped");
  };
  const steps: [string, string][] = [
    ["Phone", "Side on to you, propped up and level, about 3 to 5 metres away. All of you in the picture, feet too. Off the line of the ball."],
    ["You", "Nobody else in the picture. The same shot each time. With a ball or without."],
    ["Then", `${QUIET.want} quiet swings, ${WITH_CUES} with cues, ${QUIET.want} quiet again. Two notes going up means that's it. One low note is your cue.`],
    ["Ask", "Hold your other hand above your head for a second to hear how the last few were."],
  ];
  return (
    <Page>
      {onBack && <button type="button" onClick={onBack} className="ghost-inlineLink self-start"><ArrowLeft aria-hidden className="size-4" /> Change it</button>}
      {problem && (
        <div role="alert" className="flex flex-col gap-2 border border-(--line-strong) p-5">
          <h2 className="text-[19px] leading-snug">{TROUBLE[problem].title}</h2>
          <p className="text-[15px] leading-relaxed text-(--soft)">{TROUBLE[problem].words}</p>
        </div>
      )}
      <div className="flex flex-col gap-4">
        <Testing />
        {linked && <Label>{setup.from ? `From ${setup.from}` : "From your coach"}</Label>}
        <h1 className="sr-only">Practise with live cues</h1>
        <Says className="text-[clamp(42px,12vw,64px)] leading-[1.02]">{setup.cue}</Says>
      </div>
      <dl className="ghost-rows flex flex-col">
        {steps.map(([k, v]) => (
          <div key={k} className="grid grid-cols-[72px_1fr] items-baseline gap-3 py-3.5">
            <dt className={cn(mono.label, "text-muted-foreground")}>{k}</dt>
            <dd className="text-[15.5px] leading-relaxed text-pretty">{v}</dd>
          </div>
        ))}
      </dl>
      <Hand setup={setup} onHand={onHand} label="You play" />
      <div className="flex flex-col gap-2">
        <Label>Camera</Label>
        <Segments aria-label="Camera">
          <Segment pressed={facing === "user"} onClick={() => onFacing("user")}>Screen side</Segment>
          <Segment pressed={facing === "environment"} onClick={() => onFacing("environment")}>Back</Segment>
        </Segments>
      </div>
      <div className="flex flex-col gap-3">
        <div className="flex flex-col gap-2.5 sm:flex-row">
          <Button variant="outline" onClick={hear} className="h-14 sm:flex-1"><Volume2 aria-hidden /> Hear the cue</Button>
          <Button onClick={onStart} className="h-14 sm:flex-1">Start the camera</Button>
        </div>
        <p role="status" className="text-[14px] leading-relaxed text-(--soft)">
          {tried === "beeped" ? "This phone has no voice of its own, so you'll get the notes and no words." : tried === "spoke" ? "Heard it? If not, turn the volume up and the silent switch off. Earphones work best in a loud hall." : "Try the sound before you walk off. The first time, the tracker is about 50 MB, so use Wi-Fi if you can."}
        </p>
      </div>
      <How />
    </Page>
  );
}

function How() {
  return (
    <details className="border-t">
      <Disclosure>How it works, and what it can&apos;t do</Disclosure>
      <div className="flex max-w-[68ch] flex-col gap-3 pb-4 text-[15px] leading-relaxed text-(--soft)">
        <p>A body tracker made by Google runs on this phone. It finds each swing from the hand, then measures the body around the hit. The camera picture is read and thrown away. Nothing is recorded or uploaded, and the microphone stays off.</p>
        <p>The goal comes from your own first swings, not from a book or another player. It never judges one swing alone, because one reading can be several degrees out: it goes by the middle of the last 3 to 5.</p>
        <p>It speaks every 5 swings at most, and less often as you get it. Being told after every swing can help on the day without helping later, and the research doesn&apos;t agree on a best number, so this one is our choice. The last swings are quiet to show what you do alone.</p>
        <p>It can&apos;t see the racket&apos;s face, the grip or the wrist, or whether the shot was any good. It has been tested on one squash player&apos;s filmed forehands, not yet on a phone on court. If a cue and your coach disagree, go with your coach. Stop if anything hurts.</p>
      </div>
    </details>
  );
}

// ---- watching -----------------------------------------------------------------------------------------------------

type View = { stage: "loading" | "finding" | "on"; share: number; stand: Stand; phase: Phase; done: number; of: number; note: Heard | null };
const PHASE_WORDS: Record<Phase, string> = { first: "Quiet swings", practice: "With cues", last: "Quiet again", done: "Done" };
/** Stand still in the picture this long and it begins, ms. */
const SETTLED_MS = 1200;
/** No new picture for this long and the camera has stopped, whatever it says, ms. Reading a hit takes far less. */
const SILENT_MS = 10_000;

function Running({ setup, voice, facing, onStop, onDone }: { setup: Setup; voice: Voice; facing: "user" | "environment"; onStop: (why: Problem | null) => void; onDone: (f: Omit<Finished, "before">) => void }) {
  const video = useRef<HTMLVideoElement>(null);
  const session = useRef<Session | null>(null);
  const ends = useRef({ onStop, onDone });
  const [view, setView] = useState<View>({ stage: "loading", share: 0, stand: "none", phase: "first", done: 0, of: QUIET.want, note: null });
  useWakeLock(true);
  useEffect(() => {
    ends.current = { onStop, onDone };
  });

  useEffect(() => {
    const el = video.current!, s = new Session(setup), asking = new Asking(setup.hand);
    session.current = s;
    let live = true, stream: MediaStream | null = null, eyes: Eyes | null = null, on = false, okSince: number | null = null, slowSince: number | null = null, lastSwing = 0, lastPicture = 0, fps = 0, stand: Stand = "none";
    const took: number[] = [];
    const patch = (p: Partial<View>) => live && setView((v) => ({ ...v, ...p }));
    const stop = (why: Problem) => {
      if (!live) return;
      live = false;
      ends.current.onStop(why);
    };
    const tell = (h: Heard) => {
      voice.say(h.tone, h.words);
      if (h.words) patch({ note: h });
    };
    const after = (says: Say[]) => {
      // One message at a time. A tick is only for when there is nothing else to hear.
      if (says[0]) tell(heard(says[0], setup));
      const { done, of } = s.progress;
      patch({ phase: s.phase, done, of });
      if (s.phase !== "done" || !live) return;
      live = false;
      const middle = [...took].sort((a, b) => a - b)[took.length >> 1] ?? 0;
      ends.current.onDone({ result: s.result(), checks: s.checks, fps, took: middle });
    };
    skipper.current = () => {
      const said = s.skip();
      if (said) after([said]);
    };

    void (async () => {
      try {
        // The camera first, while the tap that started this still counts as one.
        stream = await openCamera(facing);
        if (!live) return stream.getTracks().forEach((t) => t.stop());
        stream.getVideoTracks()[0]?.addEventListener("ended", () => stop("ended"));
        el.srcObject = stream;
        await el.play().catch(() => {});
        const models = await loadEyes((share) => patch({ share }));
        if (!live) return models.heavy.done();
        patch({ stage: "finding" });
        lastPicture = performance.now();
        eyes = new Eyes(el, models, {
          hand: setup.hand,
          what: setup.what,
          onFail: () => stop("tracker"),
          onSight: (sight) => {
            const now = performance.now(), is = standing(sight.points);
            lastPicture = now;
            fps = sight.fps;
            if (is !== stand) {
              stand = is;
              patch({ stand });
            }
            slowSince = fps > 0 && fps < SLOWEST_FPS ? (slowSince ?? now) : null;
            if (slowSince !== null && now - slowSince > 6000) return stop("slow");
            if (!on) {
              okSince = is === "ok" ? (okSince ?? now) : null;
              if (okSince === null || now - okSince < SETTLED_MS) return;
              on = true;
              eyes?.forget();
              patch({ stage: "on" });
              return tell(BEGIN);
            }
            if (asking.push(now, sight.points) && now - lastSwing > 1000) {
              const said = s.ask();
              if (said) after([said]);
            }
          },
          onSwing: (swing) => {
            if (!live || !on) return;
            lastSwing = lastPicture = performance.now();
            took.push(swing.took);
            if (!swing.moved) return after(s.swing(swing.way, swing.got));
            s.restart();
            on = false;
            okSince = null;
            eyes?.forget();
            patch({ stage: "finding", phase: "first", done: 0, of: QUIET.want });
            tell(MOVED);
          },
        });
      } catch (e) {
        stop(e instanceof EyesError ? e.why : "tracker");
      }
    })();
    const back = () => {
      if (document.visibilityState !== "visible") return;
      if (lastPicture) lastPicture = performance.now();
      void el.play().catch(() => {});
    };
    // A phone can take the camera away without a word, and the player would go on swinging at nothing.
    const silent = window.setInterval(() => {
      if (lastPicture && document.visibilityState === "visible" && performance.now() - lastPicture > SILENT_MS) stop("ended");
    }, 1000);
    document.addEventListener("visibilitychange", back);
    return () => {
      live = false;
      window.clearInterval(silent);
      document.removeEventListener("visibilitychange", back);
      eyes?.stop();
      stream?.getTracks().forEach((t) => t.stop());
      el.srcObject = null;
    };
  }, [setup, voice, facing]);
  const skipper = useRef<() => void>(() => {});

  const { stage, share, stand, phase, done, of, note } = view;
  return (
    <div data-only-here="" className="fixed inset-0 z-50 flex flex-col bg-black">
      <video ref={video} muted playsInline aria-label="You, live. Nothing is recorded." className={cn("absolute inset-0 size-full object-contain opacity-45", facing === "user" && "-scale-x-100")} />
      <div className="relative flex items-start justify-between gap-4 px-(--ghost-gutter) pt-[max(16px,env(safe-area-inset-top))]">
        <Tag>NEW · BEING TESTED</Tag>
        <Tag tone="plain">NOT RECORDED</Tag>
      </div>
      <div className="relative flex min-h-0 flex-1 flex-col justify-end gap-5 px-(--ghost-gutter) pb-6">
        {stage === "loading" ? (
          <p role="status" className={cn(DISPLAY, "text-[clamp(36px,10vw,64px)] leading-[1.05]")}>{share > 0 && share < 1 ? `Getting the tracker, ${Math.round(share * 100)}%` : "Starting the camera"}</p>
        ) : stage === "finding" ? (
          <p role="status" className={cn(DISPLAY, "text-[clamp(40px,12vw,84px)] leading-[1.02] text-balance")}>{STAND_WORDS[stand]}</p>
        ) : (
          <>
            {note && <Says className="text-[clamp(38px,11vw,80px)] leading-[1.02]">{note.words}</Says>}
            <div className="flex items-end justify-between gap-4 border-t border-(--line-strong) pt-4">
              <span className="flex flex-col gap-1.5">
                <Label className="text-foreground">{PHASE_WORDS[phase]}</Label>
                {stand !== "ok" && <span className="text-[14px] text-(--soft)">{STAND_WORDS[stand]}</span>}
              </span>
              <span role="status" aria-label={`${done} of ${of} swings`} className={cn(DISPLAY, "text-[clamp(88px,26vw,180px)] leading-[0.8] tabular-nums")} style={{ color: YOU_COLOUR }}>
                {done}
                <span className="text-[0.3em] text-muted-foreground">/{of}</span>
              </span>
            </div>
          </>
        )}
      </div>
      <div className="relative flex gap-2.5 border-t bg-black px-(--ghost-gutter) pt-3 pb-[max(12px,env(safe-area-inset-bottom))]">
        <Button variant="outline" onClick={() => onStop(null)} className="h-14 flex-1">Stop</Button>
        {phase === "practice" && <Button variant="outline" onClick={() => skipper.current()} className="h-14 flex-1">Go to the last {QUIET.want}</Button>}
      </div>
    </div>
  );
}

// ---- what happened ------------------------------------------------------------------------------------------------

function Outcome({ back, setup, f, onAgain }: { back: Out; setup: Setup; f: Finished; onAgain: () => void }) {
  const { result: r, before: past } = f, m = metric(setup.what), there = f.checks.filter(Boolean).length;
  const [now] = useState(() => Date.now());
  const right = r.by !== null && (setup.way === "more" ? r.by > 0 : r.by < 0);
  const read = r.before !== null && r.after !== null;
  const title = !read ? "Not enough to go on." : !r.real ? "No clear change yet." : right ? "It changed, with the phone quiet." : "It went the other way.";
  const more = !read
    ? "Too few of the last swings could be read. Check the phone is side on and all of you is in the picture."
    : !r.real
      ? "The last quiet swings weren't different enough from the first to be sure of. That's common in one practice."
      : right
        ? "The last swings had no cues, so that was you. One practice doesn't show it will last: next time starts quiet too, and that will."
        : "Your last quiet swings moved away from the cue. Worth showing your coach before you do more of it.";
  return (
    <Page only>
      <div className="flex flex-col gap-4">
        <Testing />
        <Title>{title}</Title>
        <p className="text-[16px] leading-relaxed text-pretty text-(--soft)">{more}</p>
      </div>
      {read && (
        <section aria-label="Your quiet swings" className="ghost-hud flex flex-col gap-5 p-6">
          <div className="flex flex-wrap items-center gap-3"><Label>{m.name}</Label><Tag tone="you">MEASURED FROM VIDEO</Tag></div>
          <p className={cn(DISPLAY, "text-[clamp(48px,15vw,84px)] leading-none")}>
            <span style={{ color: YOU_COLOUR }}>{show(setup.what, r.before!)}</span>
            <span className="text-muted-foreground"> → </span>
            <span style={{ color: r.real && right ? GHOST_COLOUR : YOU_COLOUR }}>{show(setup.what, r.after!)}</span>
          </p>
          <p className="text-[15px] leading-relaxed text-(--soft)">
            The middle of your first {r.first.length} quiet swings, and of your last {r.last.length}. {r.real ? `${setup.what === "bodyLean" && r.before! * r.after! < 0 ? "You leaned one way in the first and the other way in the last. " : ""}That's a bigger gap than your own swings vary.` : "Any gap that small can come from your own swings varying, or from the tracker."}
          </p>
          {f.checks.length > 0 && <p className="border-t pt-4 text-[15px] leading-relaxed text-(--soft)">It spoke up on {f.checks.length} {f.checks.length === 1 ? "check" : "checks"} in between. You had it on {there}.</p>}
        </section>
      )}
      {read && past && (
        <p className="text-[15.5px] leading-relaxed text-pretty">
          Last time, {ago(past.at, now)}, you finished on {show(setup.what, past.after)}. Today, before any cue, you started on {show(setup.what, r.before!)}. <span className="text-(--soft)">The phone may have stood somewhere else, so a small gap means nothing.</span>
        </p>
      )}
      <div className="flex flex-col gap-2.5 sm:flex-row">
        <Button onClick={onAgain} className="h-14 sm:flex-1">Go again</Button>
        <LinkButton variant="outline" href={back.href} className="h-14 sm:flex-1">Finish</LinkButton>
      </div>
      {read && <SendBox quiet text={`Live practice, "${setup.cue}" ${m.name}, quiet swings: ${show(setup.what, r.before!)} before any cue, ${show(setup.what, r.after!)} at the end. ${r.real ? (right ? "A clear change." : "A clear change, the wrong way.") : "No clear change."} Measured on my phone by something still being tested.`} label="Send it to my coach" />}
      <p className="text-[13px] leading-relaxed text-muted-foreground">Camera {Math.round(f.fps)} pictures a second. Each swing read in {(f.took / 1000).toFixed(1)} s. These numbers stay on this phone.</p>
    </Page>
  );
}
