"use client";

// "What's different on the ones that go in?" One video of one shot, marked ball by ball, and one of the good ones laid
// over one of the misses. The steps are here: open the video, hear the hits, mark them, wait for the body to be read,
// and the answer. Everything happens in this browser, and only the last set is kept (kept.ts).

import { useEffect, useMemo, useReducer, useRef, useState, type ReactNode } from "react";
import { ArrowLeft, Video } from "lucide-react";
import { MockNote, Segment, Segments, Summary } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { DISPLAY, Label } from "../coach/bits";
import { Back } from "../coach/menu";
import { EARS_KEY, FILM_KEY, type Hand, type Plan } from "../coach/plan";
import { sportOf } from "../coach/words";
import { REACH } from "../film/hits";
import { listen } from "../film/listen";
import { harder, parseEars, reachFor, remember } from "../film/missed";
import { NOTHING, findingFor, keep, parseKept, recall, shotsOf, takesOf, type Clip, type Said } from "../film/session";
import { storedHook, useWakeLock } from "../ghost/target/on-court";
import { asksWay } from "../swing/body";
import type { Told } from "../swing/measure";
import { ClipError } from "../swing/tracker";
import { AnswerScreen, WhichWay } from "./answer";
import { exampleOf, type Which } from "./example";
import { LOOSE, dropSet, getSet, putSet, type Kept } from "./kept";
import { Marking, OneBall } from "./marking";
import { openReader, type Reader } from "./read";
import { answerOf, countOf, halvesOf, looksFurther, told, typical, type Ball, type Mark } from "./why";

const useMarks = storedHook(FILM_KEY, parseKept);
const useEars = storedHook(EARS_KEY, parseEars);

/** A video that is open: what was heard in it, and the reader that follows its marks. */
type Session = { file: File; clip: Clip; fps: number; reader: Reader };
type Step =
  | { at: "start"; trouble?: string }
  | { at: "listening" }
  | { at: "marking" }
  | { at: "reading"; trouble?: string }
  | { at: "way"; answer: (way: Told) => void }
  /** Every ball was one kind, or nobody was found at the hits: there are no two swings to lay together. */
  | { at: "none"; why: Mark | "nobody" }
  | { at: "answer" }
  | { at: "example"; which: Which };

const TROUBLE: Record<ClipError["why"], string> = {
  tracker: "The body tracker didn't start. It's fetched once, about 30 MB, so check you're online and try again. Your marks are still here.",
  video: "This browser can't open that video. Try it on the phone that filmed it.",
  black: "This browser couldn't read the pictures in that video. It isn't how it was filmed. Load the page again, or try another browser. Your marks are kept.",
  stopped: "Reading stopped part way through. Your marks are still here, and it carries on from where it was.",
  "no-hits": "No hits could be heard in this video.",
};
const troubleOf = (e: unknown) => TROUBLE[e instanceof ClipError ? e.why : "stopped"];
const FILM_IT = "Stand the phone where the hit goes across the picture, with the whole body in it, in good light. Leave it still, and have only them in the picture. Normal speed, sound on.";
const ms = (s: number) => Math.round(s * 1000);

export function WhyScreen({ plan, back }: { /** Whose set it is. Missing when it was opened by itself. */ plan?: Plan; back: { href: string; label: string } }) {
  const id = plan?.id ?? LOOSE;
  const [ownHand, setHand] = useState<Hand>("right"), hand = plan?.hand ?? ownHand, sport = plan ? sportOf(plan) : "other";
  const [kept, setKept] = useState<Kept | null | undefined>(undefined);
  const [step, setStep] = useState<Step>({ at: "start" });
  const [session, setSession] = useState<Session | null>(null);
  const [share, setShare] = useState(0);
  const [marks, setMarks] = useMarks();
  const [ears, setEars] = useEars();
  const [said, setSaid] = useState<Said>(NOTHING);
  const [reach, setReach] = useState<number>(REACH.usual);
  const [, look] = useReducer((n: number) => n + 1, 0);
  /** Only the newest go at anything slow is listened to. */
  const go = useRef(0);

  useEffect(() => {
    let live = true;
    void getSet(id).then((k) => {
      if (!live) return;
      setKept(k);
      if (k) setStep({ at: "answer" });
      else if (plan?.sample) setStep({ at: "example", which: "same" });
    });
    return () => {
      live = false;
    };
  }, [id, plan?.sample]);
  useEffect(() => () => session?.reader.close(), [session]);
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [step.at]);
  useWakeLock(step.at === "marking" || step.at === "reading" || step.at === "listening");

  const clips = useMemo(() => (session ? [session.clip] : []), [session]);
  const takes = useMemo(() => takesOf(clips), [clips]);
  const shots = useMemo(() => shotsOf({ takes, clips, finding: findingFor(sport, reach), marks: said.marks, added: said.added, worn: [] }), [takes, clips, sport, reach, said]);
  useEffect(() => {
    session?.reader.want(shots.map((s) => ({ t: ms(s.t), mark: s.mark })));
  }, [session, shots]);

  const open = async (file: File) => {
    const run = (go.current += 1);
    setStep({ at: "listening" });
    setShare(0);
    try {
      const { movie, heard } = await listen(file, (s) => run === go.current && setShare(s));
      const fps = movie?.video?.fps && movie.video.fps > 5 ? movie.video.fps : 30, reader = openReader(file, fps, look);
      const seconds = await reader.open().catch((e: unknown) => {
        reader.close();
        throw e;
      });
      if (run !== go.current) return reader.close();
      setSaid({ ...NOTHING, ...recall(marks, file.size, 0) });
      setReach(reachFor(ears, [file.size], null));
      setSession({ file, fps, reader, clip: { heard, seconds: heard?.seconds ?? seconds } });
      setStep({ at: "marking" });
    } catch (e) {
      if (run === go.current) setStep({ at: "start", trouble: troubleOf(e) });
    }
  };
  const say = (next: Said) => {
    setSaid(next);
    if (session) setMarks(keep(marks, [session.file.size], next));
  };
  const listenHarder = () => {
    const more = harder({ takes, clips, marks: said.marks, added: said.added, worn: [] }, sport, reach);
    if (more && session) {
      setReach(more.reach);
      setEars(remember(ears, [session.file.size], { reach: more.reach, asked: true }));
    }
    return more;
  };

  const finish = async () => {
    if (!session) return;
    const { reader, fps } = session, run = (go.current += 1), stale = () => run !== go.current;
    const balls = shots.flatMap((s): Ball[] => (s.mark === "in" || s.mark === "out" ? [{ t: ms(s.t), mark: s.mark }] : []));
    const none = (["in", "out"] as const).find((m) => !countOf(balls, m));
    if (none) return setStep({ at: "none", why: none });
    const hitOf = (t: number | null) => (t === null ? null : balls.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a)).t);
    setStep({ at: "reading" });
    try {
      await reader.all();
      let way: Told | undefined;
      const halves = () => {
        const h = halvesOf(reader.poses(), balls, hand, reader.aspect(), fps, Date.now());
        return way ? told(h, way) : h;
      };
      const pick = () => {
        const h = halves(), by = answerOf(h, balls).different.map((c) => c.id);
        return { in: hitOf(typical(h.in, by)), out: hitOf(typical(h.out, by)) };
      };
      const first = halves();
      if (stale()) return;
      if (asksWay(first.in) || asksWay(first.out)) {
        way = await new Promise<Told>((answer) => setStep({ at: "way", answer }));
        if (stale()) return;
        setStep({ at: "reading" });
      }
      let two = pick();
      if (two.in === null || two.out === null) return setStep({ at: "none", why: "nobody" });
      const near = reader.poses(), drawn = [two.in, two.out];
      await reader.whole(drawn);
      // One of the numbers looks further back than was read round every ball, so every ball needs its whole second.
      if (looksFurther(near, reader.poses(), drawn, hand, reader.aspect())) {
        await reader.whole();
        two = pick();
      }
      const films = await reader.films({ in: two.in!, out: two.out! });
      if (stale()) return;
      if (!films) return setStep({ at: "none", why: "nobody" });
      const next: Kept = { made: Date.now(), balls, halves: halves(), films, ...(more.current && kept?.note && { note: kept.note }) };
      setKept(next);
      void putSet(id, next);
      setStep({ at: "answer" });
    } catch (e) {
      if (!stale()) setStep({ at: "reading", trouble: troubleOf(e) });
    }
  };
  /** This set goes on from the one that is kept, so what the coach wrote about it stays. */
  const more = useRef(false);
  const openNew = (file: File) => {
    more.current = false;
    void open(file);
  };
  const change = (next: Kept) => {
    setKept(next);
    void putSet(id, next);
  };
  const leave = () => {
    go.current += 1;
    setStep(kept ? { at: "answer" } : { at: "start" });
  };

  if (kept === undefined) return null;
  const toBalls = () => {
    go.current += 1;
    setStep({ at: "marking" });
  };

  if (step.at === "listening") {
    return (
      <Page back={back} way={<Before onClick={leave}>Stop</Before>}>
        <div role="status" className="flex flex-col gap-5">
          <h1 className={cn(DISPLAY, "text-[clamp(34px,9.4vw,56px)] leading-none")}>Listening for the hits.</h1>
          <Bar share={share} />
        </div>
      </Page>
    );
  }
  if (step.at === "marking" && session) {
    return (
      <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-2 px-(--ghost-gutter) pb-[max(20px,env(safe-area-inset-bottom))]">
        <Before onClick={leave}>Back</Before>
        <Marking file={session.file} seconds={session.clip.seconds} takes={takes} shots={shots} said={said} onSay={say} reach={reach} onHarder={listenHarder} reading={<Meanwhile reader={session.reader} balls={shots.filter((s) => s.mark !== "not").map((s) => ms(s.t))} />} onEnd={() => void finish()} />
      </div>
    );
  }
  if (step.at === "reading" && session) {
    const balls = shots.filter((s) => s.mark === "in" || s.mark === "out"), done = balls.filter((s) => session.reader.has(ms(s.t))).length, doing = session.reader.doing();
    return (
      <Page back={back} way={<Before onClick={toBalls}>Back to the balls</Before>}>
        <div className="flex max-w-[640px] flex-col gap-5">
          <h1 className={cn(DISPLAY, "text-[clamp(34px,9.4vw,56px)] leading-none text-balance")}>{step.trouble ? "Reading stopped." : doing?.what === "pictures" || done === balls.length ? "Laying the two together." : "Reading the body."}</h1>
          {step.trouble ? (
            <>
              <p role="alert" className="text-[16px] leading-relaxed">{step.trouble}</p>
              <Button type="button" onClick={() => void finish()} className="h-14 w-full sm:max-w-sm">
                Try again
              </Button>
            </>
          ) : (
            <div role="status" className="flex flex-col gap-4">
              <Bar share={doing?.what === "tracker" ? doing.share : doing?.what === "pictures" ? doing.share : done / balls.length} />
              <p className="text-[15.5px] leading-relaxed text-(--soft)">
                {doing?.what === "tracker" ? `Getting the body tracker ready, ${Math.round(100 * doing.share)}%. It's fetched once.` : done < balls.length ? `Ball ${done + 1} of ${balls.length}. All marked, so you can put the phone down. Keep this page open.` : "The good one nearest the middle, over the miss nearest the middle."}
              </p>
            </div>
          )}
        </div>
      </Page>
    );
  }
  if (step.at === "way" && session) {
    return (
      <Page back={back} way={<Before onClick={toBalls}>Back to the balls</Before>}>
        <div className="flex max-w-[760px] flex-col gap-6">
          <h1 className={cn(DISPLAY, "text-[clamp(30px,8vw,48px)] leading-[1.04] text-balance")}>One thing the pictures don&apos;t show.</h1>
          <OneBall file={session.file} at={(shots.find((s) => s.mark === "in") ?? shots[0]).t} />
          <WhichWay onTold={step.answer} />
        </div>
      </Page>
    );
  }
  if (step.at === "none") {
    const { why } = step;
    return (
      <Page back={back}>
        <div className="flex max-w-[640px] flex-col gap-5">
          <h1 className={cn(DISPLAY, "text-[clamp(34px,9.4vw,56px)] leading-none text-balance")}>{why === "nobody" ? "Nobody could be found." : why === "out" ? "Every one went in." : "None went in."}</h1>
          <p className="text-[16px] leading-relaxed text-pretty text-(--soft)">{why === "nobody" ? `The body couldn't be made out at the hits, so there are no two swings to lay together. ${FILM_IT}` : `There's no ${why === "out" ? "miss" : "good one"} to lay ${why === "out" ? "a good one" : "over a miss"}${why === "out" ? " over" : ""} yet. Mark more balls, or film a longer set.`}</p>
          <div className="flex flex-wrap gap-3">
            {why !== "nobody" && (
              <Button type="button" onClick={() => setStep({ at: "marking" })} className="h-14 px-7!">
                Back to the balls
              </Button>
            )}
            <OpenVideo onFile={openNew} quiet={why !== "nobody"}>Open another video</OpenVideo>
          </div>
        </div>
      </Page>
    );
  }
  if (step.at === "answer" && kept) {
    const left = session && shots.some((s) => !s.mark);
    return (
      <Page back={back}>
        <AnswerScreen
          key={kept.made}
          kept={kept}
          plan={plan}
          onNote={(note) => change({ ...kept, note })}
          onTold={(way) => change({ ...kept, halves: told(kept.halves, way) })}
          onMore={left ? () => { more.current = true; setStep({ at: "marking" }); } : undefined}
          another={<OpenVideo onFile={openNew} quiet>Open another video</OpenVideo>}
        />
        <Remove onRemove={() => { void dropSet(id); setKept(null); setSession(null); setStep({ at: "start" }); }} />
      </Page>
    );
  }
  if (step.at === "example") {
    return (
      <Page back={back} way={plan?.sample ? undefined : <Before onClick={() => setStep({ at: "start" })}>Back</Before>}>
        <Example which={step.which} onWhich={(which) => setStep({ at: "example", which })} />
      </Page>
    );
  }

  return (
    <Page back={back}>
      <div className="grid grid-cols-[minmax(0,1fr)] gap-10 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)] lg:gap-16">
        <div className="flex min-w-0 flex-col gap-6">
          <h1 className={cn(DISPLAY, "text-[clamp(38px,10.6vw,68px)] leading-[1.0] text-balance")}>What&apos;s different on the ones that go in?</h1>
          <p className="max-w-[56ch] text-[17px] leading-relaxed text-pretty">Film one shot, about 20 balls in one video. Mark each ball In or Out, and see one of the good ones laid over one of the misses.</p>
          {step.at === "start" && step.trouble && <p role="alert" className="max-w-[56ch] text-[15px] leading-relaxed text-destructive">{step.trouble}</p>}
          {!plan && (
            <Segments aria-label="Which hand they play with" className="max-w-xs [&>*]:flex-1">
              {(["right", "left"] as const).map((h) => (
                <Segment key={h} pressed={hand === h} onClick={() => setHand(h)}>
                  {h === "right" ? "Right-handed" : "Left-handed"}
                </Segment>
              ))}
            </Segments>
          )}
          <OpenVideo onFile={openNew}>Open the video</OpenVideo>
          <p className="max-w-[56ch] text-[14px] leading-relaxed text-pretty text-(--soft)">Nothing is uploaded. The marks, the body numbers and the pictures of two swings are kept on this phone, until you mark another set or remove {plan ? "the player" : "them"}. The video itself isn&apos;t kept.</p>
          <details className="border-t border-b">
            <Summary>How to film it</Summary>
            <p className="max-w-[56ch] pb-4 text-[15px] leading-relaxed text-(--soft)">{FILM_IT}</p>
          </details>
        </div>
        <section aria-label="Examples" className="flex min-w-0 flex-col gap-3 lg:pt-3">
          <Label>See what comes back</Label>
          <div className="flex flex-col">
            {([["same", "Nothing clear between them", "The common answer. You still get the two swings to look at together."], ["different", "One clear difference", "What it looks like when one number stands out."]] as const).map(([which, title, words]) => (
              <button key={which} type="button" onClick={() => setStep({ at: "example", which })} className="flex min-h-[76px] flex-col justify-center gap-1 border-t py-4 text-left transition-colors last:border-b hover:bg-(--accent)">
                <span className="text-[17px]">{title}</span>
                <span className="text-[14px] leading-relaxed text-(--soft)">{words}</span>
              </button>
            ))}
          </div>
          <p className="text-[13.5px] text-muted-foreground">Both are made up, and say so.</p>
        </section>
      </div>
    </Page>
  );
}

/** A hidden file picker and the button that opens it. */
function OpenVideo({ onFile, quiet = false, children }: { onFile: (f: File) => void; quiet?: boolean; children: ReactNode }) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <>
      <input ref={input} type="file" accept="video/*" aria-hidden tabIndex={-1} className="sr-only" onClick={(e) => (e.currentTarget.value = "")} onChange={(e) => e.target.files?.[0] && onFile(e.target.files[0])} />
      <Button type="button" variant={quiet ? "outline" : "default"} onClick={() => input.current?.click()} className={quiet ? "h-12 self-start" : "h-14 w-full text-[12px]! sm:max-w-sm"}>
        <Video aria-hidden /> {children}
      </Button>
    </>
  );
}

/** One screen, under its way back: to where the page was opened from, unless it goes to the step before. */
const Page = ({ way, back, children }: { way?: ReactNode; back: { href: string; label: string }; children: ReactNode }) => (
  <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-8 px-(--ghost-gutter) pt-2 pb-14">
    {way ?? <Back href={back.href}>{back.label}</Back>}
    {children}
  </div>
);
const Before = ({ onClick, children }: { onClick: () => void; children: ReactNode }) => (
  <Button type="button" variant="ghost" onClick={onClick} className="self-start px-0!">
    <ArrowLeft aria-hidden /> {children}
  </Button>
);

const Bar = ({ share }: { share: number }) => (
  <span aria-hidden className="relative block h-px w-full bg-(--line-strong)">
    <span className="absolute -top-px left-0 h-[3px] bg-foreground transition-[width] motion-reduce:transition-none" style={{ width: `${100 * Math.max(0, Math.min(1, share))}%` }} />
  </span>
);

/** One quiet line under the buttons: what is being read while they mark. */
function Meanwhile({ reader, balls }: { reader: Reader; balls: readonly number[] }) {
  const doing = reader.doing(), done = balls.filter(reader.has).length;
  if (doing?.what === "tracker") return <>Getting the body tracker ready, {Math.round(100 * doing.share)}%. Carry on marking.</>;
  return <>{done < balls.length ? `Reading the body while you mark: ${done} of ${balls.length} balls.` : "Every ball has been read."}</>;
}

function Remove({ onRemove }: { onRemove: () => void }) {
  const [sure, setSure] = useState(false);
  return (
    <Button type="button" variant="ghost" onBlur={() => setSure(false)} onClick={() => (sure ? onRemove() : setSure(true))} className="self-start px-0!">
      {sure ? "Tap again to remove it from this phone" : "Remove this set"}
    </Button>
  );
}

function Example({ which, onWhich }: { which: Which; onWhich: (w: Which) => void }) {
  const made = useMemo(() => exampleOf(which), [which]);
  return (
    <AnswerScreen key={which} mock kept={made} onNote={() => {}} onTold={() => {}}>
      <MockNote>A made-up player and made-up swings, to show you the page.</MockNote>
      <Segments aria-label="Which example" className="self-start max-sm:w-full max-sm:[&>*]:flex-1">
        {([["same", "Nothing clear"], ["different", "A difference"]] as const).map(([w, words]) => (
          <Segment key={w} pressed={which === w} onClick={() => onWhich(w)}>
            {words}
          </Segment>
        ))}
      </Segments>
    </AnswerScreen>
  );
}
