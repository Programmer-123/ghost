"use client";

// A good one drawn over a miss. Somebody stops the video at the hit on one of each, and the good one's body is laid over
// the miss, slowly, for the coach to look at. It measures nothing and picks no fix: what's different is theirs to see.
// Everything happens in this browser, and nothing is kept once the page is closed.

import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ArrowLeft, Video } from "lucide-react";
import { MockNote, Summary } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { DISPLAY, Label, LinkButton } from "../coach/bits";
import { Back } from "../coach/menu";
import { fileOf, sendFile } from "../coach/picture";
import type { Hand } from "../coach/plan";
import { readMovie } from "../film/mp4";
import { FindMoment } from "../film/moment";
import { useWakeLock } from "../ghost/target/on-court";
import { ClipError } from "../swing/tracker";
import { exampleOf } from "./example";
import { handOf, type Film, type Which } from "./ghost";
import { readTwo, type Ball, type Doing } from "./read";
import { GhostOver, OneSwing, SwingControls, TwoSwings, useLaid, useStill } from "./stage";

const OTHER = { good: "miss", miss: "good" } as const;
const TROUBLE: Record<ClipError["why"], string> = {
  tracker: "The body tracker didn't start. It's fetched once, about 30 MB, so check you're online and try again.",
  video: "This browser can't open that video. Try it on the phone that filmed it.",
  black: "This browser couldn't read the pictures in that video. It isn't how it was filmed. Load the page again, or try another browser.",
  stopped: "Reading stopped part way through. The video itself may be fine, so try again.",
  "no-hits": "Reading stopped part way through. The video itself may be fine, so try again.",
};
/** Two hits nearer than this in one video are the same ball, s. */
const SAME = 0.4;
const FILM_IT = [
  "Put the phone behind them, in line with the shot, and leave it in the same spot all the way through.",
  "Have the whole body in the picture, and the racket when it's up. Nobody else, if you can.",
  "Film at normal speed, 60 pictures a second if your phone has it, in good light.",
];

/** `seconds` is how long it is by the file's own word, so the slider works before the video has loaded. 0 when it doesn't say. */
type Opened = Ball & { seconds: number };
type Step = { at: "start"; trouble?: string } | { at: "pick"; which: Which } | { at: "reading"; doing: Doing | null } | { at: "stopped"; trouble: string } | { at: "nobody" } | { at: "seen"; films: Record<Which, Film> };

export function OverScreen({ hand, name, fix, back }: { /** Which hand they play with, when it's known. */ hand?: Hand; name?: string; /** Where the coach picks the fix. */ fix: string; back: { href: string; label: string } }) {
  const [step, setStep] = useState<Step>({ at: "start" });
  const [balls, setBalls] = useState<Partial<Record<Which, Opened>>>({});
  /** Only the newest go at anything slow is listened to. */
  const go = useRef(0);
  useEffect(() => () => void (go.current += 1), []);
  const at = step.at === "pick" ? step.which : step.at;
  useEffect(() => {
    window.scrollTo(0, 0); // gives something back in newer browsers, which React would take for a clean-up
  }, [at]);
  useWakeLock(step.at === "reading");

  const open = async (which: Which, file: File) => {
    const run = (go.current += 1), film = (await readMovie(file))?.video, fps = film?.fps ?? 0;
    if (run !== go.current) return;
    setBalls((was) => ({ ...(which === "good" ? {} : was), [which]: { file, fps: fps > 5 ? fps : 30, seconds: film?.seconds ?? 0, at: 0 } }));
    setStep({ at: "pick", which });
  };
  const read = async (two: Record<Which, Ball>) => {
    const run = (go.current += 1), live = () => run === go.current;
    setStep({ at: "reading", doing: null });
    try {
      const films = await readTwo(two, (doing) => live() && setStep({ at: "reading", doing }), live);
      if (live()) setStep(films ? { at: "seen", films } : { at: "nobody" });
    } catch (e) {
      if (live()) setStep({ at: "stopped", trouble: TROUBLE[e instanceof ClipError ? e.why : "stopped"] });
    }
  };
  const again = () => {
    go.current += 1;
    setBalls({});
    setStep({ at: "start" });
  };

  if (step.at === "pick") {
    const { which } = step, ball = balls[which]!, other = balls[OTHER[which]];
    const same = which === "miss" && other?.file === ball.file && Math.abs(other.at - ball.at) < SAME;
    return (
      <Page way={<Before onClick={() => (which === "good" ? again() : setStep({ at: "pick", which: "good" }))}>Back</Before>}>
        <div className="mx-auto flex w-full max-w-[760px] flex-col gap-4">
          <h1 className={cn(DISPLAY, "text-[clamp(27px,7.4vw,44px)] leading-[1.06] text-balance")}>
            {which === "good" ? <>Stop it at the hit on a <span className="text-(--ghost)">good one</span>.</> : <>Now stop it at the hit on a <span className="text-(--you)">miss</span>.</>}
          </h1>
          <FindMoment key={which} file={ball.file} name={which === "good" ? "The good one" : "The miss"} seconds={ball.seconds} at={ball.at} little={1 / Math.min(60, ball.fps)} tall="max-h-[50svh]" onAt={(t) => setBalls((was) => ({ ...was, [which]: { ...was[which]!, at: t } }))} />
          {which === "good" ? (
            <Button type="button" disabled={ball.at === 0} onClick={() => { setBalls((was) => ({ ...was, miss: { ...ball } })); setStep({ at: "pick", which: "miss" }); }} className="h-14 w-full">
              This is the hit
            </Button>
          ) : (
            <>
              <Button type="button" disabled={same || ball.at === 0} onClick={() => void read({ good: other!, miss: ball })} className="h-14 w-full">
                {same ? "That's the good one. Find a miss" : "This is the hit"}
              </Button>
              <OpenVideo quiet onFile={(f) => void open("miss", f)}>The miss is in another video</OpenVideo>
            </>
          )}
          <p className="text-[14px] leading-relaxed text-(--soft)">The arrows go one picture at a time. Stop on the one where the racket meets the ball.</p>
        </div>
      </Page>
    );
  }
  if (step.at === "reading") {
    const { doing } = step;
    return (
      <Page way={<Before onClick={() => { go.current += 1; setStep({ at: "pick", which: "miss" }); }}>Stop</Before>}>
        <div role="status" className="flex max-w-[640px] flex-col gap-5">
          <h1 className={cn(DISPLAY, "text-[clamp(34px,9.4vw,56px)] leading-none text-balance")}>Finding the body in both.</h1>
          <span aria-hidden className="relative block h-px w-full bg-(--line-strong)">
            <span className="absolute -top-px left-0 h-[3px] bg-foreground transition-[width] motion-reduce:transition-none" style={{ width: `${100 * (doing?.share ?? 0)}%` }} />
          </span>
          <p className="text-[15.5px] leading-relaxed text-(--soft)">{doing?.what === "tracker" ? `Getting the body tracker ready, ${Math.round(100 * doing.share)}%. It's fetched once.` : "This can take a minute or two. Keep this page open."}</p>
        </div>
      </Page>
    );
  }
  if (step.at === "stopped" || step.at === "nobody") {
    return (
      <Page way={<Before onClick={() => setStep({ at: "pick", which: "miss" })}>Back to the video</Before>}>
        <div className="flex max-w-[640px] flex-col gap-5">
          <h1 className={cn(DISPLAY, "text-[clamp(34px,9.4vw,56px)] leading-none text-balance")}>{step.at === "nobody" ? "Nobody could be made out." : "Reading stopped."}</h1>
          <p role="alert" className="text-[16px] leading-relaxed text-pretty">{step.at === "stopped" ? step.trouble : "The whole body has to be in the picture at both hits. Try two others, or film some more."}</p>
          {step.at === "nobody" && <HowTo />}
          <Button type="button" onClick={() => (step.at === "stopped" ? void read(balls as Record<Which, Ball>) : again())} className="h-14 w-full sm:max-w-sm">
            {step.at === "stopped" ? "Try again" : "Open another video"}
          </Button>
        </div>
      </Page>
    );
  }
  if (step.at === "seen") {
    return (
      <Page way={<Before onClick={() => setStep({ at: "pick", which: "good" })}>Back to the video</Before>}>
        <TwoSwings films={step.films} hand={hand ?? handOf(step.films.good)}>
          <Seen title="Where do they part?" name={name}>
            <div className="flex flex-col gap-2.5">
              <LinkButton href={fix} className="h-14 w-full">
                Pick the fix
              </LinkButton>
              <Send name={name} />
              <Button type="button" variant="outline" onClick={() => setStep({ at: "pick", which: "good" })} className="h-12 w-full">
                Try two others
              </Button>
            </div>
          </Seen>
        </TwoSwings>
      </Page>
    );
  }

  return (
    <Page way={<Back href={back.href}>{back.label}</Back>}>
      <div className="grid grid-cols-[minmax(0,1fr)] gap-12 lg:grid-cols-[minmax(0,1fr)_minmax(0,420px)] lg:gap-20">
        <div className="flex min-w-0 flex-col gap-6">
          <h1 className={cn(DISPLAY, "text-[clamp(40px,11.4vw,76px)] leading-[0.98] text-balance")}>Lay a good one over a miss.</h1>
          <p className="max-w-[54ch] text-[17px] leading-relaxed text-pretty">
            Film {name ? `${name} hitting` : ""} a few of one shot. Stop the video at the hit on a good one and on a miss, and see the good one&apos;s body drawn over the miss, slowly. You say what&apos;s different.
          </p>
          <OpenVideo onFile={(f) => void open("good", f)}>Open the video</OpenVideo>
          <p className="max-w-[54ch] text-[14px] leading-relaxed text-pretty text-(--soft)">Nothing is uploaded, and nothing is kept here once you leave this page.</p>
          <details className="border-t border-b">
            <Summary>How to film it</Summary>
            <HowTo className="pb-5" />
          </details>
        </div>
        <Example />
      </div>
    </Page>
  );
}

/** The two laid together, how to look at them, and what to do next. */
function Seen({ title, name, children }: { title: string; name?: string; children: ReactNode }) {
  if (!useLaid()) return null;
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-x-16 gap-y-7 lg:grid-cols-[minmax(0,min(560px,calc((100svh-210px)*0.8)))_minmax(0,1fr)]">
      <div className="flex min-w-0 flex-col gap-3">
        <GhostOver label={`${name ? `${name}'s` : "A"} good one drawn in cyan over the miss, in orange`} className="border max-lg:-mx-(--ghost-gutter) max-lg:w-[calc(100%+2*var(--ghost-gutter))] max-lg:max-w-none max-lg:border-x-0" />
        <Key />
        <SwingControls />
      </div>
      <div className="flex min-w-0 max-w-[560px] flex-col gap-6">
        <h1 className={cn(DISPLAY, "text-[clamp(36px,10vw,60px)] leading-none text-balance")}>{title}</h1>
        <p className="text-[16px] leading-relaxed text-pretty">They&apos;re lined up at the hit, made the same size and stood in the same place. Go back from the hit and look for the first thing that&apos;s different.</p>
        <p className="text-[14.5px] leading-relaxed text-pretty text-(--soft)">Any two swings differ a little. Look at two or three pairs before you pick a fix. The lines come from the video, and can be a little out where the arm is a blur.</p>
        {children}
        <SideBySide />
      </div>
    </div>
  );
}
const SideBySide = () => (
  <div className="flex flex-col gap-3 pt-2">
    <Label>Side by side</Label>
    <div className="grid grid-cols-2 gap-2">
      <OneSwing which="good" label="The good one by itself" className="border-t-2 border-t-(--ghost)" />
      <OneSwing which="miss" label="The miss by itself" className="border-t-2 border-t-(--you)" />
    </div>
  </div>
);
const Key = () => (
  <p className="flex gap-6 text-[14px]">
    <span className="flex items-center gap-2.5"><span aria-hidden className="h-0.5 w-6 bg-(--ghost)" /> The good one</span>
    <span className="flex items-center gap-2.5"><span aria-hidden className="h-0.5 w-6 bg-(--you)" /> The miss</span>
  </p>
);

/** The picture that's showing, for a chat. */
function Send({ name }: { name?: string }) {
  const still = useStill();
  const send = async () => {
    const file = await fileOf(still({ good: "The good one", miss: "The miss" }), `${name ? `${name} ` : ""}good one over a miss`, true);
    if (file) await sendFile(file);
  };
  return (
    <Button type="button" variant="outline" onClick={() => void send()} className="h-12 w-full">
      Send this picture
    </Button>
  );
}

/** What comes back, with a made-up player. */
function Example() {
  const films = useMemo(() => exampleOf(), []);
  return (
    <section aria-label="An example" className="flex min-w-0 flex-col gap-3">
      <TwoSwings films={films} hand="right">
        <GhostOver label="An example: a made-up player's good forehand in cyan over a miss in orange" className="border" />
        <Key />
        <SwingControls />
      </TwoSwings>
      <MockNote>A made-up player, to show you what comes back. With your video, the player is in the picture.</MockNote>
    </section>
  );
}

const HowTo = ({ className }: { className?: string }) => (
  <ol className={cn("flex max-w-[54ch] flex-col gap-2 text-[15px] leading-relaxed text-pretty text-(--soft)", className)}>
    {FILM_IT.map((line) => <li key={line}>{line}</li>)}
  </ol>
);

/** A hidden file picker and the button that opens it. */
function OpenVideo({ onFile, quiet = false, children }: { onFile: (f: File) => void; quiet?: boolean; children: ReactNode }) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <>
      <input ref={input} type="file" accept="video/*" aria-hidden tabIndex={-1} className="sr-only" onClick={(e) => (e.currentTarget.value = "")} onChange={(e) => e.target.files?.[0] && onFile(e.target.files[0])} />
      <Button type="button" variant={quiet ? "outline" : "default"} onClick={() => input.current?.click()} className={quiet ? "h-12 w-full" : "h-14 w-full sm:max-w-sm"}>
        <Video aria-hidden /> {children}
      </Button>
    </>
  );
}
const Page = ({ way, children }: { way: ReactNode; children: ReactNode }) => (
  <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-7 px-(--ghost-gutter) pt-2 pb-14">
    {way}
    {children}
  </div>
);
const Before = ({ onClick, children }: { onClick: () => void; children: ReactNode }) => (
  <Button type="button" variant="ghost" onClick={onClick} className="self-start px-0!">
    <ArrowLeft aria-hidden /> {children}
  </Button>
);
