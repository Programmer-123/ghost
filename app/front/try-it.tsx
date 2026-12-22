"use client";

// The example on the front page. The visitor is the coach for half a minute: they pick one fix for a made-up player,
// call that player's last five balls In or Out, and see the count again two weeks later. It is all marked MOCK. The
// picture is aryan, 11 December 2026, shown with their OK.

import { useEffect, useRef, useState, type ReactNode } from "react";
import { ArrowRight, RotateCcw } from "lucide-react";
import { Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { Big, Label } from "../coach/bits";
import { TEST_BALLS } from "../coach/plan";
import { EXAMPLE_SWING } from "../coach/sample";
import { VERDICT_WORDS } from "../coach/words";
import { GHOST_COLOUR, YOU_COLOUR } from "../ghost/colours";
import { FLOOR } from "../ghost/target/target";
import { once } from "./look";
import { BALLS, BOX, PICKS, PICTURE, SO_FAR, endOf, type Ball, type Pick } from "./try";

const NAME = "Alex";
const STEPS = ["The fix", "The count", "2 weeks later"] as const;
const DRAW = once([{ strokeDashoffset: 1 }, { strokeDashoffset: 0 }], { duration: 420 });
const DRAW_NEXT = once([{ strokeDashoffset: 1 }, { strokeDashoffset: 0 }], { duration: 420, delay: 260 });
const TIP = once([{ opacity: 0 }, { opacity: 1 }], { duration: 160, delay: 620 });
const FADE = once([{ opacity: 0 }, { opacity: 1 }], { duration: 420 });
const FLY = once([{ strokeDashoffset: 1, opacity: 1 }, { strokeDashoffset: 0, opacity: 1, offset: 0.55 }, { strokeDashoffset: 0, opacity: 0.35 }], { duration: 560 });
const LAND = once([{ transform: "scale(0)", opacity: 0 }, { transform: "scale(1.5)", opacity: 1, offset: 0.4 }, { transform: "scale(1)", opacity: 1 }], { duration: 420, delay: 280 });

/** A stroke over a pale court: a dark edge under it, as the page's own drawings have. */
function Stroke({ d, colour, late = false }: { d: string; colour: string; late?: boolean }) {
  const shape = { d, fill: "none", strokeLinecap: "round", strokeLinejoin: "round", pathLength: 1, strokeDasharray: 1 } as const;
  return (
    <>
      <path ref={late ? DRAW_NEXT : DRAW} {...shape} stroke="#000" strokeOpacity={0.55} strokeWidth={11} />
      <path ref={late ? DRAW_NEXT : DRAW} {...shape} stroke={colour} strokeWidth={6} />
    </>
  );
}

function Picture({ pick }: { pick: Pick | null }) {
  const { w, h, view } = PICTURE;
  const head = (p: Pick) => {
    const [[ax, ay], [bx, by]] = p.go;
    const way = Math.atan2(by - ay, bx - ax);
    const side = (turn: number) => `${bx - 24 * Math.cos(way + turn)} ${by - 24 * Math.sin(way + turn)}`;
    return `M${side(-0.5)}L${bx} ${by}L${side(0.5)}`;
  };
  return (
    <>
      <svg
        viewBox={`${view.x} ${view.y} ${view.w} ${view.h}`}
        preserveAspectRatio="xMidYMid slice"
        role="img"
        aria-label={`A squash player at the moment of the hit, standing tall over a low ball.${pick ? ` An orange line marks what they did, and a cyan arrow what to do: ${pick.title.toLowerCase()}.` : ""}`}
        className="absolute inset-0 size-full"
      >
        <image href={EXAMPLE_SWING} width={w} height={h} />
        {pick && (
          <g key={pick.id}>
            <Stroke d={`M${pick.did.map((p) => p.join(" ")).join("L")}`} colour={YOU_COLOUR} />
            <Stroke d={`M${pick.go.map((p) => p.join(" ")).join("L")}`} colour={GHOST_COLOUR} late />
            <g ref={TIP} fill="none" strokeLinecap="round" strokeLinejoin="round">
              <path d={head(pick)} stroke="#000" strokeOpacity={0.55} strokeWidth={11} />
              <path d={head(pick)} stroke={GHOST_COLOUR} strokeWidth={6} />
            </g>
          </g>
        )}
      </svg>
      {pick && (
        <p key={pick.id} ref={FADE} className="ghost-voice absolute inset-x-0 bottom-0 bg-black/85 px-4 py-3 text-[clamp(24px,6.6vw,30px)] leading-[1.1] text-balance">
          {pick.cue}
        </p>
      )}
    </>
  );
}

// The forehand back corner from above, a hundred units to the metre, with the front wall off the top of the picture.
const X = (from_side_m: number) => 100 * (FLOOR.width_m - from_side_m);
const Z = (from_front_m: number) => 100 * from_front_m;
const [TOP, BACK, SIDE] = [586, Z(FLOOR.length_m), X(0)];

function Corner({ shown, taps }: { shown: readonly Ball[]; taps: string }) {
  const inner = X(FLOOR.box_m + FLOOR.line_m / 2);
  const end = Z(FLOOR.box_end_m - FLOOR.line_m / 2);
  const words = { fontFamily: "var(--ghost-mono), ui-monospace, monospace", fontSize: 14, letterSpacing: "0.16em" };
  return (
    <svg viewBox={`200 ${TOP} 480 400`} role="img" aria-label="The back corner of a squash court from above, with a cyan box to land in and an orange mark where each ball bounced." className="absolute inset-0 size-full">
      <g fill="none" stroke="var(--line-strong)" strokeWidth={2}>
        <path d={`M${X(FLOOR.width_m / 2)} ${TOP}V${BACK}`} />
        <path d={`M${inner} ${TOP}V${end}H${SIDE}`} />
        <path d={`M200 ${BACK}H${SIDE}V${TOP}`} stroke="var(--soft)" strokeWidth={3} />
      </g>
      <rect x={X(BOX.wide)} y={Z(BOX.near)} width={100 * BOX.wide} height={Z(BOX.far) - Z(BOX.near)} fill={GHOST_COLOUR} fillOpacity={0.2} stroke={GHOST_COLOUR} strokeWidth={3} />
      <g aria-hidden {...words}>
        <text x={X(BOX.wide) - 12} y={Z(BOX.near) + 17} textAnchor="end" fill={GHOST_COLOUR}>
          LAND IN HERE
        </text>
        <text x={212} y={BACK - 12} fill="var(--muted-foreground)">
          BACK WALL
        </text>
      </g>
      {shown.map((b, i) => {
        const [x, y] = [X(b.x), Z(b.z)];
        const live = i === taps.length;
        return (
          <g key={i} opacity={live ? 1 : 0.5}>
            {live && <path ref={FLY} d={`M${x + (SIDE - x) * 0.35} ${TOP}L${x} ${y}`} pathLength={1} strokeDasharray={1} fill="none" stroke={YOU_COLOUR} strokeWidth={2.5} opacity={0.35} />}
            <circle ref={LAND} cx={x} cy={y} r={live ? 11 : 8} fill={live || taps[i] === "i" ? YOU_COLOUR : "#000"} stroke={YOU_COLOUR} strokeWidth={2.5} style={{ transformOrigin: `${x}px ${y}px` }} />
          </g>
        );
      })}
    </svg>
  );
}

/** A square for each ball counted: filled for in, hollow for out, faint for one still to come. */
function Squares({ marks }: { marks: string }) {
  return (
    <span aria-hidden className="grid grid-cols-20 gap-[3px]">
      {Array.from({ length: TEST_BALLS }, (_, i) => (
        <span key={i} className={cn("aspect-square border border-(--you)", marks[i] === "i" ? "bg-(--you)" : marks[i] ? "opacity-45" : "opacity-15")} />
      ))}
    </span>
  );
}

export function Try({ after, className }: { /** Where to go from here, once it's over. */ after: ReactNode; className?: string }) {
  const [step, setStep] = useState(0);
  const [pick, setPick] = useState<Pick | null>(null);
  const [taps, setTaps] = useState("");
  const counted = taps.length === BALLS.length;
  const marks = SO_FAR + taps;
  const hits = marks.split("i").length - 1;
  const end = counted ? endOf(taps) : null;
  // The button just pressed is gone, so whoever is on a keyboard or hearing the page carries on from the new heading.
  const heading = useRef<HTMLHeadingElement>(null);
  const card = useRef<HTMLElement>(null);
  const begun = useRef(false);
  useEffect(() => {
    if (begun.current) heading.current?.focus({ preventScroll: true });
  }, [step, counted]);
  // On a small phone the button is a screen below the picture, and the next step happens in the picture.
  useEffect(() => {
    if (!begun.current || !card.current || card.current.getBoundingClientRect().top >= 0) return;
    card.current.scrollIntoView({ block: "start", behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  }, [step]);
  const goTo = (next: number) => {
    begun.current = true;
    setStep(next);
  };
  const again = () => {
    goTo(0);
    setPick(null);
    setTaps("");
  };
  return (
    <section ref={card} aria-label="Try it" className={cn("ghost-hud relative flex min-w-0 scroll-mt-3 flex-col bg-black", className)}>
      <div className="flex items-center justify-between gap-3 px-4 pt-3.5 pb-3 sm:px-5">
        <ol className="flex min-w-0 flex-wrap items-center gap-x-2 min-[390px]:gap-x-2.5 sm:gap-x-5">
          {STEPS.map((name, i) => (
            <li key={name} aria-current={i === step ? "step" : undefined} className={cn(mono.label, "tracking-[0.08em]! whitespace-nowrap min-[390px]:tracking-[0.12em]! sm:tracking-[0.2em]!", i === step ? "text-foreground" : "text-muted-foreground opacity-70 max-[374px]:hidden")}>
              {name}
            </li>
          ))}
        </ol>
        <Tag tone="mock">MOCK</Tag>
      </div>

      <div className="relative aspect-6/5 w-full overflow-hidden border-y">
        {step === 0 && <Picture pick={pick} />}
        {step === 1 && <Corner shown={BALLS.slice(0, taps.length + 1)} taps={taps} />}
        {step === 2 && end && (
          <div ref={FADE} className="absolute inset-0 grid grid-cols-2 content-center gap-5 px-4 sm:gap-10 sm:px-8">
            <Big count={end.before} label="First count" dim />
            <Big count={end.after} label="2 weeks later" />
          </div>
        )}
      </div>

      <div className="flex min-h-[300px] flex-col justify-between gap-4 p-4 sm:min-h-[306px] sm:p-5">
        {step === 0 && (
          <>
            <div className="flex flex-col gap-3">
              <h2 ref={heading} tabIndex={-1} className="text-[19px] leading-snug text-balance outline-none">You&apos;re the coach. What&apos;s the one thing {NAME} should fix?</h2>
              <div role="group" aria-label="The one fix" className="flex flex-col">
                {PICKS.map((p) => (
                  <button key={p.id} type="button" aria-pressed={pick === p} onClick={() => setPick(p)} className={cn("flex min-h-11 items-center gap-3 border-t text-left text-[16px] transition-colors last:border-b hover:text-foreground", pick === p ? "text-foreground" : "text-(--soft)")}>
                    <span aria-hidden className={cn("size-2 shrink-0 border border-(--ghost)", pick === p && "bg-(--ghost)")} />
                    {p.title}
                  </button>
                ))}
              </div>
            </div>
            <Button disabled={!pick} onClick={() => goTo(1)} className="h-13 w-full whitespace-normal!">
              Count {NAME}&apos;s shots <ArrowRight aria-hidden />
            </Button>
          </>
        )}

        {step === 1 && (
          <>
            <div className="flex flex-col gap-3">
              <h2 ref={heading} tabIndex={-1} className="text-[19px] leading-snug outline-none">{counted ? `${hits} of ${TEST_BALLS} went in. That's the first count.` : `${NAME} has hit ${SO_FAR.length}. You call the last ${BALLS.length}.`}</h2>
              <Squares marks={marks} />
              <p aria-live="polite" className="flex items-baseline justify-between gap-3">
                <span className={cn(mono.value, "text-[14px]")}>
                  <span className="text-(--you)">{hits} in</span>
                  <span className="text-(--soft)">
                    {" "}
                    of {marks.length}
                  </span>
                </span>
                {!counted && <span className="sr-only">{BALLS[taps.length].words}</span>}
                <Label className="tracking-[0.12em]!">{counted ? "Counted by you" : `Ball ${marks.length + 1} of ${TEST_BALLS}`}</Label>
              </p>
            </div>
            {counted ? (
              <Button onClick={() => goTo(2)} className="h-16 w-full">
                Jump 2 weeks ahead <ArrowRight aria-hidden />
              </Button>
            ) : (
              <div className="grid grid-cols-2 gap-3 [touch-action:manipulation]">
                <Button onClick={() => setTaps(`${taps}i`)} className="h-16 text-[20px]!">
                  In
                </Button>
                <Button variant="outline" onClick={() => setTaps(`${taps}o`)} className="h-16 text-[20px]!">
                  Out
                </Button>
              </div>
            )}
          </>
        )}

        {step === 2 && end && (
          <>
            <div role="status" className="flex flex-col gap-2">
              <h2 ref={heading} tabIndex={-1} className="text-[19px] leading-snug text-pretty outline-none">{VERDICT_WORDS[end.means]}</h2>
              <p className="text-[14.5px] leading-relaxed text-pretty text-(--soft)">
                {NAME} is made up. {end.means === "level" ? "The answer isn't fixed: it comes from the balls you called." : "With a real player, you do the counting and this is what you both see."}
              </p>
            </div>
            <div className="flex flex-col gap-2">
              {after}
              <Button variant="ghost" onClick={again} className="self-start px-0!">
                <RotateCcw aria-hidden /> Go again
              </Button>
            </div>
          </>
        )}
      </div>
    </section>
  );
}
