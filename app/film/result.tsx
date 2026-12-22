"use client";

// The end of a filmed practice: the count, one that went in beside one that didn't, and, with a watch, the wrist on
// each. The count is the player's own, COUNTED BY HAND. The wrist is MEASURED by the watch, and In is only said to
// differ from Out when a gap that size is rarely luck.

import { useState } from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { HonestyTag, Segment } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { Big, ByHand, DISPLAY, Label } from "../coach/bits";
import { YOU_COLOUR } from "../ghost/colours";
import { Beside, clipName, type Seen } from "./angles";
import { onClip, type Take } from "./line-up";
import { ENOUGH, anglesAt, lettersOf, wristOf, type Clip, type Mark, type Shot, type Wrist } from "./session";

const WRIST: Record<Wrist["unit"], { title: string; unit: string; say: (v: number) => string; most: string }> = {
  turn: { title: "How fast your wrist turned just before the hit", unit: "°/s", say: (v) => Math.round(v).toLocaleString("en-GB"), most: "turned faster" },
  pull: { title: "How hard your swing pulled on your wrist just before the hit", unit: "g", say: (v) => v.toFixed(1), most: "pulled harder" },
};

function WristPart({ wrist }: { wrist: Wrist }) {
  const w = WRIST[wrist.unit];
  const more = wrist.in > wrist.out ? "went in" : "missed";
  return (
    <section className="flex flex-col gap-4">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-2">
        <h2 className="text-[21px] leading-tight text-balance">{w.title}.</h2>
        <HonestyTag label="MEASURED" />
      </div>
      <dl className="grid grid-cols-2 gap-6 border-y py-5">
        {([["In", wrist.in, wrist.ins], ["Out", wrist.out, wrist.outs]] as const).map(([name, v, n]) => (
          <div key={name} className="flex min-w-0 flex-col gap-1.5">
            <dt>
              <Label>
                {name}, middle of {n}
              </Label>
            </dt>
            <dd className={cn(DISPLAY, "text-[clamp(34px,10vw,56px)] leading-none")} style={{ color: YOU_COLOUR }}>
              {w.say(v)}
              <span className={cn(mono.value, "pl-1.5 text-[13px] text-(--soft)")}>{w.unit}</span>
            </dd>
          </div>
        ))}
      </dl>
      <p className="text-[15px] leading-relaxed text-(--soft)">
        {wrist.differs === null ? `Too few to compare yet. It takes at least ${ENOUGH} that went in and ${ENOUGH} that didn't.` : wrist.differs ? `The ones that ${more} ${w.most}, by more than luck usually gives. That doesn't say it's why.` : "No clear difference between them. A gap this size is often just luck."}
      </p>
    </section>
  );
}

function Choose({ words, n, of, onGo }: { words: string; n: number; of: number; onGo: (n: number) => void }) {
  return (
    <span className="flex items-center justify-between gap-1">
      <Button type="button" variant="outline" aria-label={`Another that ${words}: the one before`} disabled={of < 2} onClick={() => onGo((n + of - 1) % of)} className="size-11 p-0!">
        <ChevronLeft aria-hidden />
      </Button>
      <span className={cn(mono.value, "text-[13px] text-(--soft)")}>
        {n + 1} of {of}
      </span>
      <Button type="button" variant="outline" aria-label={`Another that ${words}: the one after`} disabled={of < 2} onClick={() => onGo((n + 1) % of)} className="size-11 p-0!">
        <ChevronRight aria-hidden />
      </Button>
    </span>
  );
}

type Film = { takes: readonly Take[]; clips: readonly Clip[]; files: readonly File[]; shots: readonly Shot[] };

/** Any In beside any Out, from the same phone when one saw both. */
function InBesideOut({ takes, clips, files, shots }: Film) {
  const [pick, setPick] = useState({ in: 0, out: 0 });
  const [angle, setAngle] = useState<number | null>(null);
  const of = (mark: Mark) => shots.filter((s) => s.mark === mark && anglesAt(takes[s.take], clips, s.t).length > 0);
  const [ins, outs] = [of("in"), of("out")];
  const [a, b] = [ins[Math.min(pick.in, ins.length - 1)], outs[Math.min(pick.out, outs.length - 1)]];
  if (!a || !b) return null;
  const sides = (s: Shot): Seen[] => anglesAt(takes[s.take], clips, s.t).map((p) => ({ clip: p.clip, file: files[p.clip], at: onClip(p, s.t) }));
  const [as, bs] = [sides(a), sides(b)];
  const both = as.filter((s) => bs.some((x) => x.clip === s.clip));
  const from = both.find((s) => s.clip === angle) ?? both[0] ?? as[0];
  const beside = bs.find((s) => s.clip === from.clip) ?? bs[0];
  return (
    <section className="flex flex-col gap-4">
      <h2 className="text-[21px] leading-tight">One that went in, beside one that didn&apos;t.</h2>
      {both.length > 1 && (
        <div role="group" aria-label="Which clip" className="flex flex-wrap gap-2">
          {both.map((s) => (
            <Segment key={s.clip} pressed={s.clip === from.clip} onClick={() => setAngle(s.clip)}>
              {clipName(s.clip)}
            </Segment>
          ))}
        </div>
      )}
      <Beside a={from} b={beside} words={["In", "Out"]} />
      <div className="grid grid-cols-2 gap-2">
        <Choose words="went in" n={ins.indexOf(a)} of={ins.length} onGo={(n) => setPick({ ...pick, in: n })} />
        <Choose words="missed" n={outs.indexOf(b)} of={outs.length} onGo={(n) => setPick({ ...pick, out: n })} />
      </div>
    </section>
  );
}

export function ResultScreen({ film, goal, most, onUse, onBack }: { film: Film; /** Balls this count asked for. */ goal: number | null; /** Balls one count can hold. */ most: number; onUse?: (letters: string) => void; onBack: () => void }) {
  const letters = lettersOf(film.shots, most);
  const all = lettersOf(film.shots, Infinity);
  const wrist = wristOf(film.shots);
  const hit = (s: string) => s.split("i").length - 1;
  if (!all) return null;
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-12 lg:grid-cols-2 lg:gap-x-20">
      <div className="flex min-w-0 flex-col gap-6">
        <Big count={{ at: 0, kind: "practice", hit: hit(all), of: all.length }} label="From your video" />
        <ByHand />
        {onUse && (
          <div className="flex flex-col gap-3 pt-2">
            <Button type="button" onClick={() => onUse(letters)} className="h-14 w-full">
              Use {hit(letters)} of {letters.length} as my count
            </Button>
            {all.length > most && <p className="text-[14px] leading-relaxed text-(--soft)">A count is {most} balls, so it uses the first {most}.</p>}
            {goal !== null && letters.length < goal && <p className="text-[14px] leading-relaxed text-(--soft)">You were asked for {goal}. {letters.length} still counts, it just says less.</p>}
          </div>
        )}
        <Button type="button" variant="outline" onClick={onBack} className="h-12 self-start">
          Back to the balls
        </Button>
        {wrist && <WristPart wrist={wrist} />}
      </div>
      <div className="min-w-0">
        <InBesideOut {...film} />
      </div>
    </div>
  );
}
