"use client";

// What a player films with, and where to put it. One phone in a friend's hand is enough to start; every phone after
// that adds a side, and a watch adds the wrist. Each choice says what it gives, and nothing here claims to measure the
// ball or to decide In or Out.

import { Check, ExternalLink, Minus } from "lucide-react";
import { Segment, Segments } from "@/components/ghost/blocks";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { BRAND } from "../coach/brand";
import { DISPLAY, Label } from "../coach/bits";
import { boxOf, courtSide, floorFor, type CourtAim, type Hand, type Plan } from "../coach/plan";
import { TENNIS } from "../coach/courts";
import { spotOf } from "../coach/spots";
import { SPORTS, type Sport } from "../coach/words";
import { FLOOR } from "../ghost/target/target";

export const PHONES = [1, 2, 3, 4] as const;
export type Kit = { phones: (typeof PHONES)[number]; watch: boolean };
export const KIT_KEY = "ghost.film.kit.v1";
export const START_KIT: Kit = { phones: 1, watch: false };
export function parseKit(raw: string | null): Kit {
  try {
    const v = JSON.parse(raw ?? "null") as Partial<Kit> | null;
    return { phones: PHONES.find((p) => p === v?.phones) ?? 1, watch: v?.watch === true };
  } catch {
    return START_KIT;
  }
}

/** A phone on the plan: where it stands, which way it looks (degrees, 0 = up the page), and what it is for. */
type Spot = { at: [number, number]; look: number; where: string; sees: string };
const SPOTS: Record<Sport, [Spot, Spot, Spot]> = {
  squash: [
    { at: [120, 262], look: 0, where: "Behind you", sees: "The whole shot, and where it lands. Outside the glass or up in the gallery is best." },
    { at: [54, 196], look: 90, where: "Side on", sees: "Your swing. On the floor by the other side wall, out of your way." },
    { at: [178, 266], look: 4, where: "Behind the glass, or up in the gallery, on your shot's side", sees: "Down the wall, for how tight and how deep it is." },
  ],
  tennis: [
    { at: [120, 270], look: 0, where: "Behind you", sees: "The whole shot, and where it lands. On the back fence, as high as you can." },
    { at: [206, 236], look: -90, where: "Side on", sees: "Your swing. On the side fence, level with you." },
    { at: [186, 16], look: 205, where: "The far end", sees: "Where the ball lands, close up." },
  ],
  golf: [
    { at: [112, 264], look: 0, where: "Down the line", sees: "Behind you, looking at the target, at hand height. Your swing, and which way the ball starts." },
    { at: [212, 170], look: -90, where: "Face on", sees: "Level with the ball, facing your chest. Your weight, and where the ball sits in your stance." },
    { at: [156, 264], look: -16, where: "Low, and at least 2 metres behind the ball", sees: "The club meeting the ball. Zoom in. Don't move it closer: the club has to miss it." },
  ],
  other: [
    { at: [120, 262], look: 0, where: "Behind you", sees: "The whole shot, and where it goes." },
    { at: [208, 190], look: -90, where: "Side on", sees: "Your swing, feet included." },
    { at: [190, 34], look: 215, where: "Where it lands", sees: "In or out, close up." },
  ],
};
const YOU: Record<Sport, [number, number]> = { squash: [150, 196], tennis: [128, 236], golf: [98, 170], other: [120, 190] };

/** The squash shot being counted, so the plan shows its own box and side. */
export type Court = { aim: CourtAim; hand: Hand };
/** A ready-made tennis shot, so the plan shows where it lands and where it's hit from. Other sports' are drawn the same
 *  for every shot: which way to look is all that matters there. */
export type Ready = Pick<Plan, "aim" | "hand">;
const readyOn = (ready?: Ready) => {
  const spot = ready && spotOf(ready);
  if (!spot || spot.sport !== "tennis") return null;
  const turn = spot.sided && ready.hand === "left" ? -1 : 1;
  const by = 214 / TENNIS.long;
  const put = ([x, z]: readonly [number, number, number?]): [number, number] => [120 + turn * x * by, 240 - z * by];
  return { target: spot.scene.target.map((ring) => ring.map(put)), you: spot.scene.you ? put(spot.scene.you) : null };
};
const WALLS = { left: 43, front: 20, wide: 154, long: 234 };
/** A place on the squash court's floor, in metres from the shot's own side wall and the front wall, on the drawing. */
const onCourt = (x_m: number, z_m: number, left: boolean): [number, number] => {
  const x = (x_m / FLOOR.width_m) * WALLS.wide;
  return [left ? WALLS.left + x : WALLS.left + WALLS.wide - x, WALLS.front + (z_m / FLOOR.length_m) * WALLS.long];
};
const isLeft = (court?: Court) => court !== undefined && courtSide(court.hand, court.aim.stroke) === "left";

export function Ground({ sport, court, ready }: { sport: Sport; court?: Court; ready?: Ready }) {
  const line = { stroke: "var(--line-strong)", fill: "none" };
  const aim = { stroke: "var(--ghost)", fill: "none" };
  if (sport === "squash") {
    return (
      <>
        <rect x={43} y={20} width={154} height={234} {...line} />
        <path d="M43 20H197" stroke="var(--soft)" strokeWidth={3} />
        <path d="M43 150.6H197M120 150.6V254M43 189H81.4V150.6M158.6 150.6V189H197" {...line} />
        {court ? <Box court={court} /> : <rect x={173} y={189} width={24} height={36} {...aim} />}
      </>
    );
  }
  if (sport === "tennis") {
    return (
      <>
        <rect x={70.6} y={26} width={98.8} height={214} {...line} />
        <path d="M83 26V240M157 26V240M83 75.4H157M83 190.6H157M120 75.4V190.6" {...line} />
        <path d="M60 133H180" stroke="var(--soft)" strokeWidth={2} />
        {readyOn(ready)?.target.map((ring, i) => <polygon key={i} points={ring.join(" ")} {...aim} />) ?? <rect x={120} y={28} width={37} height={36} {...aim} />}
      </>
    );
  }
  if (sport === "golf") {
    return (
      <>
        <path d="M120 166V52" stroke="var(--line-strong)" strokeDasharray="2 5" />
        <circle cx={120} cy={36} r={13} {...aim} />
        <path d="M120 36V16L132 21L120 26" {...aim} />
        <circle cx={120} cy={171} r={2.5} fill="var(--foreground)" />
      </>
    );
  }
  return (
    <>
      <path d="M120 176V74" stroke="var(--line-strong)" strokeDasharray="2 5" />
      <rect x={98} y={32} width={44} height={34} {...aim} />
    </>
  );
}

function Box({ court }: { court: Court }) {
  const f = floorFor(court.aim);
  const [a, b] = [onCourt(f.x_m - f.half_width_m, f.z_m - f.half_length_m, isLeft(court)), onCourt(f.x_m + f.half_width_m, f.z_m + f.half_length_m, isLeft(court))];
  return <rect x={Math.min(a[0], b[0])} y={a[1]} width={Math.abs(b[0] - a[0])} height={b[1] - a[1]} stroke="var(--ghost)" fill="none" />;
}

/** Where the player stands and the phones go. On a squash court that follows the shot: the other side swaps them over,
 *  a drop is played from further up, and the phone on the floor keeps out of a cross-court's box. */
function placed(sport: Sport, court?: Court, ready?: Ready): { you: [number, number]; spots: readonly Spot[] } {
  const you = readyOn(ready)?.you;
  if (you) {
    const [back, side, far] = SPOTS.tennis;
    return { you, spots: [back, { ...side, at: [side.at[0], Math.min(you[1], 240)] }, far] };
  }
  if (sport !== "squash" || !court) return { you: YOU[sport], spots: SPOTS[sport] };
  const { deep, far } = boxOf(court.aim.shot);
  const y = deep || far ? YOU.squash[1] : 122;
  const [back, side, corner] = SPOTS.squash;
  const spots = [back, deep && far ? { ...side, at: [side.at[0], 130] as [number, number], look: 122 } : { ...side, at: [side.at[0], y] as [number, number] }, corner];
  if (!isLeft(court)) return { you: [YOU.squash[0], y], spots };
  return { you: [240 - YOU.squash[0], y], spots: spots.map((s) => ({ ...s, at: [240 - s.at[0], s.at[1]], look: -s.look })) };
}

/** The court from above, with the phones on it. */
export function KitPlan({ sport, phones, court, ready, className }: { sport: Sport; phones: number; court?: Court; ready?: Ready; className?: string }) {
  const { you: [x, y], spots } = placed(sport, court, ready);
  return (
    <svg viewBox="0 0 240 288" role="img" aria-label={`From above: you, the target, and ${phones === 1 ? "one phone behind you" : `${Math.min(phones, 3)} phones round you`}.`} className={cn("mx-auto block h-auto w-full max-w-[300px]", className)}>
      <Ground sport={sport} court={court} ready={ready} />
      {spots.map((s, i) => {
        const on = i < phones;
        return (
          <g key={i} transform={`translate(${s.at[0]} ${s.at[1]})`} opacity={on ? 1 : 0.28}>
            {on && <path d="M0 0L-26 -62M0 0L26 -62" stroke="var(--foreground)" strokeOpacity={0.35} transform={`rotate(${s.look})`} />}
            <rect x={-9} y={-9} width={18} height={18} fill={on ? "var(--foreground)" : "#000"} stroke="var(--foreground)" />
            <text y={4} textAnchor="middle" fontSize={11} fill={on ? "#000" : "var(--foreground)"} style={{ fontFamily: "var(--ghost-mono), ui-monospace, monospace" }}>
              {i + 1}
            </text>
          </g>
        );
      })}
      <circle cx={x} cy={y} r={6} fill="var(--you)" />
      <text x={x} y={y - 12} textAnchor="middle" fontSize={9.5} letterSpacing="0.12em" fill="var(--you)" style={{ fontFamily: "var(--ghost-mono), ui-monospace, monospace" }}>
        YOU
      </text>
    </svg>
  );
}

const LOGGER = "https://www.tszheichoi.com/sensorlogger";

function Steps({ kit }: { kit: Kit }) {
  const several = kit.phones > 1;
  const steps: [string, string][] = [
    ["Camera", `Normal video with the sound on, not slow motion, which stretches the sound ${BRAND} listens to.`],
    ["Hold it", several ? "Tripods, a bag, a fence or a friend's hand. Any mix will do." : "Lean it on a bag, or give it to a friend. It doesn't need a tripod."],
    ...(kit.watch ? ([["Watch", "On your hitting wrist. Start it recording before the first ball, in the Sensor Logger app."]] as [string, string][]) : []),
    ["Record", several ? `Start every phone, whenever you like, and leave them all running. ${BRAND} lines them up by the sound of the ball.` : `Start it and leave it running until you've finished. ${BRAND} finds each ball by its sound.`],
    ...(several ? ([["After", "Send every video to one phone. AirDrop is quickest, and WhatsApp works too."]] as [string, string][]) : []),
  ];
  return (
    <dl className="flex flex-col">
      {steps.map(([k, v]) => (
        <div key={k} className="grid grid-cols-[72px_1fr] items-baseline gap-3 border-t py-3 last:border-b">
          <dt className={cn(mono.label, "text-muted-foreground")}>{k}</dt>
          <dd className="text-[15px] leading-relaxed text-pretty">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

function Watch() {
  return (
    <section className="flex flex-col gap-3">
      <h2 className="text-[21px] leading-tight">Setting the watch up, once.</h2>
      <ol className="flex list-decimal flex-col gap-2 pl-5 text-[15px] leading-relaxed marker:text-muted-foreground">
        <li>
          Get{" "}
          <a href={LOGGER} target="_blank" rel="noreferrer" className="underline underline-offset-4">
            Sensor Logger <ExternalLink aria-hidden className="inline size-3.5 align-[-2px]" />
          </a>{" "}
          on your iPhone and your watch. It&apos;s somebody else&apos;s app, and recording on the watch is free.
        </li>
        <li>On the watch, swipe to Watch Only Mode, then turn on Wrist Motion and Heart Rate. Heart Rate is what keeps it recording.</li>
        <li>Before you start, tap Start Recording on the watch. Stop it when you finish, and keep your phone near until it has come across.</li>
        <li>On the phone, export that recording as &ldquo;CSV in Zip File&rdquo; and save it to Files. You&apos;ll choose it here, after your videos.</li>
      </ol>
    </section>
  );
}

function Gets({ kit, sport }: { kit: Kit; sport: Sport }) {
  const rows: [boolean, string][] = [
    [true, "Your hits found by their sound, ready to mark In or Out"],
    [true, "One that went in beside one that didn't"],
    [kit.phones >= 2, kit.phones >= 2 ? `Each ball from ${kit.phones === 4 ? "every side" : `${kit.phones} sides`} at the same moment` : "Each ball from two sides or more (needs another phone)"],
    [kit.watch, kit.watch ? "How fast your wrist turned on every ball, In against Out" : "How fast your wrist turned (needs an Apple Watch)"],
    [kit.watch, kit.watch ? "Only your own shots, when two of you are hitting" : "Only your own shots when two of you are hitting (needs an Apple Watch)"],
  ];
  return (
    <section className="flex flex-col gap-3">
      <h2 className="text-[21px] leading-tight">What you get.</h2>
      <ul className="flex flex-col">
        {rows.map(([yes, words]) => (
          <li key={words} className={cn("flex items-baseline gap-3 border-t py-2.5 text-[15px] leading-snug last:border-b", !yes && "text-muted-foreground")}>
            {yes ? <Check aria-label="Yes" className="size-4 shrink-0 translate-y-0.5" /> : <Minus aria-label="Not with this kit" className="size-4 shrink-0 translate-y-0.5" />}
            {words}
          </li>
        ))}
      </ul>
      <p className="text-[14px] leading-relaxed text-(--soft)">You decide what went in. {BRAND} doesn&apos;t follow the ball or measure its speed.{sport !== "squash" && " Finding hits by sound has only been tested on squash so far. If it misses some, you can add them."}</p>
    </section>
  );
}

export function KitScreen({ sport, court, ready, onSport, kit, onKit }: { sport: Sport; court?: Court; ready?: Ready; /** Given when no shot has been set, so the sport has to be asked. */ onSport?: (s: Sport) => void; kit: Kit; onKit: (k: Kit) => void }) {
  const spots = SPOTS[sport].slice(0, kit.phones);
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-10 lg:grid-cols-2 lg:gap-x-20">
      <div className="flex min-w-0 flex-col gap-7">
        <h1 className={cn(DISPLAY, "text-[clamp(40px,11.4vw,64px)] leading-[1.0] text-balance")}>Film it on what you&apos;ve got.</h1>
        {onSport && (
          <Segments aria-label="Sport" className="[&>*]:min-w-0! [&>*]:flex-1 [&>*]:px-2!">
            {SPORTS.map((s) => (
              <Segment key={s} pressed={sport === s} onClick={() => onSport(s)}>
                {s}
              </Segment>
            ))}
          </Segments>
        )}
        <div className="flex flex-col gap-2.5">
          <Label>Phones or tablets</Label>
          <Segments aria-label="How many phones or tablets" className="[&>*]:min-w-0! [&>*]:flex-1">
            {PHONES.map((n) => (
              <Segment key={n} pressed={kit.phones === n} onClick={() => onKit({ ...kit, phones: n })}>
                {n === 4 ? "4+" : n}
              </Segment>
            ))}
          </Segments>
        </div>
        <div className="flex flex-col gap-2.5">
          <Label>Watch</Label>
          <Segments aria-label="Watch" className="[&>*]:flex-1">
            <Segment pressed={!kit.watch} onClick={() => onKit({ ...kit, watch: false })}>
              No watch
            </Segment>
            <Segment pressed={kit.watch} onClick={() => onKit({ ...kit, watch: true })}>
              Apple Watch
            </Segment>
          </Segments>
        </div>
        <Gets kit={kit} sport={sport} />
      </div>
      <div className="flex min-w-0 flex-col gap-8">
        <figure className="flex flex-col gap-5">
          <KitPlan sport={sport} phones={kit.phones} court={court} ready={ready} />
          <figcaption>
            <ol className="flex flex-col">
              {spots.map((s, i) => (
                <li key={s.where} className="grid grid-cols-[28px_1fr] items-baseline gap-3 border-t py-3 last:border-b">
                  <span className="grid size-[18px] translate-y-[3px] place-items-center bg-foreground font-mono text-[11px] text-black">{i + 1}</span>
                  <span className="text-[15px] leading-relaxed">
                    {s.where}. <span className="text-(--soft)">{s.sees}</span>
                  </span>
                </li>
              ))}
              {kit.phones === 4 && (
                <li className="grid grid-cols-[28px_1fr] items-baseline gap-3 border-b py-3">
                  <span className="grid size-[18px] translate-y-[3px] place-items-center border font-mono text-[11px]">+</span>
                  <span className="text-[15px] leading-relaxed">
                    Anywhere else. <span className="text-(--soft)">There&apos;s no limit, as long as each one can hear the ball.</span>
                  </span>
                </li>
              )}
            </ol>
          </figcaption>
        </figure>
        <Steps kit={kit} />
        {kit.watch && <Watch />}
      </div>
    </div>
  );
}
