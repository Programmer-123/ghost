"use client";

// The pieces the coach screens share: a count drawn big, the before and after, the chart of every count, the plan as
// the player sees it, and the box that sends a message. Orange is what the player did, cyan is the target and the fix.
// Every count here was tapped in by a person, and says so.

import { useId, useState, type ComponentProps, type ReactNode } from "react";
import { ArrowRight, Check, Copy, Send } from "lucide-react";
import { MockNote, Tag } from "@/components/ghost/blocks";
import { Button, asButton, type Variant } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { YOU_COLOUR } from "../ghost/colours";
import { CourtView } from "../ghost/target/court-view";
import { courtSide, firstOf, nextRetest, rate, retestsOf, targetOf, whole, type Count, type Plan } from "./plan";
import { asSet, stepOf } from "./practice";
import { stepWords } from "./practice-words";
import { useCanShare } from "./use-page";
import { KIND_WORDS, capital, day, outcome, retestName, shotWords, tapeWords, targetWords } from "./words";

export const DISPLAY = "ghost-swing-display";

/** A link that looks like a button. */
export function LinkButton({ variant = "default", className, ...props }: ComponentProps<"a"> & { variant?: Variant }) {
  return <a {...props} {...asButton(variant, className)} />;
}

export function Label({ className, ...props }: ComponentProps<"span">) {
  return <span {...props} className={cn(mono.label, "text-muted-foreground", className)} />;
}

export const MadeUp = ({ className }: { className?: string }) => <MockNote className={className}>Made-up player and made-up counts, to show you the page.</MockNote>;

// ---- counts -------------------------------------------------------------------------------------------------------

/** A square for each ball, the ones that went in filled. The order they were hit in isn't kept. */
function Balls({ count, dim }: { count: Count; dim?: boolean }) {
  return (
    <span aria-hidden className="grid w-full max-w-60 grid-cols-10 gap-[3px] sm:gap-1">
      {Array.from({ length: count.of }, (_, i) => (
        <span key={i} className="aspect-square border" style={{ borderColor: YOU_COLOUR, background: i < count.hit ? YOU_COLOUR : "none", opacity: (i < count.hit ? 1 : 0.4) * (dim ? 0.5 : 1) }} />
      ))}
    </span>
  );
}

/** One count, big. */
export function Big({ count, label, when, dim = false }: { count: Count; label: string; when?: string; dim?: boolean }) {
  return (
    <div className="flex min-w-0 flex-col gap-2">
      <Label>{label}</Label>
      <span className="grid items-baseline" style={{ color: dim ? undefined : YOU_COLOUR, opacity: dim ? 0.6 : 1 }}>
        {/* Holds the full height, so a smaller 100 still lines up with the count beside it. */}
        <span aria-hidden="true" className={cn(DISPLAY, "invisible col-start-1 row-start-1 text-[clamp(56px,17vw,96px)]")}>
          0<span className="text-[0.5em]">%</span>
        </span>
        <span className={cn(DISPLAY, "col-start-1 row-start-1", count.hit === count.of ? "text-[clamp(46px,14vw,84px)]" : "text-[clamp(56px,17vw,96px)]")}>
          {rate(count)}
          <span className="text-[0.5em]">%</span>
        </span>
      </span>
      <span className={cn(mono.value, "text-[14px] text-(--soft)")}>
        {count.hit} of {count.of} in
      </span>
      <Balls count={count} dim={dim} />
      {when && <Label className="pt-1">{when}</Label>}
    </div>
  );
}

/** The first count beside the newest re-test. `dates` off leaves the calendar out, for the made-up player. */
export function BeforeAfter({ plan, dates = true }: { plan: Plan; dates?: boolean }) {
  const o = outcome(plan);
  if (!o) return null;
  return (
    <div className="grid grid-cols-2 gap-6 sm:gap-10">
      <Big count={o.before} label="First count" when={dates ? day(o.before.at) : undefined} dim />
      <Big count={o.after} label={dates ? retestName(plan, retestsOf(plan).length - 1) : "2 weeks later"} when={dates ? day(o.after.at) : undefined} />
    </div>
  );
}

const CHART = { w: 360, h: 176, left: 34, right: 14, top: 14, bottom: 26 };

/** Every count over time. Tap or point at one to read it; the rows under it say the same in words. */
export function CountsChart({ plan, now }: { plan: Plan; now: number }) {
  const [on, setOn] = useState<number | null>(null);
  const counts = plan.counts.filter((c) => !c.other && asSet(c)); // one made easier or harder can't sit on the same line
  const first = firstOf(plan);
  if (!first || counts.length < 2) return null;
  const due = nextRetest(plan);
  const [from, to] = [counts[0].at, Math.max(due ?? 0, counts[counts.length - 1].at, Math.min(now, due ?? now))];
  const X = (at: number) => CHART.left + ((at - from) / Math.max(1, to - from)) * (CHART.w - CHART.left - CHART.right - 8) + 4;
  const Y = (pct: number) => CHART.top + (1 - pct / 100) * (CHART.h - CHART.top - CHART.bottom);
  const path = counts.map((c, i) => `${i ? "L" : "M"}${X(c.at).toFixed(1)} ${Y(rate(c)).toFixed(1)}`).join("");
  const seen = on === null ? null : counts[on];
  const axis = { fontFamily: "var(--ghost-mono), ui-monospace, monospace", fontSize: 10, letterSpacing: "0.08em" };
  return (
    <figure className="flex w-full max-w-[600px] flex-col gap-1">
      <figcaption className="flex min-h-5 items-baseline justify-between gap-3">
        <Label>Balls in, %</Label>
        <span aria-live="polite" className={cn(mono.value, "text-[12.5px] text-(--soft)")}>
          {seen && `${KIND_WORDS[seen.kind]}, ${day(seen.at)}: ${seen.hit} of ${seen.of}`}
        </span>
      </figcaption>
      <svg viewBox={`0 0 ${CHART.w} ${CHART.h}`} className="block h-auto w-full" role="img" aria-label={`Counts over time: ${counts.map((c) => `${day(c.at)} ${rate(c)}%`).join(", ")}.`} onPointerLeave={() => setOn(null)}>
        {[0, 50, 100].map((v) => (
          <g key={v}>
            <line x1={CHART.left} x2={CHART.w - CHART.right} y1={Y(v)} y2={Y(v)} stroke="var(--line)" />
            <text x={CHART.left - 8} y={Y(v) + 3.5} textAnchor="end" fill="var(--muted-foreground)" {...axis}>
              {v}
            </text>
          </g>
        ))}
        {due !== null && (
          <g>
            <line x1={X(due)} x2={X(due)} y1={CHART.top} y2={Y(0)} stroke="var(--ghost)" strokeDasharray="2 4" />
            <text x={X(due)} y={CHART.h - 8} textAnchor="end" fill="var(--soft)" {...axis}>
              {`${retestName(plan).toUpperCase()} ${day(due).toUpperCase()}`}
            </text>
          </g>
        )}
        <text x={CHART.left} y={CHART.h - 8} fill="var(--soft)" {...axis}>
          {day(from).toUpperCase()}
        </text>
        <path d={path} fill="none" stroke={YOU_COLOUR} strokeWidth={1.5} strokeLinejoin="round" opacity={0.75} />
        {counts.map((c, i) => {
          const test = c.kind !== "practice";
          // Under the point when a count just beside it sits higher, so the two don't run together.
          const under = counts.some((o, j) => j !== i && Math.abs(X(o.at) - X(c.at)) < 34 && rate(o) > rate(c));
          return (
            <g key={i} onPointerEnter={() => setOn(i)} onClick={() => setOn(i)}>
              <circle cx={X(c.at)} cy={Y(rate(c))} r={16} fill="transparent" />
              <circle cx={X(c.at)} cy={Y(rate(c))} r={(test ? 5 : 3.5) + (on === i ? 1.5 : 0)} fill={test ? YOU_COLOUR : "#000"} stroke={test ? "#000" : YOU_COLOUR} strokeWidth={test ? 2 : 1.5} />
              {test && (
                <text x={X(c.at)} y={Y(rate(c)) + (under ? 19 : -11)} textAnchor={i === 0 ? "start" : "middle"} fill="var(--foreground)" {...axis} fontSize={12}>
                  {rate(c)}%
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </figure>
  );
}

/** Every count in words, newest first. */
export function CountRows({ plan, onDrop }: { plan: Plan; /** The coach can take one out. */ onDrop?: (c: Count) => void }) {
  const [picking, setPicking] = useState(false);
  const [sure, setSure] = useState<Count | null>(null);
  const rows = [...plan.counts].reverse();
  if (rows.length === 0) return null;
  let tests = retestsOf(plan).length;
  const list = (
    <ul className="flex flex-col">
      {rows.map((c, i) => {
        const name = c.kind === "retest" && !c.other ? retestName(plan, --tests) : KIND_WORDS[c.kind];
        return (
          <li key={i} className={cn("flex justify-between gap-3 border-t text-[14px] last:border-b", picking ? "items-center py-1.5" : "items-baseline py-2.5")}>
            <span className="min-w-0">
              {name}
              <span className="text-(--soft)">
                {c.other && ` · ${plan.other || "other shot"}`}
                {!asSet(c) && ` · ${stepWords(plan, stepOf(c)).name.toLowerCase()}`} · {day(c.at)}
              </span>
            </span>
            <span className={cn(mono.value, "shrink-0")}>
              <span style={{ color: YOU_COLOUR }}>{rate(c)}%</span> <span className="text-(--soft)">{`${c.hit}/${c.of}`}</span>
            </span>
            {picking && (
              <Button
                variant="outline"
                className="shrink-0 px-3!"
                aria-label={`${sure === c ? "Tap again to remove" : "Remove"}: ${name}, ${day(c.at)}, ${c.hit} out of ${c.of}`}
                onBlur={() => setSure(null)}
                onClick={() => {
                  if (sure !== c) return setSure(c);
                  setPicking(false);
                  onDrop?.(c);
                }}
              >
                {sure === c ? "Sure?" : "Remove"}
              </Button>
            )}
          </li>
        );
      })}
    </ul>
  );
  if (!onDrop) return list;
  return (
    <div className="flex flex-col gap-1">
      {list}
      <Button variant="ghost" onClick={() => setPicking(!picking)} className="self-start px-0!">
        {picking ? "Keep them all" : "Remove a wrong count"}
      </Button>
    </div>
  );
}

export const ByHand = () => <Tag>COUNTED BY HAND</Tag>;

// ---- the plan -----------------------------------------------------------------------------------------------------

/** The coach's words to the player. */
export function Cue({ plan, className }: { plan: Plan; className?: string }) {
  return plan.cue ? <p className={cn("ghost-voice text-[clamp(30px,8vw,48px)] leading-[1.08] text-balance", className)}>{plan.cue}</p> : null;
}

/** Where to aim: the court with its box, or the coach's own words for another sport. */
export function Aim({ plan, big = false, className }: { plan: Pick<Plan, "aim" | "hand">; big?: boolean; className?: string }) {
  if (plan.aim.on === "words") {
    return (
      <div className={cn("ghost-hud relative flex w-full flex-col justify-center gap-3 p-6", className)}>
        <Label>Target</Label>
        <p className={cn(DISPLAY, "text-[clamp(28px,7vw,48px)] leading-[1.1] text-balance text-(--ghost)")}>{plan.aim.target}</p>
      </div>
    );
  }
  return <CourtView target={targetOf(plan.aim)} hand={courtSide(plan.hand, plan.aim.stroke)} landOnly big={big} className={cn("block h-auto w-full", className)} />;
}

/** The shot, the target and the drill, under the cue. */
export function PlanWords({ plan }: { plan: Plan }) {
  const tape = tapeWords(plan);
  const rows: [string, ReactNode][] = [
    ["Shot", capital(shotWords(plan))],
    // In another sport the target is written out big above this.
    ...(tape ? ([["Target", <>{targetWords(plan)}. <span className="block pt-1 text-(--soft)">{tape}</span></>]] as [string, ReactNode][]) : []),
    ...(plan.drill ? ([["Drill", plan.drill]] as [string, ReactNode][]) : []),
  ];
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

// ---- sending ------------------------------------------------------------------------------------------------------

const WHATSAPP = (text: string) => `https://wa.me/?text=${encodeURIComponent(whole(text))}`;

type Send = { text: string; /** They picked somewhere to send it, or copied it. Whether it was sent, no page can know. */ onSent?: () => void };

/** A message ready to send: the words, then the phone's share sheet (WhatsApp and the rest), or WhatsApp and Copy. */
export function SendBox({ text, label, quiet = false, onSent }: Send & { label: string; quiet?: boolean }) {
  const canShare = useCanShare();
  const id = useId();
  const [copied, setCopied] = useState<{ text: string; ok: boolean } | null>(null);
  const how = copied?.text === text ? copied : null;
  const [words, url] = text.split(/ (?=https?:\/\/\S+$)/);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied({ text, ok: true });
      onSent?.();
    } catch {
      setCopied({ text, ok: false });
      const el = document.getElementById(id);
      if (el) window.getSelection()?.selectAllChildren(el);
    }
  };
  const share = () => navigator.share({ text }).then(onSent, () => {}); // closing the share sheet isn't an error
  return (
    <div className="flex flex-col gap-3">
      <p id={id} className="border-l border-(--line-strong) pl-4 text-[15px] leading-relaxed text-(--soft)">
        {words}
        {url && <span className="block truncate text-[12.5px] text-muted-foreground">{url}</span>}
      </p>
      <div className="flex flex-wrap gap-2">
        {canShare ? (
          <Button variant={quiet ? "outline" : "default"} onClick={share} className="max-sm:flex-1">
            <Send aria-hidden /> {label}
          </Button>
        ) : (
          <LinkButton variant={quiet ? "outline" : "default"} href={WHATSAPP(text)} target="_blank" rel="noreferrer" onClick={onSent} className="max-sm:flex-1">
            <Send aria-hidden /> WhatsApp
          </LinkButton>
        )}
        <Button variant="outline" onClick={copy}>
          {how?.ok ? <Check aria-hidden /> : <Copy aria-hidden />} {how?.ok ? "Copied" : "Copy"}
        </Button>
      </div>
      {how && !how.ok && (
        <p role="status" className="text-[13px] text-(--soft)">
          This browser won&apos;t copy for the page. The message is selected: copy it yourself.
        </p>
      )}
    </div>
  );
}

/** The same in a row of a list: one button, with who it's for said to a screen reader. The message isn't shown first,
 *  because WhatsApp and the share sheet both show it before it goes. */
export function SendButton({ text, who, variant = "outline", onSent, children }: Send & { who: string; variant?: Variant; onSent: () => void; children: ReactNode }) {
  const canShare = useCanShare();
  const [stuck, setStuck] = useState(false);
  const pad = variant === "ghost" ? "px-0!" : "px-4!";
  const label = <>{children}<span className="sr-only"> {who}</span></>;
  // The row moves once it's sent, so it waits for the tap that opens the chat to finish with the link.
  const done = () => window.setTimeout(onSent);
  if (canShare) return <Button variant={variant} data-send onClick={() => navigator.share({ text }).then(done, () => {})} className={pad}>{label}</Button>;
  const copy = () => navigator.clipboard.writeText(text).then(done, () => setStuck(true));
  return (
    <span className="flex">
      <LinkButton variant={variant} data-send href={WHATSAPP(text)} target="_blank" rel="noreferrer" onClick={done} className={pad}>{label}</LinkButton>
      <Button variant={variant === "ghost" ? "ghost" : "outline"} onClick={copy} disabled={stuck} aria-label={stuck ? "This browser won't copy for the page" : `Copy the message for ${who}`} className={cn("w-11 p-0!", variant !== "ghost" && "border-l-0!")}>
        <Copy aria-hidden />
      </Button>
    </span>
  );
}

/** One row that opens something. */
export function RowLink({ href, children, className }: { href: string; children: ReactNode; className?: string }) {
  return (
    <a href={href} className={cn("group flex min-h-[76px] items-center gap-4 border-t py-4 transition-colors last:border-b hover:bg-(--accent)", className)}>
      <span className="min-w-0 flex-1">{children}</span>
      <ArrowRight aria-hidden className="size-4 shrink-0 text-muted-foreground transition-colors group-hover:text-foreground" />
    </a>
  );
}
