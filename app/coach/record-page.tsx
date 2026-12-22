"use client";

// The coach's results, for them to look at and to post: how many hit the target more often when they counted again.

import { useCallback, useMemo, useState } from "react";
import { ArrowLeft, Send } from "lucide-react";
import { Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { ByHand, DISPLAY, Label, MadeUp } from "./bits";
import { BRAND_FILE } from "./brand";
import { fileOf, sendFile } from "./picture";
import { rate, type Store } from "./plan";
import { ENOUGH, LINE_WORDS, clearWords, headline, months, range, totalOf, whoWords, type Total } from "./record";
import { drawRecord } from "./record-picture";
import { urlOf } from "./stage";
import { usePicture } from "./use-stills";
import { overWords, shotWords, who } from "./words";

/** A line for every player from their first count to their re-test, and a heavy one for all of them together. */
export function Slopes({ total, on = null, className }: { total: Total; /** The player to pick out, by their place in the list. */ on?: number | null; className?: string }) {
  const [low, high] = range(total);
  const y = (share: number) => 100 - (100 * (share - low)) / (high - low);
  const end = (n: number, now: boolean) => (
    <span className={cn(DISPLAY, "absolute text-[clamp(34px,9.4vw,52px)] leading-none tabular-nums", now ? "left-full pl-3 text-(--you)" : "right-full pr-3 text-foreground/60")} style={{ top: `${y(n)}%`, translate: "0 -50%" }}>
      {n}
      <span className="text-[0.5em]">%</span>
    </span>
  );
  return (
    <figure className={cn("flex flex-col gap-5", className)}>
      <div className="relative mx-[clamp(74px,20vw,104px)] h-[clamp(190px,52vw,280px)]">
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" role="img" aria-label={`Everyone together: ${total.before}% in at the first count, ${total.after}% at the re-test.`} className="absolute inset-0 size-full overflow-visible text-(--you)">
          {total.rows.map((r, i) => (
            <line key={r.plan.id} x1={0} x2={100} y1={y(rate(r.before))} y2={y(rate(r.after))} stroke="currentColor" strokeWidth={on === i ? 3 : 1.25} opacity={on === null ? 0.45 : on === i ? 1 : 0.2} strokeLinecap="round" vectorEffect="non-scaling-stroke" />
          ))}
          <line x1={0} x2={100} y1={y(total.before)} y2={y(total.after)} stroke="currentColor" strokeWidth={4} opacity={on === null ? 1 : 0.3} strokeLinecap="round" vectorEffect="non-scaling-stroke" />
        </svg>
        {end(total.before, false)}
        {end(total.after, true)}
      </div>
      <figcaption className="flex items-baseline justify-between gap-4">
        <Label>First count</Label>
        <Label>Re-test</Label>
      </figcaption>
    </figure>
  );
}

export function Record({ store, now }: { store: Store; now: number }) {
  const total = useMemo(() => totalOf(store.plans, now), [store.plans, now]);
  const [on, setOn] = useState<number | null>(null);
  const enough = total.rows.length >= ENOUGH;
  const make = useCallback(async () => (enough ? fileOf(await drawRecord(total, store.coach), `${BRAND_FILE}-results`, false) : null), [total, store.coach, enough]);
  const file = usePicture(make);
  const more = ENOUGH - total.rows.length;
  return (
    <div className="mx-auto grid w-full max-w-[1240px] flex-1 grid-cols-[minmax(0,1fr)] content-start gap-10 px-(--ghost-gutter) pt-2 pb-12 lg:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)] lg:gap-x-20">
      <a href="#/players" className="ghost-inlineLink self-start justify-self-start lg:col-span-2">
        <ArrowLeft aria-hidden className="size-4" /> Players
      </a>
      <div className="flex min-w-0 flex-col gap-9">
        <header className="flex flex-col gap-3">
          <span className="flex items-baseline justify-between gap-4">
            <Label>{["Your results", months(total)].filter(Boolean).join(" · ")}</Label>
            {total.mock && <Tag tone="mock">MOCK</Tag>}
          </span>
          <h1 className={cn(DISPLAY, "text-[clamp(40px,11.4vw,68px)] leading-[1.02] text-balance")}>{headline(total)}</h1>
        </header>
        {total.rows.length === 0 ? (
          <p className="max-w-[36em] text-[16px] leading-relaxed text-pretty text-(--soft)">Everyone who counts their shot again is added up here, for you and for the players you haven&apos;t met yet.</p>
        ) : (
          <>
            <Slopes total={total} on={on} />
            <div className="flex flex-col gap-2 border-t pt-5 text-[16px] leading-relaxed text-pretty">
              {total.rows.length > 1 && <p className="text-(--soft)">{LINE_WORDS}</p>}
              <p>{clearWords(total)}</p>
              <p className="text-(--soft)">{whoWords(total)}</p>
            </div>
            <ul className="flex flex-col">
              {total.rows.map((r, i) => (
                <li key={r.plan.id} onPointerEnter={() => setOn(i)} onPointerLeave={() => setOn(null)} className="flex min-h-14 items-center justify-between gap-4 border-t py-3 last:border-b">
                  <span className="flex min-w-0 flex-col gap-0.5">
                    <span className="truncate text-[17px]">{who(r.plan)}</span>
                    <span className="truncate text-[13.5px] text-(--soft)">{shotWords(r.plan)}</span>
                    {overWords(r.after) && <span className="text-[13.5px] text-(--soft)">{`${r.after.hit} of ${r.after.of}, ${overWords(r.after)}`}</span>}
                  </span>
                  <span className={cn(mono.value, "shrink-0 text-[17px]")}>
                    <span className="text-muted-foreground">{rate(r.before)} → </span>
                    <span className="text-(--you)">{rate(r.after)}%</span>
                  </span>
                </li>
              ))}
            </ul>
          </>
        )}
        <div className="flex flex-col items-start gap-3">
          <ByHand />
          {total.mock && <MadeUp className="w-full" />}
        </div>
      </div>
      {total.rows.length > 0 && (
        <section className="flex min-w-0 flex-col gap-4">
          <Label>A picture to post</Label>
          {enough ? (
            <>
              {file && (
                // eslint-disable-next-line @next/next/no-img-element -- drawn on this phone, which no server can resize
                <img src={urlOf(file)} alt={`The picture you'll post: ${headline(total)}`} className="w-full max-w-[360px] border" />
              )}
              <Button type="button" onClick={() => file && sendFile(file)} disabled={!file} className="h-14 max-sm:w-full sm:self-start sm:px-7!">
                <Send aria-hidden /> Send the picture
              </Button>
              <p className="max-w-[24em] text-[14px] leading-relaxed text-(--soft)">No players&apos; names are on it. It says the counts moved, not why.</p>
            </>
          ) : (
            <p className="max-w-[24em] text-[15px] leading-relaxed text-(--soft)">{more === 1 ? "One more re-test" : `${more} more re-tests`} and there&apos;s a picture here for players you haven&apos;t met yet.</p>
          )}
        </section>
      )}
    </div>
  );
}
