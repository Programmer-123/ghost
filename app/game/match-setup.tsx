"use client";

// Before the first point: who's playing, who serves first and how it's scored. A coach fills it in for one of their
// players, then taps the match in or sends it to whoever will be watching, who finds it filled in already.

import { useId, useState, type FormEvent } from "react";
import { Segment, Segments, Summary } from "@/components/ghost/blocks";
import { Button, Input } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { Label } from "../coach/bits";
import { FIELD, Field, needWords } from "../coach/fix-fields";
import { Back } from "../coach/menu";
import { LIMITS, clean, clock, sameName, yourName, type Store } from "../coach/plan";
import { capital } from "../coach/words";
import { GAMES, newMatch, type Format, type Match, type Side } from "./match";
import { Note, Title, homeOf, type Out } from "./match-page";
import { GAMES_WORDS, formatWords, namesIn } from "./match-words";

type Draft = { player: string; against: string; first: Side; format: Format };

const STEPS: [string, string][] = [
  ["1", "Is the serve in? Tap when it is."],
  ["2", "How did it end? One tap, and the score moves."],
  ["3", "Which shot was it? One more tap, if you saw."],
];
/** What they're letting themselves in for, before they have seen the buttons. */
const What = () => (
  <dl className="ghost-rows flex flex-col">
    {STEPS.map(([n, says]) => (
      <div key={n} className="grid grid-cols-[28px_1fr] items-baseline gap-2 py-3">
        <dt className={cn(mono.label, "text-muted-foreground")}>{n}</dt>
        <dd className="text-[15.5px] leading-snug">{says}</dd>
      </div>
    ))}
  </dl>
);

function HowPlayed({ format, onFormat }: { format: Format; onFormat: (f: Format) => void }) {
  const flip = (key: "noAd" | "decider") => {
    const next = { ...format };
    if (next[key]) delete next[key];
    else next[key] = true;
    onFormat(next);
  };
  return (
    <div className="flex flex-col gap-3">
      <Segments vertical aria-label="How it's scored">
        {GAMES.map((g) => (
          <Segment key={g} pressed={format.games === g} onClick={() => onFormat({ ...format, games: g })} className="min-h-12 justify-start!">
            {GAMES_WORDS[g]}
          </Segment>
        ))}
      </Segments>
      {format.games > 0 ? (
        <div className="flex flex-col">
          {([["noAd", "Sudden death at deuce"], ["decider", "Tie-break to 10 for a third set"]] as const).map(([key, says]) => (
            <label key={key} className="flex min-h-11 cursor-pointer items-center gap-3 text-[15px] leading-snug">
              <input type="checkbox" checked={format[key] === true} onChange={() => flip(key)} className="size-4 shrink-0 accent-(--foreground)" />
              {says}
            </label>
          ))}
        </div>
      ) : (
        <Note>No games or sets. Say who&apos;s serving when it changes.</Note>
      )}
    </div>
  );
}

function ServesFirst({ d, onFirst }: { d: Draft; onFirst: (s: Side) => void }) {
  const names = namesIn({ player: clean(d.player, LIMITS.name), against: clean(d.against, LIMITS.name) });
  return (
    <div className="flex flex-col gap-2">
      <Label>Who serves first</Label>
      <Segments aria-label="Who serves first" className="[&>*]:min-w-0! [&>*]:flex-1 [&>*]:px-2!">
        {(["us", "them"] as const).map((s) => (
          <Segment key={s} pressed={d.first === s} onClick={() => onFirst(s)} className="min-h-12 leading-tight! whitespace-normal! wrap-anywhere">
            {capital(names[s])}
          </Segment>
        ))}
      </Segments>
      <span className="text-[14px] leading-relaxed text-(--soft)">You can change it at the first point.</span>
    </div>
  );
}

type NewProps = {
  name: string;
  store: Store;
  /** How their last match was scored, which is usually how the next one is. */
  like?: Format;
  back: Out;
  onStart: (m: Match) => void;
  /** For somebody else to tap in, in this coach's name. */
  onAsk: (m: Match) => void;
};

export function NewMatch({ name, store, like, back, onStart, onAsk }: NewProps) {
  const [d, setD] = useState<Draft>({ player: name, against: "", first: "us", format: like ?? { games: 6 } });
  const [coach, setCoach] = useState("");
  const [asking, setAsking] = useState(false); // they want to send it, and the page doesn't know their name yet
  const [missing, setMissing] = useState<string | null>(null);
  const ids = { player: useId(), against: useId(), coach: useId() };
  const set = (patch: Partial<Draft>) => {
    setD({ ...d, ...patch });
    setMissing(null);
  };
  const gone = (id: string) => (missing === id ? { "aria-invalid": true, "aria-describedby": `${id}-need` } : {});
  const known = yourName(store), player = clean(d.player, LIMITS.name);
  // Their own players, while the name isn't one of them yet.
  const mine = [...new Set(store.plans.filter((p) => !p.sample && p.player).sort((a, b) => b.made - a.made).map((p) => p.player))];
  const some = mine.some((n) => sameName(n, player)) ? [] : mine.filter((n) => n.toLowerCase().includes(player.toLowerCase())).slice(0, 6);

  const go = (ask: boolean) => {
    if (!player) {
      setMissing(ids.player);
      return document.getElementById(ids.player)?.focus();
    }
    const by = known || clean(coach, LIMITS.coach);
    if (ask && !by) {
      if (asking) setMissing(ids.coach);
      setAsking(true);
      return window.setTimeout(() => document.getElementById(ids.coach)?.focus());
    }
    const m = newMatch({ ...d, ...(ask ? { coach: by } : {}) }, clock());
    (ask ? onAsk : onStart)(m);
  };
  const submit = (e: FormEvent) => {
    e.preventDefault();
    go(asking);
  };
  return (
    <form onSubmit={submit} noValidate className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-9 px-(--ghost-gutter) pt-2">
      <div className="flex flex-col gap-4">
        <Back href={homeOf({ player: name }, store, back).href}>{homeOf({ player: name }, store, back).label}</Back>
        <Title>Tap a match in.</Title>
        <p className="max-w-[36em] text-[16px] leading-relaxed text-pretty text-(--soft)">Up to three taps a point, and the page keeps the score. At the end you see where {player ? `${player}'s` : "their"} points went.</p>
      </div>
      <div className="grid grid-cols-[minmax(0,1fr)] gap-9 pb-4 lg:grid-cols-2 lg:gap-x-20">
        <div className="flex min-w-0 flex-col gap-7">
          <Field id={ids.player} label="Who's playing">
            <Input id={ids.player} value={d.player} maxLength={LIMITS.name} autoComplete="off" autoCapitalize="words" placeholder="First name" className={FIELD} onChange={(e) => set({ player: e.target.value })} {...gone(ids.player)} />
            {needWords(missing, ids.player, "Say whose match it is.")}
            {some.length > 0 && (
              <span role="group" aria-label="Your players" className="flex flex-wrap gap-2 pt-1">
                {some.map((n) => <Button key={n} variant="outline" onClick={() => set({ player: n })} className="max-w-full px-3.5!"><span className="truncate">{n}</span></Button>)}
              </span>
            )}
          </Field>
          <Field id={ids.against} label="Against (optional)">
            <Input id={ids.against} value={d.against} maxLength={LIMITS.name} autoComplete="off" autoCapitalize="words" className={FIELD} onChange={(e) => set({ against: e.target.value })} />
          </Field>
          <ServesFirst d={d} onFirst={(first) => set({ first })} />
        </div>
        <div className="flex min-w-0 flex-col gap-7">
          <div className="flex flex-col gap-2">
            <Label>How it&apos;s scored</Label>
            <HowPlayed format={d.format} onFormat={(format) => set({ format })} />
          </div>
          {asking && (
            <Field id={ids.coach} label="Your name, as they know you">
              <Input id={ids.coach} value={coach} maxLength={LIMITS.coach} autoComplete="name" autoCapitalize="words" className={FIELD} onChange={(e) => { setCoach(e.target.value); setMissing(null); }} {...gone(ids.coach)} />
              {needWords(missing, ids.coach, "Say who they're sending it back to.")}
              <span className="text-[14px] leading-relaxed text-(--soft)">So they know who asked, and who to send it back to.</span>
            </Field>
          )}
        </div>
      </div>
      <div className="sticky bottom-0 z-10 -mx-(--ghost-gutter) mt-auto flex flex-col gap-2.5 border-t bg-black px-(--ghost-gutter) pt-3 pb-[max(12px,env(safe-area-inset-bottom))] sm:flex-row">
        {!asking && <Button type="submit" className="h-14 sm:min-w-56">Start</Button>}
        <Button variant={asking ? "default" : "outline"} type={asking ? "submit" : "button"} onClick={asking ? undefined : () => go(true)} className="h-auto! min-h-12 py-2! text-[12px]! leading-snug whitespace-normal! sm:min-h-14">
          {asking ? "Get the link" : "Send it to whoever's watching"}
        </Button>
        {asking && <Button variant="outline" onClick={() => setAsking(false)} className="h-12 sm:h-14">Tap it in myself</Button>}
      </div>
    </form>
  );
}

/** What somebody finds when a coach, or anybody, has asked them to tap a match in. */
export function AskedToTap({ m, onStart }: { m: Match; onStart: (m: Match) => void }) {
  const [d, setD] = useState<Draft>({ player: m.player, against: m.against, first: m.first, format: m.format });
  const id = useId();
  const start = (e: FormEvent) => {
    e.preventDefault();
    // The same match, so the phone it was asked from knows it when it comes back, but begun now.
    onStart(newMatch({ ...d, id: m.id, coach: m.coach }, Date.now()));
  };
  const whose = m.player ? `${m.player}'s` : "the";
  return (
    <form onSubmit={start} noValidate className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-9 px-(--ghost-gutter) pt-6">
      <div className="grid grid-cols-[minmax(0,1fr)] gap-9 pb-4 lg:grid-cols-2 lg:gap-x-20">
        <div className="flex min-w-0 flex-col gap-6">
          <div className="flex flex-col gap-4">
            {m.coach && <Label className="wrap-anywhere">For {m.coach}</Label>}
            <Title>Tap {whose} match in.</Title>
            <p className="max-w-[36em] text-[16px] leading-relaxed text-pretty text-(--soft)">Up to three taps a point while you watch, and the page keeps the score. {m.coach ? `Then you send it to ${m.coach}` : "Then you send it back"}, to see where {m.player ? `${m.player}'s` : "the"} points went.</p>
          </div>
          <What />
        </div>
        <div className="flex min-w-0 flex-col gap-7">
          <Field id={id} label="Against (optional)">
            <Input id={id} value={d.against} maxLength={LIMITS.name} autoComplete="off" autoCapitalize="words" className={FIELD} onChange={(e) => setD({ ...d, against: e.target.value })} />
          </Field>
          <ServesFirst d={d} onFirst={(first) => setD({ ...d, first })} />
          <details className="border-y">
            <Summary className="w-full!">
              <span className="flex min-w-0 flex-col gap-1 py-3.5">
                How it&apos;s scored
                <span className="font-sans text-[14px] leading-relaxed tracking-normal text-(--soft) normal-case">{formatWords(d.format)}.</span>
              </span>
            </Summary>
            <div className="pt-1 pb-5">
              <HowPlayed format={d.format} onFormat={(format) => setD({ ...d, format })} />
            </div>
          </details>
          <Note>It stays on this phone until you send it. You can stop and come back: the same link carries on where you were.</Note>
        </div>
      </div>
      <div className="sticky bottom-0 z-10 -mx-(--ghost-gutter) mt-auto border-t bg-black px-(--ghost-gutter) pt-3 pb-[max(12px,env(safe-area-inset-bottom))]">
        <Button type="submit" className="h-14 w-full sm:max-w-sm">Start</Button>
      </div>
    </form>
  );
}
