"use client";

// Counting a practice from video: any number of phones, with or without a watch. The player says what they have, films,
// chooses the clips, and then goes through their balls one at a time, tapping In or Out while every angle plays
// together. Where the sound can't be trusted they mark them as the video plays instead. Everything happens in this browser. No clip, sound or answer is sent anywhere.

import { useEffect, useId, useMemo, useRef, useState, type ReactNode } from "react";
import { ArrowLeft, ChevronLeft, ChevronRight, Plus, Trash2, Video, Watch as WatchIcon, X } from "lucide-react";
import { Segment, Summary, Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { DISPLAY, Label } from "../coach/bits";
import { BRAND } from "../coach/brand";
import { EARS_KEY, FILM_KEY } from "../coach/plan";
import type { Sport } from "../coach/words";
import { YOU_COLOUR } from "../ghost/colours";
import { storedHook, useWakeLock } from "../ghost/target/on-court";
import { Angles, clipName, type Seen, type Zooms } from "./angles";
import { AsItPlays } from "./by-hand";
import { REACH } from "./hits";
import { KIT_KEY, KitScreen, parseKit, type Court } from "./kit";
import { onClip, paired, type Take } from "./line-up";
import { listen, type Listened } from "./listen";
import { foundWords, harder, hits, maybeMissed, parseEars, reachFor, remember, wasAsked, type More } from "./missed";
import { FindMoment } from "./moment";
import { ResultScreen } from "./result";
import { NOTHING, addOne, answer, anglesAt, findingFor, guess, isOwn, keep, lettersOf, markPlaying, ownOf, parseKept, recall, shotsOf, takeBack, takesOf, without, wornFor, type Added, type Clip, type Mark, type Said, type Shot, type Tap } from "./session";
import { openWatch, type Watch } from "./watch";

const useKit = storedHook(KIT_KEY, parseKit);
const useKept = storedHook(FILM_KEY, parseKept);
const useEars = storedHook(EARS_KEY, parseEars);

type Item = { id: number; file: File; state: "waiting" | "listening" | "done"; clip: Clip; why: Listened["why"] };
type Step = "kit" | "clips" | "balls" | "playing" | "result";
type Where = Pick<Shot, "take" | "t">;
/** A file this browser can't show. `film` when it is one all the same, in a kind this browser lacks, as an iPhone's is on some laptops. */
type NotShown = { name: string; film: boolean };
/** What the result sent the player back to the balls for: the hits that listening harder found, or to add one. */
type Sent = { more: More } | { add: Added };

const isWatch = (f: File) => /\.(zip|csv)$/i.test(f.name);
const blink = () => new Promise<void>((done) => window.setTimeout(done, 0));
const long = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

/** Whether this browser can open a file, and how long it runs: "sound" has no picture in it, and null didn't say in time. */
function opening(file: File): Promise<{ as: "video" | "sound" | "nothing" | null; seconds: number }> {
  return new Promise((done) => {
    const v = document.createElement("video");
    const url = URL.createObjectURL(file);
    const end = (as: "video" | "sound" | "nothing" | null) => {
      window.clearTimeout(timer);
      v.onloadedmetadata = v.onerror = null;
      done({ as, seconds: Number.isFinite(v.duration) ? v.duration : 0 });
      v.removeAttribute("src");
      URL.revokeObjectURL(url);
    };
    const timer = window.setTimeout(() => end(null), 5000);
    v.preload = "metadata";
    v.onloadedmetadata = () => end(v.videoWidth ? "video" : "sound");
    v.onerror = () => end("nothing");
    v.src = url;
  });
}

type Props = {
  /** The shot being counted, and its sport. Without one, the sport is asked. */
  shot?: { words: string; sport: Sport; /** Its box, when it's a squash shot. */ court?: Court };
  /** What makes a ball In, as a question. */
  question?: string;
  /** Balls this count asked for, and the most one can hold. */
  goal?: number;
  most?: number;
  /** Takes the count: a letter a ball, "i" or "o". */
  onUse?: (letters: string) => void;
  onLeave: () => void;
};

export default function FilmApp({ shot, question = "Did it go in?", goal, most = 40, onUse, onLeave }: Props) {
  const [kit, setKit] = useKit();
  const [kept, setKept] = useKept();
  const [ears, setEars] = useEars();
  const [ownSport, setSport] = useState<Sport>("squash");
  const sport = shot?.sport ?? ownSport;
  const [step, setStep] = useState<Step>("kit");
  const [items, setItems] = useState<Item[]>([]);
  const [shut, setShut] = useState<readonly NotShown[]>([]);
  const [share, setShare] = useState(0);
  const [watch, setWatch] = useState<{ name: string; read: Watch | null } | "reading" | null>(null);
  const [said, setSaid] = useState<Said>(NOTHING);
  const [reach, setReach] = useState<number>(REACH.usual);
  const [sent, setSent] = useState<Sent | null>(null);
  /** The newest list, for what runs after a wait. */
  const all = useRef<readonly Item[]>([]);
  const queue = useRef<Item[]>([]);
  const heard = useRef<{ id: number; clip: Clip }[]>([]);
  const busy = useRef(false);
  const left = useRef(false);
  const ids = useRef(0);
  const listening = items.some((i) => i.state !== "done");
  useWakeLock(listening || step === "balls" || step === "playing");

  useEffect(() => {
    left.current = false;
    return () => {
      left.current = true;
    };
  }, []);
  useEffect(() => {
    window.scrollTo(0, 0); // newer browsers give a promise back, which React would take for a clean-up
  }, [step]);

  const clips = useMemo(() => items.map((i) => i.clip), [items]);
  const takes = useMemo(() => takesOf(clips, said.byHand), [clips, said.byHand]);
  const felt = watch && watch !== "reading" ? watch.read : null;
  const worn = useMemo(() => (felt && !listening ? wornFor(felt, takes, clips) : []), [felt, listening, takes, clips]);
  const byWatch = useMemo(() => new Set(worn.map((w) => w.take)), [worn]);
  const shots = useMemo(() => shotsOf({ takes, clips, finding: findingFor(sport, reach), marks: said.marks, added: said.added, tapped: said.tapped, worn }), [takes, clips, sport, reach, said, worn]);

  const sizes = items.map((i) => i.file.size);
  const say = (next: Said) => {
    setSaid(next);
    setKept(keep(kept, sizes, next));
  };
  /** Kept with the clips, so hits marked after listening harder are there again next time. `asked` = whether there were more has been settled. */
  const listenAt = (r: number, asked: boolean) => {
    setReach(r);
    setEars(remember(ears, sizes, { reach: r, asked }));
  };
  const listenHarder = () => {
    const more = harder({ takes, clips, marks: said.marks, added: said.added, tapped: said.tapped, worn }, sport, reach);
    listenAt(more?.reach ?? reach, more === null);
    return more;
  };
  const show = (next: "balls" | "playing" | "result", why: Sent | null = null) => {
    setSent(why);
    setStep(next);
  };

  const put = (next: readonly Item[]) => {
    all.current = next;
    setItems([...next]);
  };

  // One clip at a time, in the order they were chosen: a phone can't hold two clips' sound at once.
  const work = async () => {
    if (busy.current) return;
    busy.current = true;
    for (let item = queue.current.shift(); item && !left.current; item = queue.current.shift()) {
      const { id, file } = item;
      const patch = (p: Partial<Item>) => !left.current && put(all.current.map((i) => (i.id === id ? { ...i, ...p } : i)));
      setShare(0);
      patch({ state: "listening" });
      const [got, opened] = await Promise.all([listen(file, (s) => !left.current && setShare(s)), opening(file)]);
      const n = all.current.findIndex((i) => i.id === id);
      if (opened.as === "nothing" || opened.as === "sound") {
        if (left.current || n < 0) continue;
        put(all.current.filter((i) => i.id !== id));
        setSaid((s) => without(s, [], n));
        setShut((list) => [...list, { name: file.name, film: Boolean(got.movie?.video) || (got.heard !== null && !/^audio\//.test(file.type)) }]);
        continue;
      }
      const clip: Clip = { heard: got.heard, seconds: got.heard?.seconds ?? got.movie?.video?.seconds ?? opened.seconds };
      for (const other of heard.current) {
        if (left.current) break;
        if (other.clip.heard && clip.heard) paired(other.clip.heard, clip.heard); // worked out here, a pair at a time, so the page never freezes
        await blink();
      }
      heard.current.push({ id, clip });
      patch({ state: "done", clip, why: got.why });
    }
    busy.current = false;
  };

  const add = async (files: readonly File[]) => {
    const recording = files.find(isWatch);
    const already = all.current;
    const fresh = files.filter((f) => !isWatch(f) && !already.some((i) => i.file.size === f.size && i.file.name === f.name));
    if (fresh.length) {
      const more = fresh.map((file): Item => ({ id: (ids.current += 1), file, state: "waiting", clip: { heard: null, seconds: 0 }, why: null }));
      const before = more.map((i, n) => recall(kept, i.file.size, already.length + n));
      put([...already, ...more]);
      setShut([]);
      setReach(reachFor(ears, fresh.map((f) => f.size), already.length ? reach : null));
      setSaid((s) => ({ ...s, marks: [...s.marks, ...before.flatMap((b) => b.marks)], added: [...s.added, ...before.flatMap((b) => b.added)], tapped: [...s.tapped, ...before.flatMap((b) => b.tapped)] }));
      queue.current.push(...more);
      void work();
    }
    if (recording) {
      setWatch("reading");
      const read = await openWatch(recording);
      if (!left.current) setWatch({ name: recording.name, read });
    }
  };
  const drop = (id: number) => {
    const n = items.findIndex((i) => i.id === id);
    queue.current = queue.current.filter((i) => i.id !== id);
    heard.current = heard.current.filter((i) => i.id !== id);
    setSaid(without(said, takes, n));
    put(items.filter((i) => i.id !== id));
  };

  const files = items.map((i) => i.file);
  const film = { takes, clips, files, shots };
  /** The player marked these while they watched, so that's what there is to go back to. */
  const own = ownOf(said);
  const byThem = takes.length > 0 && takes.every((t) => isOwn(t, own));
  const tapped = (tap: Tap, mark: "in" | "out") => {
    const next = markPlaying(said, takes, shots, sport, tap, mark);
    say(next.said);
    return next.ball;
  };
  const back = () => show(byThem ? "playing" : "balls");
  if (step === "playing")
    return (
      <Over wide title="Mark them as it plays." onClose={() => setStep("clips")}>
        <AsItPlays film={film} question={question} sport={sport} from={carryOn(film, own)} onMark={tapped} onTakeBack={(s) => say(takeBack(said, takes, s))} onDone={() => show("result")} />
      </Over>
    );
  if (step === "balls") return <Balls film={film} question={question} said={said} onSay={say} reach={reach} onSofter={() => listenAt(reach - REACH.step, false)} onHarder={listenHarder} felt={byWatch} sent={sent} onClose={() => setStep("clips")} onEnd={() => show("result")} onPlaying={() => show("playing")} />;
  const missed = maybeMissed({ takes, clips, shots, felt: byWatch, own }, (c) => wasAsked(ears, sizes[c]));
  return (
    <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-6 px-(--ghost-gutter)">
      <div className="flex min-h-11 items-center justify-between gap-4">
        <Button type="button" variant="ghost" onClick={step === "kit" ? onLeave : step === "clips" ? () => setStep("kit") : back} className="px-0!">
          <ArrowLeft aria-hidden /> Back
        </Button>
        {shot && <Label className="truncate">{shot.words}</Label>}
      </div>
      <div className="flex-1 pb-10">
        {step === "kit" && <KitScreen sport={sport} court={shot?.court} onSport={shot ? undefined : setSport} kit={kit} onKit={setKit} />}
        {step === "clips" && <Clips items={items} shut={shut} takes={takes} shots={shots} own={own} byThem={byThem} onPlaying={() => show("playing")} share={share} kitWatch={kit.watch} watch={watch} felt={byWatch} listening={listening} onAdd={add} onDrop={drop} onDropWatch={() => setWatch(null)} onMatch={(byHand) => setSaid({ ...said, byHand: [...said.byHand.filter((h) => h.clip !== byHand.clip), byHand] })} />}
        {step === "result" && (
          <ResultScreen
            film={film}
            goal={goal ?? null}
            most={most}
            onUse={onUse}
            onBack={back}
            missed={missed}
            onHarder={() => {
              const more = listenHarder();
              if (more) show("balls", { more });
              return more !== null;
            }}
            onAdd={() => show("balls", { add: startAt(film) })}
            onAll={() => listenAt(reach, true)}
          />
        )}
      </div>
      {(step === "kit" || (step === "clips" && items.length > 0)) && (
        <div className="sticky bottom-0 z-10 -mx-(--ghost-gutter) border-t bg-black px-(--ghost-gutter) pt-3 pb-[max(12px,env(safe-area-inset-bottom))]">
          {step === "kit" ? (
            <Button type="button" onClick={() => setStep("clips")} className="h-14 w-full text-[12px]! sm:max-w-sm">
              I&apos;ve filmed it
            </Button>
          ) : listening ? (
            <Button type="button" disabled className="h-14 w-full text-[12px]! sm:max-w-sm">
              Listening for hits
            </Button>
          ) : (
            <Button type="button" onClick={() => show(!shots.length ? "playing" : byThem ? "result" : "balls")} className="h-14 w-full text-[12px]! sm:max-w-sm">
              {!shots.length ? "Mark as it plays" : byThem ? "See the count" : `Go through ${hits(shots.length)}`}
            </Button>
          )}
        </div>
      )}
    </div>
  );
}

/** A hidden file picker and the button that opens it. */
function Picker({ accept, multiple = false, onFiles, children, className, variant = "outline" }: { accept: string; multiple?: boolean; onFiles: (f: File[]) => void; children: ReactNode; className?: string; variant?: "default" | "outline" }) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <>
      <input ref={input} type="file" accept={accept} multiple={multiple} className="sr-only" tabIndex={-1} aria-hidden onClick={(e) => (e.currentTarget.value = "")} onChange={(e) => onFiles([...(e.target.files ?? [])])} />
      <Button type="button" variant={variant} onClick={() => input.current?.click()} className={className}>
        {children}
      </Button>
    </>
  );
}

type ClipsProps = {
  items: readonly Item[];
  shut: readonly NotShown[];
  takes: readonly Take[];
  shots: readonly Shot[];
  /** Clips the player marked while they played, and whether that's all of them. */
  own: readonly number[];
  byThem: boolean;
  onPlaying: () => void;
  share: number;
  kitWatch: boolean;
  watch: { name: string; read: Watch | null } | "reading" | null;
  /** The takes the watch was on for. */
  felt: ReadonlySet<number>;
  listening: boolean;
  onAdd: (f: File[]) => void;
  onDrop: (id: number) => void;
  onDropWatch: () => void;
  onMatch: (m: { clip: number; with: number; shift: number }) => void;
};

function Clips({ items, shut, takes, shots, own, byThem, onPlaying, share, kitWatch, watch, felt, listening, onAdd, onDrop, onDropWatch, onMatch }: ClipsProps) {
  const [matching, setMatching] = useState<number | null>(null);
  const done = items.flatMap((i, n) => (i.state === "done" ? [n] : []));
  const ready = takes.map((t, n) => ({ t, n })).filter(({ t }) => t.clips.every((p) => done.includes(p.clip)));
  const soFar = items.filter((i) => i.state !== "done");
  const heading = !items.length ? (shut.length === 0 ? "Choose your videos." : shut.length === 1 ? "That didn't open." : "Those didn't open.") : listening ? "Listening." : shut.length ? `Got ${items.length === 1 ? "one" : "some"} of them.` : takes.length === 1 && items.length > 1 ? "All lined up." : "Got them.";
  return (
    <div
      className="flex max-w-[760px] flex-col gap-8"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault();
        onAdd([...e.dataTransfer.files]);
      }}
    >
      <h1 className={cn(DISPLAY, "text-[clamp(40px,11.4vw,64px)] leading-[1.0] text-balance")}>{heading}</h1>

      {items.length === 0 && shut.length > 0 && <Shut files={shut} />}
      {items.length === 0 && (
        <div className="ghost-hud relative flex flex-col items-center gap-5 px-6 py-12 text-center">
          <Picker accept="video/*" multiple variant="default" onFiles={onAdd} className="h-14 w-60">
            <Video aria-hidden /> Choose videos
          </Picker>
          <p className="max-w-[27em] text-[14px] leading-relaxed text-balance text-(--soft)">Pick every clip from every phone, all at once, in any order. A long one can take a minute to open from Photos. They stay on this phone: nothing is uploaded.</p>
        </div>
      )}

      <div aria-live="polite" className="flex flex-col gap-7">
        {ready.map(({ t, n }) => {
          const found = shots.filter((s) => s.take === n);
          return (
            <section key={t.clips[0].clip} className="flex flex-col gap-3">
              <h2 className="flex flex-wrap items-baseline justify-between gap-3 text-[18px] leading-tight">
                {t.clips.length === 1 ? "One clip" : `${t.clips.length} clips of the same hits`}
                <span className={cn(mono.value, "text-[14px]")} style={{ color: found.length ? YOU_COLOUR : undefined }}>
                  {foundWords(found, felt.has(n), isOwn(t, own))}
                </span>
              </h2>
              <ul className="flex flex-col">
                {t.clips.map((p) => {
                  const item = items[p.clip];
                  const alone = t.clips.length === 1;
                  return (
                    <Row key={item.id} n={p.clip} item={item} onDrop={onDrop}>
                      {item.why === "silent" ? `No sound in this one, so ${BRAND} can't hear the hits.` : item.why === "unread" ? `This browser can't read its sound, so ${BRAND} can't hear the hits.` : alone && listening ? "Read. It's compared with the others once they're read too." : alone ? (items.length > 1 ? "On its own. It doesn't sound like the same hits as the others." : "Read all the way through.") : p.by ? `Lined up by ${p.by.same} sounds.` : p.shift === 0 && p.rate === 1 ? "Lined up." : "Put beside the others by you."}
                      {alone && !listening && done.length > 1 && (
                        <button type="button" onClick={() => setMatching(p.clip)} className="ml-1 min-h-8 underline underline-offset-4">
                          Same hits? Match it up.
                        </button>
                      )}
                    </Row>
                  );
                })}
              </ul>
            </section>
          );
        })}
        {soFar.length > 0 && (
          <ul className="flex flex-col">
            {soFar.map((item) => (
              <Row key={item.id} n={items.indexOf(item)} item={item} share={item.state === "listening" ? share : undefined} onDrop={onDrop}>
                {item.state === "listening" ? `Listening, ${Math.round(100 * share)}%` : "Next"}
              </Row>
            ))}
          </ul>
        )}
        {items.length > 0 && shut.length > 0 && <Shut files={shut} leftOut />}
      </div>

      {items.length > 0 && !listening && (
        <section aria-label="Without the sound" className="flex flex-col items-start gap-4 border-t pt-6">
          <p className="max-w-[34em] text-[15px] leading-relaxed text-pretty text-(--soft)">
            {byThem ? "You marked these as they played, so nothing here was left to the sound." : !shots.length ? `${items.every((i) => i.why) ? "" : "Too soft to hear, or too loud a place. "}You can still count them: play the video through and tap In or Out as each ball lands.` : `${BRAND} goes by sound, so it can miss soft shots, and a loud hall or the next court adds some that aren't yours. If that looks wrong, play the video through and tap In or Out as each ball lands.`}
          </p>
          {shots.length > 0 && (
            <Button type="button" variant="outline" onClick={onPlaying} className="h-12">
              {byThem ? "Carry on marking" : "Mark as it plays"}
            </Button>
          )}
        </section>
      )}

      {(kitWatch || watch) && items.length > 0 && (
        <section className="flex flex-col gap-3 border-t pt-6">
          <h2 className="flex items-baseline justify-between gap-3 text-[18px] leading-tight">
            Watch
            {felt.size > 0 && <Tag tone="you">MEASURED</Tag>}
          </h2>
          {watch === null ? (
            <Picker accept=".zip,.csv,application/zip,text/csv" onFiles={onAdd} className="h-12 self-start">
              <WatchIcon aria-hidden /> Choose the watch recording
            </Picker>
          ) : watch === "reading" ? (
            <p className="text-[15px] text-(--soft)">Reading it.</p>
          ) : (
            <p className="text-[15px] leading-relaxed text-(--soft)">
              {!watch.read ? `${BRAND} can't read that file. Export it from Sensor Logger as a zipped CSV, with Wrist Motion switched on.` : listening ? "Read. Waiting for the videos." : felt.size > 0 ? `Lined up with your videos. You'll only be shown the hits it felt, which are your own.${watch.read.turning ? "" : " Wrist Motion wasn't switched on, so it has how hard your swing pulled, not how fast your wrist turned."}` : "It doesn't match these videos. Check it's from the same practice."}{" "}
              <button type="button" onClick={onDropWatch} className="min-h-8 underline underline-offset-4">
                Take it away
              </button>
            </p>
          )}
        </section>
      )}

      {items.length > 0 && (
        <Picker accept="video/*" multiple onFiles={onAdd} className="h-12 self-start">
          <Plus aria-hidden /> Add more clips
        </Picker>
      )}
      {matching !== null && items[matching] && (
        <Match
          items={items}
          clip={matching}
          others={done.filter((n) => n !== matching)}
          onClose={() => setMatching(null)}
          onMatch={(m) => {
            onMatch(m);
            setMatching(null);
          }}
        />
      )}
    </div>
  );
}

/** The files that couldn't be opened, and that they aren't part of this. */
function Shut({ files, leftOut = false }: { files: readonly NotShown[]; leftOut?: boolean }) {
  return (
    <div role={leftOut ? undefined : "alert"}>
      <ul className="flex flex-col">
        {files.map(({ name, film }, i) => (
          <li key={i} className="flex min-w-0 flex-col border-t py-3 last:border-b">
            <span className={cn(mono.value, "truncate text-[12px] leading-relaxed text-muted-foreground")}>{name}</span>
            <span className="text-[13.5px] leading-relaxed text-balance text-(--soft)">{film ? "This browser can't show this kind of video" : "This isn't a video this browser can open"}{leftOut && ", so it's left out"}.{film && " Try it on the phone that filmed it."}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function Row({ n, item, share, onDrop, children }: { n: number; item: Item; share?: number; onDrop: (id: number) => void; children: ReactNode }) {
  return (
    <li className="relative flex items-center gap-4 border-t py-3 last:border-b">
      {share !== undefined && <span aria-hidden className="absolute -top-px left-0 h-px bg-foreground transition-[width] motion-reduce:transition-none" style={{ width: `${100 * share}%` }} />}
      <span className="min-w-0 flex-1">
        <span className="flex items-baseline gap-2.5">
          <span className="shrink-0 text-[15.5px]">{clipName(n)}</span>
          <span className={cn(mono.value, "min-w-0 truncate text-[12px] text-muted-foreground")}>
            {item.clip.seconds > 0 && `${long(item.clip.seconds)} · `}
            {item.file.name}
          </span>
        </span>
        <span className="block text-[13.5px] leading-relaxed text-(--soft)">{children}</span>
      </span>
      <Button type="button" variant="ghost" onClick={() => onDrop(item.id)} aria-label={`Take ${clipName(n).toLowerCase()} away`} className="size-11 shrink-0 p-0!">
        <Trash2 aria-hidden />
      </Button>
    </li>
  );
}

/** A full screen over the page, with its own way out. */
function Over({ title, wide = false, onClose, children }: { title: ReactNode; wide?: boolean; onClose: () => void; children: ReactNode }) {
  const id = useId();
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const was = document.activeElement;
    box.current?.focus();
    return () => (was instanceof HTMLElement ? was.focus() : undefined);
  }, []);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    <div ref={box} tabIndex={-1} role="dialog" aria-modal="true" aria-labelledby={id} className="fixed inset-0 z-50 overflow-auto bg-black outline-none">
      <div className={cn("mx-auto flex min-h-full w-full flex-col gap-4 p-[max(12px,env(safe-area-inset-top))_max(16px,env(safe-area-inset-right))_max(16px,env(safe-area-inset-bottom))_max(16px,env(safe-area-inset-left))]", wide ? "max-w-[1400px]" : "max-w-[980px]")}>
        <div className="flex items-center justify-between gap-4">
          <h1 id={id} className="min-w-0 text-[19px] leading-tight">
            {title}
          </h1>
          <Button type="button" variant="outline" onClick={onClose} aria-label="Close" className="size-11 shrink-0 p-0!">
            <X aria-hidden />
          </Button>
        </div>
        {children}
      </div>
    </div>
  );
}

/** Two clips the sound couldn't settle, put together by finding one hit in both. */
function Match({ items, clip, others, onClose, onMatch }: { items: readonly Item[]; clip: number; others: number[]; onClose: () => void; onMatch: (m: { clip: number; with: number; shift: number }) => void }) {
  const [to, setTo] = useState(others[0]);
  const start = useMemo(() => guess(items[to].clip, items[clip].clip), [items, to, clip]);
  const [at, setAt] = useState<{ to: number; a: number; b: number } | null>(null);
  const now = at?.to === to ? at : { to, ...start };
  return (
    <Over title="Find the same hit in both." onClose={onClose}>
      {others.length > 1 && (
        <div role="group" aria-label="Match it with" className="flex flex-wrap gap-2">
          {others.map((n) => (
            <Segment key={n} pressed={n === to} onClick={() => setTo(n)}>
              {clipName(n)}
            </Segment>
          ))}
        </div>
      )}
      <div className="grid gap-6 md:grid-cols-2">
        <FindMoment key={to} file={items[to].file} name={clipName(to)} seconds={items[to].clip.seconds} at={now.a} onAt={(a) => setAt((x) => ({ ...(x?.to === to ? x : now), a }))} />
        <FindMoment key={`${to}-${clip}`} file={items[clip].file} name={clipName(clip)} seconds={items[clip].clip.seconds} at={now.b} onAt={(b) => setAt((x) => ({ ...(x?.to === to ? x : now), b }))} />
      </div>
      <Button type="button" onClick={() => onMatch({ clip, with: to, shift: now.a - now.b })} className="mt-auto h-14 w-full">
        These are the same hit
      </Button>
    </Over>
  );
}

const MARKS: Record<Mark, string> = { in: "In", out: "Out", not: "Not mine" };

type BallsProps = {
  film: { takes: readonly Take[]; clips: readonly Clip[]; files: readonly File[]; shots: readonly Shot[] };
  question: string;
  said: Said;
  onSay: (s: Said) => void;
  reach: number;
  onSofter: () => void;
  onHarder: () => More | null;
  /** The takes a watch was on for, whose balls are the ones it felt. */
  felt: ReadonlySet<number>;
  sent: Sent | null;
  onClose: () => void;
  onEnd: () => void;
  /** To marking them while the video plays, for when what was heard is no use. */
  onPlaying: () => void;
};

/** The balls, one at a time. */
function Balls({ film, question, said, onSay, reach, onSofter, onHarder, felt, sent, onClose, onEnd, onPlaying }: BallsProps) {
  const { takes, clips, files, shots } = film;
  const [where, setWhere] = useState<Where | null>(sent && "more" in sent ? sent.more.first : null);
  const [zooms, setZooms] = useState<Zooms>({});
  const [liked, setLiked] = useState<readonly number[]>([]);
  const [adding, setAdding] = useState<Added | null>(sent && "add" in sent ? sent.add : null);
  /** What the last listen found, until the next answer. */
  const [news, setNews] = useState<string | null>(sent && "more" in sent ? newsOf(sent.more) : null);

  // Kept as a moment, not a number, so finding more balls doesn't jump to another one.
  const first = Math.max(0, shots.findIndex((s) => !s.mark));
  const n = where ? shots.reduce((best, s, i) => (gap(s, where) < gap(shots[best], where) ? i : best), 0) : first;
  const shot: Shot | undefined = shots[n];
  const byWatch = shot !== undefined && felt.has(shot.take);
  const to = (i: number) => shots[i] && setWhere({ take: shots[i].take, t: shots[i].t });
  const mark = (m: Mark) => {
    if (!shot) return;
    setNews(null);
    onSay({ ...said, marks: answer(said.marks, takes, shot, m) });
    const next = [...shots.keys()].filter((i) => i !== n && !shots[i].mark);
    const on = next.find((i) => i > n) ?? next[0];
    if (on === undefined) onEnd();
    else to(on);
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (adding || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.target instanceof HTMLInputElement && e.key.startsWith("Arrow")) return;
      if (e.key === "i") mark("in");
      else if (e.key === "o") mark("out");
      else if (e.key === "n") mark("not");
      else if (e.key === "ArrowRight") to(n + 1);
      else if (e.key === "ArrowLeft") to(n - 1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const seen: Seen[] = shot ? anglesAt(takes[shot.take], clips, shot.t).map((p) => ({ clip: p.clip, file: files[p.clip], at: onClip(p, shot.t) })) : [];
  const best = [...liked].reverse().find((c) => seen.some((s) => s.clip === c)) ?? null;
  const letters = lettersOf(shots, Infinity);
  const ins = letters.split("i").length - 1;
  const answered = shots.filter((s) => s.mark).length;
  const byHand = () => {
    const from = seen.find((s) => s.clip === best) ?? seen[0];
    setAdding(from ? { clip: from.clip, t: from.at } : { clip: 0, t: 0 });
  };
  // Sent here only to add one: closing that without adding goes back to the count.
  const notAdding = () => (sent && "add" in sent && !where ? onEnd() : setAdding(null));

  if (adding) {
    return (
      <Over title={shots.length ? `Find the hit ${BRAND} missed.` : "Find a hit."} onClose={notAdding}>
        {files.length > 1 && (
          <div role="group" aria-label="Look in" className="flex flex-wrap gap-2">
            {files.map((_, c) => (
              <Segment key={c} pressed={c === adding.clip} onClick={() => setAdding({ clip: c, t: 0 })}>
                {clipName(c)}
              </Segment>
            ))}
          </div>
        )}
        <FindMoment key={adding.clip} file={files[adding.clip]} name={clipName(adding.clip)} seconds={clips[adding.clip].seconds} at={adding.t} onAt={(t) => setAdding({ clip: adding.clip, t })} />
        <Button
          type="button"
          onClick={() => {
            const take = takes.findIndex((t) => t.clips.some((p) => p.clip === adding.clip));
            const p = takes[take].clips.find((x) => x.clip === adding.clip)!;
            onSay({ ...said, added: addOne(said.added, takes, adding) });
            setWhere({ take, t: adding.t * p.rate + p.shift });
            setAdding(null);
          }}
          className="mt-auto h-14 w-full"
        >
          The hit is here
        </Button>
      </Over>
    );
  }
  return (
    <Over
      wide
      onClose={onClose}
      title={
        shot ? (
          <span className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
            <span>
              Ball {n + 1} <span className="text-(--soft)">of {shots.length}</span>
            </span>
            {letters && (
              <span className={cn(mono.value, "text-[14px]")}>
                <span style={{ color: YOU_COLOUR }}>{ins} in</span> <span className="text-(--soft)">· {letters.length - ins} out</span>
              </span>
            )}
          </span>
        ) : (
          "No hits heard."
        )
      }
    >
      {/* The answers under the video on a phone, and beside it on a laptop, where everything fits without scrolling. */}
      <div className={cn("flex flex-1 flex-col gap-4 lg:gap-8", shot && "lg:grid lg:flex-none lg:grid-cols-[minmax(0,1fr)_300px] lg:items-start")}>
        {shot ? (
          <Angles seen={seen} zooms={zooms} onZoom={(c, at) => setZooms({ ...zooms, [c]: at })} first={best} onFirst={(c) => setLiked([...liked.filter((x) => x !== c), c])} />
        ) : (
          <div className="flex flex-1 flex-col justify-center gap-4">
            <p className="max-w-[34em] text-[16px] leading-relaxed text-(--soft)">{BRAND} listens for the sound of the hit, and didn&apos;t hear any in {files.length === 1 ? "this clip" : "these clips"}. You can still mark {files.length === 1 ? "it" : "them"} yourself.</p>
            <Button type="button" onClick={onPlaying} className="h-14 w-full sm:max-w-sm">
              Mark as it plays
            </Button>
          </div>
        )}
        <div className={cn("flex flex-col gap-4", shot && "mt-auto lg:mt-0")}>
          {shot && (
            <div className="flex flex-col gap-2.5 [touch-action:manipulation]">
              {news && (
                <p role="status" className="text-[14px] leading-relaxed text-(--soft)">
                  {news}
                </p>
              )}
              <p className="flex items-baseline justify-between gap-3 text-[15px] leading-snug">
                {question}
                {shot.turn !== null ? (
                  <span className={cn(mono.value, "shrink-0 text-[13px] text-(--soft)")}>Wrist {Math.round(shot.turn).toLocaleString("en-GB")}°/s</span>
                ) : shot.pull !== null ? (
                  <span className={cn(mono.value, "shrink-0 text-[13px] text-(--soft)")}>Wrist {shot.pull.toFixed(1)} g</span>
                ) : null}
              </p>
              <div className="grid grid-cols-2 gap-2.5">
                {(["in", "out"] as const).map((m) => (
                  <Button key={m} type="button" variant={m === "in" ? "default" : "outline"} aria-pressed={shot.mark === m} onClick={() => mark(m)} className={cn("h-[clamp(64px,10svh,96px)] text-[21px]!", shot.mark && shot.mark !== m && "opacity-45", shot.mark === m && "outline-2 outline-offset-2 outline-(--you)")}>
                    {MARKS[m]}
                  </Button>
                ))}
              </div>
              <div className="flex items-center gap-2.5">
                <Button type="button" variant="outline" aria-label="The ball before" disabled={n === 0} onClick={() => to(n - 1)} className="size-11 shrink-0 p-0!">
                  <ChevronLeft aria-hidden />
                </Button>
                <Button type="button" variant="outline" aria-pressed={shot.mark === "not"} onClick={() => mark("not")} className={cn("h-11 min-w-0 flex-1", shot.mark === "not" && "outline-2 outline-offset-2 outline-(--you)")}>
                  Not my shot
                </Button>
                <Button type="button" variant="outline" aria-label="The ball after" disabled={n === shots.length - 1} onClick={() => to(n + 1)} className="size-11 shrink-0 p-0!">
                  <ChevronRight aria-hidden />
                </Button>
              </div>
            </div>
          )}
          {shot && (
            <details className="border-t">
              <Summary>Hits missing, or too many stops?</Summary>
              <div className="flex flex-col gap-3 pb-3">
                <p className="text-[14px] leading-relaxed text-(--soft)">{byWatch ? "These are the hits your watch felt." : `${BRAND} stops at loud, sharp sounds. Softer hits need it to listen harder, and then it stops at more things that aren't yours. If the place was too loud for that, mark them as it plays instead: you watch it through and tap In or Out.`}</p>
                <div className="flex flex-wrap gap-2">
                  {!byWatch && (
                    <>
                      <Button
                        type="button"
                        variant="outline"
                        disabled={reach >= REACH.most}
                        onClick={() =>
                          holdThen(shot, setWhere, () => {
                            const more = onHarder();
                            setNews(more ? newsOf(more) : "No more hits heard.");
                          })
                        }
                      >
                        Listen harder
                      </Button>
                      <Button
                        type="button"
                        variant="outline"
                        disabled={reach <= REACH.least}
                        onClick={() =>
                          holdThen(shot, setWhere, () => {
                            setNews(null);
                            onSofter();
                          })
                        }
                      >
                        Only the loudest
                      </Button>
                    </>
                  )}
                  <Button type="button" variant="outline" onClick={byHand}>
                    <Plus aria-hidden /> Add one myself
                  </Button>
                  <Button type="button" variant="outline" onClick={onPlaying}>
                    Mark as it plays
                  </Button>
                </div>
              </div>
            </details>
          )}
          {answered > 0 && letters && (
            <Button type="button" variant="ghost" onClick={onEnd} className="self-start px-0!">
              Stop here and see the count
            </Button>
          )}
        </div>
      </div>
    </Over>
  );
}

const newsOf = ({ more }: More) => `${more} more ${more === 1 ? "hit" : "hits"} heard.`;
/** Where to start looking for a hit that was missed: the first ball, on the first clip that saw it. */
function startAt({ takes, clips, shots }: BallsProps["film"]): Added {
  const p = shots[0] && anglesAt(takes[shots[0].take], clips, shots[0].t)[0];
  return p ? { clip: p.clip, t: onClip(p, shots[0].t) } : { clip: 0, t: 0 };
}
/** Where to start marking as it plays: in the first clip that isn't finished, after the last ball that was marked. */
function carryOn({ takes, clips, shots }: BallsProps["film"], own: readonly number[]): Added {
  const on = (i: number) => shots.filter((s) => s.take === i);
  const next = takes.findIndex((t, i) => !isOwn(t, own) && !(on(i).length && on(i).every((s) => s.mark)));
  const last = (next < 0 ? shots : on(next)).filter((s) => s.mark === "in" || s.mark === "out").at(-1);
  if (next >= 0 && !last) return { clip: takes[next].clips[0].clip, t: 0 };
  const p = last && anglesAt(takes[last.take], clips, last.t)[0];
  return p ? { clip: p.clip, t: Math.min(onClip(p, last.t) + 1.5, clips[p.clip].seconds) } : { clip: 0, t: 0 };
}
/** How far a ball is from a moment. Another take is further than anything in this one. */
const gap = (s: Where, w: Where) => (s.take === w.take ? 0 : 1e6) + Math.abs(s.t - w.t);
/** Stays on this ball while the list round it changes. */
function holdThen(shot: Shot | undefined, set: (w: Where | null) => void, change: () => void) {
  set(shot ? { take: shot.take, t: shot.t } : null);
  change();
}
