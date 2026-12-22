"use client";

// Which hits to use, before anything is measured from them. Sound misses a soft shot and lets in somebody else's, so
// whoever opened the video sees a small picture of each hit, leaves out the wrong ones and adds the missed ones. The
// body check (app/swing) asks this between finding the hits and reading them.

import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { ChevronLeft, ChevronRight, Play, Plus, Undo2, X } from "lucide-react";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { DISPLAY } from "../coach/bits";
import { urlOf } from "../coach/stage";
import { YOU_COLOUR } from "../ghost/colours";
import { Angles, type Zooms } from "./angles";
import { addAt, clockOf, flip, measureWords, noteFor, usedOf, wordsFor, type FoundHit, type Listed } from "./chosen";
import { FindMoment } from "./moment";
import { told, wake } from "./together";

export type { FoundHit } from "./chosen";

type Props = {
  file: File;
  /** What was found, in order. May be empty: then the page asks for them by hand. Read once, so another video or another
   *  search needs its own `key`. */
  hits: readonly FoundHit[];
  /** The most that will be used. */
  most: number;
  /** The fewest that say anything. */
  least: number;
  /** Takes the ones to measure, in order: never more than `most` or fewer than `least`. */
  onUse: (hits: FoundHit[]) => void;
  onCancel: () => void;
};

/** What is open over the list: one hit up close, or the search for another. Both in ms on the clip. */
type Open = { look: number } | { add: number };

export function ChooseHits({ file, hits, most, least, onUse, onCancel }: Props) {
  const [list, setList] = useState<readonly Listed[]>(() => hits.map((h) => ({ ...h, out: false })));
  const [open, setOpen] = useState<Open | null>(null);
  const [said, setSaid] = useState("");
  const { stills, clip, tap } = useStills(file, list.map((h) => h.ms), open !== null);
  const box = useRef<HTMLElement>(null);
  const title = useRef<HTMLHeadingElement>(null);
  /** Where the keyboard goes when nothing is open: a hit's picture, or the button that adds one. */
  const back = useRef<number | "add" | null>(null);
  /** Where to start looking for one that was missed: the last one looked at. */
  const last = useRef(0);
  const [id, noteId] = [useId(), useId()];

  useEffect(() => {
    if (open) return;
    const to = back.current === null ? null : box.current?.querySelector<HTMLElement>(`[data-hit="${back.current}"]`);
    (to ?? title.current)?.focus();
  }, [open]);

  const use = usedOf(list, most);
  const place = new Map(use.map((h, i) => [h.ms, i + 1]));
  const { title: heading, why } = wordsFor(list);
  const note = noteFor(list, most, least);
  const shut = clip === "shut";

  const tell = (what: string, next: readonly Listed[]) => setSaid(`${what} ${usedOf(next, most).length} to measure.`);
  const toggle = (h: Listed) => {
    const next = flip(list, h.ms);
    setList(next);
    tell(`${clockOf(h.ms)} ${h.out ? "put back" : "left out"}.`, next);
  };
  const look = (ms: number) => {
    back.current = last.current = ms;
    setOpen({ look: ms });
  };
  const find = () => {
    back.current = "add";
    setOpen({ add: last.current });
  };
  const add = (ms: number) => {
    const next = addAt(list, ms);
    back.current = last.current = ms;
    setList(next);
    tell(`${clockOf(ms)} ${next.length > list.length ? "added" : "moved"}.`, next);
  };

  const adding = (variant: "default" | "outline", words: string, className: string) => (
    <Button variant={variant} data-hit="add" onClick={find} className={className}>
      <Plus aria-hidden /> {words}
    </Button>
  );
  return (
    <section ref={box} aria-labelledby={id} className="flex min-w-0 flex-col gap-6">
      <div className="flex flex-col gap-3">
        <div className="flex items-start justify-between gap-4">
          <h2 ref={title} id={id} tabIndex={-1} className={cn(DISPLAY, "min-w-0 text-[clamp(30px,8.6vw,44px)] leading-[1.06] text-balance outline-none")}>
            {heading}
          </h2>
          <Button variant="ghost" onClick={onCancel} className="-mt-1 px-0!">
            Cancel
          </Button>
        </div>
        {(list.length > 0 || !shut) && <p className="max-w-[40em] text-[15px] leading-relaxed text-pretty text-(--soft)">{why}</p>}
        {shut && (
          <p role="alert" className="max-w-[40em] text-[15px] leading-relaxed text-pretty">
            This browser can&apos;t show this video, so there are no pictures to go by. Try it on the phone that filmed it.
          </p>
        )}
        {tap && (
          <Button variant="outline" onClick={tap} className="h-12 self-start">
            <Play aria-hidden /> Show the pictures
          </Button>
        )}
      </div>

      {list.length > 0 ? (
        <>
          <div className="@container">
            <ul className={cn("grid grid-cols-2 gap-x-2.5 gap-y-5", clip && !shut && clip.shape < 1 ? "@xl:grid-cols-4 @4xl:grid-cols-6" : "@xl:grid-cols-3 @4xl:grid-cols-4")}>
              {list.map((h) => (
                <Tile key={h.ms} hit={h} place={place.get(h.ms)} still={shut ? null : stills.get(h.ms)} shape={clip && !shut ? clip.shape : 16 / 9} onLook={() => look(h.ms)} onFlip={() => toggle(h)} />
              ))}
            </ul>
          </div>
          <div className="sticky bottom-0 z-10 flex flex-col gap-2.5 border-t bg-black pt-3 pb-[max(12px,env(safe-area-inset-bottom))]">
            {note && (
              <p id={noteId} className="text-[14px] leading-relaxed text-pretty text-(--soft)">
                {note}
              </p>
            )}
            <div className="flex gap-2.5">
              <Button variant={use.length < least ? "outline" : "default"} disabled={use.length < least} aria-describedby={note ? noteId : undefined} onClick={() => onUse(use)} className="h-14 min-w-0 flex-1 px-2! sm:max-w-sm">
                {measureWords(use.length)}
              </Button>
              {!shut && adding(use.length < least ? "default" : "outline", "Add one", "h-14 px-4!")}
            </div>
          </div>
        </>
      ) : (
        !shut && (
          <div className="flex flex-col gap-3">
            {adding("default", "Find a hit", "h-14 w-full sm:max-w-sm")}
            <p className="text-[14px] leading-relaxed text-pretty text-(--soft)">{`It takes at least ${least} to give a number, and up to ${most} are measured.`}</p>
          </div>
        )
      )}
      <p role="status" className="sr-only">
        {said}
      </p>

      {open && "look" in open && <Look file={file} list={list} at={open.look} onLook={look} onFlip={toggle} onClose={() => setOpen(null)} />}
      {open && "add" in open && <Add file={file} seconds={clip && !shut ? clip.seconds : 0} start={open.add} any={list.length > 0} said={said} onAdd={add} onClose={() => setOpen(null)} />}
    </section>
  );
}

const BY: Record<FoundHit["by"], string | null> = { heard: null, seen: "seen", "by hand": "by hand" };

/** One hit: its picture, which opens it, and the button that leaves it out or puts it back. */
function Tile({ hit, place, still, shape, onLook, onFlip }: { hit: Listed; /** Its number among the ones to measure. */ place: number | undefined; /** Not there yet, or null when it can't be had. */ still: string | null | undefined; shape: number; onLook: () => void; onFlip: () => void }) {
  const at = clockOf(hit.ms);
  const not = place ? (still === null ? "No picture" : null) : hit.out ? "Left out" : "Not used";
  return (
    <li className="flex min-w-0 flex-col">
      <button type="button" data-hit={hit.ms} onClick={onLook} aria-label={`${[not, place, at, BY[hit.by]].filter(Boolean).join(" ")}. Look closer`} className="relative block w-full overflow-hidden border bg-black transition-colors [touch-action:manipulation] hover:border-(--line-strong)" style={{ aspectRatio: shape }}>
        {/* eslint-disable-next-line @next/next/no-img-element -- a picture from a video on this phone */}
        {still && <img src={still} alt="" className={cn("absolute inset-0 size-full object-cover", !place && "opacity-25")} />}
        {not && (
          <span className="absolute inset-0 grid place-items-center">
            <span className={cn(mono.label, "bg-black px-2 py-1 text-(--soft)")}>{not}</span>
          </span>
        )}
        <span className={cn(mono.label, "absolute bottom-0 left-0 flex gap-2 bg-black px-2 py-1 tracking-[0.1em]! text-(--soft)")}>
          {place && <span style={{ color: YOU_COLOUR }}>{place}</span>}
          <span className={cn(place && "text-foreground")}>{at}</span>
          {BY[hit.by]}
        </span>
        <Play aria-hidden className="absolute right-0 bottom-0 box-content size-3 bg-black p-1.5 text-(--soft)" />
      </button>
      <Button variant="outline" onClick={onFlip} aria-label={`${hit.out ? "Put back" : "Leave out"} the hit at ${at}`} className="-mt-px w-full px-2!">
        {hit.out ? <Undo2 aria-hidden /> : <X aria-hidden />} {hit.out ? "Put back" : "Leave out"}
      </Button>
    </li>
  );
}

// ---- over the list --------------------------------------------------------------------------------------------------

/** A full screen over the page, with its own way out. Where the keyboard goes afterwards is the list's to say. */
function Panel({ title, under, wide = false, onClose, children }: { title: string; under?: ReactNode; wide?: boolean; onClose: () => void; children: ReactNode }) {
  const id = useId();
  const box = useRef<HTMLDialogElement>(null);
  const head = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    const d = box.current;
    if (d?.showModal) d.showModal(); // keeps the keyboard and a screen reader off the page behind it
    else d?.setAttribute("open", ""); // Safari before 15.4
    head.current?.focus();
    return () => d?.close?.();
  }, []);
  return (
    <dialog
      ref={box}
      aria-labelledby={id}
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      className="fixed inset-0 z-50 m-0 block size-full max-h-none max-w-none overflow-auto overscroll-contain bg-black p-0 text-foreground outline-none"
    >
      <div className={cn("mx-auto flex min-h-full w-full flex-col gap-4 p-[max(12px,env(safe-area-inset-top))_max(16px,env(safe-area-inset-right))_max(16px,env(safe-area-inset-bottom))_max(16px,env(safe-area-inset-left))]", wide ? "max-w-[1400px]" : "max-w-[980px]")}>
        <div className="flex items-center justify-between gap-4">
          <h2 ref={head} id={id} tabIndex={-1} className="min-w-0 text-[19px] leading-tight outline-none">
            {title}
            {under}
          </h2>
          <Button variant="outline" onClick={onClose} aria-label="Close" className="size-11 p-0!">
            <X aria-hidden />
          </Button>
        </div>
        {children}
      </div>
    </dialog>
  );
}

/** One hit, playing over and over, because one picture doesn't always say who is hitting. */
function Look({ file, list, at, onLook, onFlip, onClose }: { file: File; list: readonly Listed[]; at: number; onLook: (ms: number) => void; onFlip: (h: Listed) => void; onClose: () => void }) {
  const [zooms, setZooms] = useState<Zooms>({});
  const n = list.findIndex((h) => h.ms === at);
  const hit = list[n];
  const step = (by: number) => onLook(list[(n + by + list.length) % list.length].ms);
  return (
    <Panel
      wide
      title="Is this their hit?"
      under={
        <span aria-live="polite" className={cn(mono.value, "block pt-1 text-[13px] text-(--soft)")}>
          {clockOf(at)} · {n + 1} of {list.length}
          {hit.out && " · left out"}
        </span>
      }
      onClose={onClose}
    >
      <div className="flex flex-1 flex-col gap-4 lg:grid lg:flex-none lg:grid-cols-[minmax(0,1fr)_300px] lg:items-start lg:gap-8">
        <Angles seen={[{ clip: 0, file, at: at / 1000 }]} zooms={zooms} onZoom={(c, to) => setZooms({ [c]: to })} first={0} onFirst={() => {}} />
        <div className="mt-auto flex items-center gap-2.5 lg:mt-0">
          <Button variant="outline" aria-label="The hit before" disabled={list.length < 2} onClick={() => step(-1)} className="h-14 w-11 p-0!">
            <ChevronLeft aria-hidden />
          </Button>
          <Button variant={hit.out ? "default" : "outline"} onClick={() => onFlip(hit)} className="h-14 min-w-0 flex-1 px-2!">
            {hit.out ? <Undo2 aria-hidden /> : <X aria-hidden />} {hit.out ? "Put it back" : "Leave it out"}
          </Button>
          <Button variant="outline" aria-label="The hit after" disabled={list.length < 2} onClick={() => step(1)} className="h-14 w-11 p-0!">
            <ChevronRight aria-hidden />
          </Button>
        </div>
      </div>
    </Panel>
  );
}

/** Finding one that was missed, or all of them, one after another. */
function Add({ file, seconds, start, any, said, onAdd, onClose }: { file: File; seconds: number; start: number; any: boolean; said: string; onAdd: (ms: number) => void; onClose: () => void }) {
  const [at, setAt] = useState(start / 1000);
  const [added, setAdded] = useState(false);
  const film = useRef<HTMLDivElement>(null);
  // While it plays, the clock under the slider runs up to a quarter of a second behind the picture. The hit is where
  // the picture is, unless the two are far apart because a jump is still on its way.
  const seen = (v: HTMLVideoElement | null | undefined) => (v && Math.abs(v.currentTime - at) < 0.5 ? v.currentTime : at);
  const add = () => onAdd(Math.round(1000 * seen(film.current?.querySelector("video"))));
  return (
    <Panel title={any && !added ? "Find the hit that was missed." : added ? "Find the next one." : "Find a hit."} onClose={onClose}>
      <p className="text-[14.5px] leading-relaxed text-pretty text-(--soft)">Play it, then use the small steps to stop where the ball is hit. That moment is the one that gets measured.</p>
      <div ref={film} onPauseCapture={(e) => setAt(seen(e.target as HTMLVideoElement))}>
        <FindMoment file={file} name="The video" seconds={seconds} at={at} onAt={setAt} />
      </div>
      <p role="status" className="min-h-6 text-[14.5px] leading-relaxed">
        {added && said}
      </p>
      <div className="mt-auto flex flex-col gap-2.5 sm:flex-row">
        <Button
          onClick={() => {
            add();
            onClose();
          }}
          className="h-14 sm:flex-1"
        >
          The hit is here
        </Button>
        <Button
          variant="outline"
          onClick={() => {
            add();
            setAdded(true);
          }}
          className="h-14 sm:flex-1"
        >
          Add it and find another
        </Button>
      </div>
    </Panel>
  );
}

// ---- the pictures ---------------------------------------------------------------------------------------------------

/** The long side of a picture, in points: about what two in a row on a phone take up. */
const LONG_PT = 320;
/** How long to wait for a video to open, and for one jump in it. A long clip on an old phone is slow. */
const OPEN_MS = 10_000, JUMP_MS = 10_000;
/** ...and for the new picture to be up once the jump is done, where the browser doesn't say. */
const SHOWN_MS = 400;
/** Times a clip is opened. A phone short of room can drop a video part way through, and often takes it back. */
const TRIES = 3;

const wait = (ms: number) => new Promise<void>((done) => window.setTimeout(done, ms));
const orFail = (v: HTMLVideoElement, what: string, ms: number) => Promise.race([told(v, what, ms), told(v, "error", ms)]);

/** A video nobody sees. Safari copies only black from one that isn't on the page, so it sits there, a dot. */
function offstage(file: File): HTMLVideoElement {
  const v = document.createElement("video");
  v.setAttribute("aria-hidden", "true");
  Object.assign(v, { muted: true, playsInline: true, preload: "auto", tabIndex: -1 });
  Object.assign(v.style, { position: "fixed", left: "0", top: "0", width: "2px", height: "2px", opacity: "0.01", pointerEvents: "none" });
  v.src = urlOf(file);
  document.body.append(v);
  return v;
}

/** The picture at `at` (s), small. Null when there is none to be had, because one from another moment would be worse. */
async function stillAt(v: HTMLVideoElement, canvas: HTMLCanvasElement, at: number): Promise<string | null> {
  const g = canvas.getContext("2d", { willReadFrequently: true });
  if (!g || v.error) return null;
  const from = v.currentTime;
  const to = Math.min(at, Math.max(0, v.duration - 0.05));
  // A browser can say it has got there with the last picture still up, so this waits for one from nearer here than there.
  const shown = new Promise<void>((done) => {
    const next = (_: number, frame: { mediaTime: number }) => (Math.abs(frame.mediaTime - to) <= Math.abs(frame.mediaTime - from) ? done() : v.requestVideoFrameCallback(next));
    v.requestVideoFrameCallback?.(next);
  });
  const there = orFail(v, "seeked", JUMP_MS);
  v.currentTime = to;
  await there;
  if (v.seeking || v.error) return null;
  await Promise.race([shown, wait(SHOWN_MS)]);
  /** False when all it copied was black: no court is that dark, so the browser handed nothing over. */
  const copy = () => {
    g.drawImage(v, 0, 0, canvas.width, canvas.height);
    return g.getImageData(0, 0, canvas.width, canvas.height).data.some((n, i) => n > 2 && i % 4 < 3);
  };
  if (!copy()) {
    await wait(SHOWN_MS);
    if (!copy()) return null;
  }
  return canvas.toDataURL("image/jpeg", 0.8);
}

/**
 * A small picture of each moment (ms), one after another, all from one video that is let go of when they're done, when
 * the page moves on, or while something else plays the clip (`resting`): an iPhone has room for little more than one.
 */
function useStills(file: File, moments: readonly number[], resting: boolean) {
  const [stills, setStills] = useState<ReadonlyMap<number, string | null>>(new Map());
  const [clip, setClip] = useState<{ shape: number; seconds: number } | "shut" | null>(null);
  /** Starts the video, on a phone that won't without a tap (Low Power Mode does this). */
  const [tap, setTap] = useState<(() => void) | null>(null);
  const done = useRef(new Set<number>());
  const plan = moments.join();
  useEffect(() => {
    const all = plan ? plan.split(",").map(Number) : [];
    const todo = all.filter((ms) => !done.current.has(ms));
    if (resting || (all.length && !todo.length)) return; // with none to show it's still opened, to know that it can be
    let stopped = false;
    let free = () => {};
    /** Opens the clip and works through what's left to do. False when the browser wouldn't open it, or dropped it. */
    const work = async (last: boolean): Promise<boolean> => {
      const v = offstage(file);
      free = () => {
        v.pause();
        v.remove();
        v.removeAttribute("src");
        v.load();
      };
      await orFail(v, "loadedmetadata", OPEN_MS);
      if (stopped) return true;
      if (!v.videoWidth) {
        if (last) setClip("shut");
        return false;
      }
      setClip({ shape: v.videoWidth / v.videoHeight, seconds: Number.isFinite(v.duration) ? v.duration : 0 });
      if (!todo.length) return true;
      if (!(await wake(v)) && !stopped) {
        await new Promise<void>((go) => setTap(() => () => void wake(v).then(() => go())));
        setTap(null);
      }
      const small = Math.min(1, (LONG_PT * Math.min(2, window.devicePixelRatio)) / Math.max(v.videoWidth, v.videoHeight));
      const canvas = document.createElement("canvas");
      canvas.width = Math.round(v.videoWidth * small);
      canvas.height = Math.round(v.videoHeight * small);
      while (todo.length) {
        const ms = todo[0];
        const still = stopped ? null : await stillAt(v, canvas, ms / 1000);
        if (stopped) return true;
        if (v.error) return false;
        done.current.add(ms);
        todo.shift();
        setStills((s) => new Map(s).set(ms, still));
      }
      return true;
    };
    void (async () => {
      for (let n = 1; n <= TRIES && !stopped; n += 1) {
        const finished = await work(n === TRIES);
        free();
        if (finished) return;
      }
      if (!stopped) setStills((s) => new Map([...s, ...todo.map((ms) => [ms, null] as const)])); // these are tried again after the next thing opened
    })();
    return () => {
      stopped = true;
      setTap(null);
      free();
    };
  }, [file, plan, resting]);
  return { stills, clip, tap };
}
