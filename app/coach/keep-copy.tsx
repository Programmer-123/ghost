"use client";

// Saving a copy of the coach's players as a file, and bringing one back. There is no server to keep them on, so this
// is how they reach another phone, or come back to one that has cleared the page.

import { useRef, useState } from "react";
import { ArrowDown, Download, Upload } from "lucide-react";
import { Button } from "@/components/ghost/controls";
import { putMatch, type Match } from "../game/match";
import { useMatches } from "../game/store";
import { getBody, putBody, type Side } from "../swing/store";
import { BRAND_FILE } from "./brand";
import { bring, copyDue, readCopy, sameOwner, writeCopy, type Owned, type OwnedBody } from "./copy";
import { useApple, useInside } from "../install/phone";
import { sendFile } from "./picture";
import type { Store } from "./plan";
import { SLOTS, getPhoto, getStill, putPhoto, putStill } from "./stills";
import { go } from "./use-page";
import { day } from "./words";

type Props = { store: Store; onStore: (s: Store) => void };

const SIDES: readonly Side[] = ["before", "after"];
const SECTION = "keep-a-copy";

const people = (n: number) => (n === 1 ? "1 player" : `${n} players`);
const megabytes = (bytes: number) => (bytes < 100_000 ? "" : ` (${(bytes / 1_000_000).toFixed(1)} MB)`);

async function makeCopy(store: Store, matches: readonly Match[]): Promise<File> {
  const kept: Owned[] = [];
  const checks: OwnedBody[] = [];
  for (const { id, sample } of store.plans) {
    if (sample) continue;
    for (const slot of SLOTS) {
      const still = await getStill(id, slot);
      if (still) kept.push({ id, slot, still });
    }
    for (const side of SIDES) {
      const body = await getBody(id, side);
      if (body) checks.push({ id, side, kept: body });
    }
  }
  // Plain text, because that is a kind of file every phone will share.
  return new File([await writeCopy(store, kept, checks, await getPhoto(), matches)], `${BRAND_FILE}-players-${day(Date.now()).toLowerCase().replace(/\W+/g, "-")}.txt`, { type: "text/plain" });
}

/** Opens a copy, and adds what is in it to this browser. */
export function BringBack({ store, onStore }: Props) {
  const [trouble, setTrouble] = useState(false);
  const [matches, setMatches] = useMatches();
  const input = useRef<HTMLInputElement>(null);
  const open = async (file: File | undefined) => {
    if (!file) return;
    const copy = await readCopy(file).catch(() => null);
    const some = copy && copy.store.plans.length + (copy.store.teams?.length ?? 0) + copy.matches.length > 0;
    setTrouble(!some);
    if (!some) return;
    for (const { id, slot, still } of copy.stills) if (!(await getStill(id, slot))) await putStill(id, slot, still);
    for (const { id, side, kept } of copy.bodies) if (!(await getBody(id, side))) await putBody(id, side, kept);
    if (copy.photo && sameOwner(store, copy.store) && !(await getPhoto())) await putPhoto(copy.photo);
    if (copy.matches.length) setMatches(copy.matches.reduce((all, m) => putMatch(all, m, true), matches));
    // In an empty browser the file is the whole of it, so it counts as the last copy.
    const empty = store.plans.every((p) => p.sample) && !store.teams?.length;
    onStore({ ...bring(store, copy.store), ...(empty ? { copied: Date.now() } : {}) });
    go("/players");
  };
  return (
    <div className="flex flex-col gap-2">
      <input ref={input} type="file" accept=".txt,text/plain" className="sr-only" tabIndex={-1} aria-hidden onClick={(e) => (e.currentTarget.value = "")} onChange={(e) => void open(e.target.files?.[0])} />
      <Button type="button" variant="outline" onClick={() => input.current?.click()} className="self-start max-sm:w-full">
        <Upload aria-hidden /> Bring back a copy
      </Button>
      {trouble && (
        <p role="alert" className="text-[14px] leading-relaxed">
          That file isn&apos;t a copy of your players. Look for one with players in its name.
        </p>
      )}
    </div>
  );
}

/** A line above the players when a week's work is in this browser and nowhere else. */
export function CopyDue({ store, now }: { store: Store; now: number }) {
  const [matches] = useMatches();
  const due = copyDue(store, now, matches.list);
  if (!due) return null;
  const fresh = [[due.since, "count", "counts"], [due.matches ?? 0, "match", "matches"]].flatMap(([n, one, many]) => (n ? [n === 1 ? `1 ${one}` : `${n} ${many}`] : []));
  const down = () => {
    const section = document.getElementById(SECTION);
    section?.scrollIntoView({ block: "center" });
    section?.querySelector("button")?.focus({ preventScroll: true });
  };
  return (
    <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 border-l border-(--line-strong) pl-4">
      <p className="text-[15px] leading-relaxed text-(--soft)">
        {fresh.length ? fresh.join(" and ") : "New players"} since {store.copied ? `your last copy, ${day(store.copied)}` : "you started, and no copy yet"}. They&apos;re in this browser only.
      </p>
      <Button type="button" variant="outline" onClick={down}>
        <ArrowDown aria-hidden /> Save a copy
      </Button>
    </div>
  );
}

/** `brief` is the button alone, for a screen that has said what it's for. */
export function KeepCopy({ store, onStore, brief = false }: Props & { brief?: boolean }) {
  const [inside, apple] = [useInside(), useApple()];
  const [made, setMade] = useState<{ of: Store["plans"]; and: Match[]; file: File } | null>(null);
  const [{ list: matches }] = useMatches();
  const [busy, setBusy] = useState(false);
  const file = made?.of === store.plans && made.and === matches ? made.file : null; // a player changed since then needs a new one
  const make = async () => {
    setBusy(true);
    setMade({ of: store.plans, and: matches, file: await makeCopy(store, matches) });
    setBusy(false);
  };
  const save = async (f: File) => {
    await sendFile(f);
    onStore({ ...store, copied: Date.now() });
  };
  const button = file ? (
    // Its own tap, because a phone only opens its share sheet straight from one.
    <Button type="button" onClick={() => void save(file)} className="self-start max-sm:w-full">
      <Download aria-hidden /> Save {store.plans.length ? people(store.plans.length) : store.teams?.length ? "your team" : "your matches"}
      {megabytes(file.size)}
    </Button>
  ) : (
    <Button type="button" variant="outline" disabled={busy} onClick={() => void make()} className="self-start max-sm:w-full">
      <Download aria-hidden /> {busy ? "Making it" : "Make a copy"}
    </Button>
  );
  const last = store.copied && <p className="text-[14px] text-muted-foreground">Last copy: {day(store.copied)}</p>;
  if (brief) {
    return (
      <div className="flex flex-col gap-2.5">
        {button}
        {last}
      </div>
    );
  }
  return (
    <section id={SECTION} className="flex flex-col gap-4 border-t pt-7">
      <div className="flex flex-col gap-2">
        <h2 className="text-[21px] leading-tight">Keep a copy</h2>
        <p className="max-w-[44em] text-[15px] leading-relaxed text-pretty text-(--soft)">
          {inside ? `Your players are kept on this phone only${apple ? ", and deleting the icon deletes them" : ""}.` : "Your players are kept in this browser only. A private tab forgets them when you close it, and an iPhone clears a page you haven't tapped for a week."} Save a copy each week, or to move to another phone or laptop. A copy holds their names, counts, matches, swing pictures and body checks, and your own details and photo, never a video.
        </p>
      </div>
      <div className="flex flex-col gap-2.5 sm:flex-row">
        {button}
        <BringBack store={store} onStore={onStore} />
      </div>
      {last}
    </section>
  );
}
