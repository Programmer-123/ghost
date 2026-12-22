"use client";

// Saving a copy of the coach's players as a file, and bringing one back. There is no server to keep them on, so this
// is how they reach another phone, or come back to one that has cleared the page.

import { useRef, useState } from "react";
import { Download, Upload } from "lucide-react";
import { Button } from "@/components/ghost/controls";
import { BRAND_FILE } from "./brand";
import { bring, readCopy, writeCopy, type Owned } from "./copy";
import { sendFile } from "./picture";
import type { Store } from "./plan";
import { SLOTS, getStill, putStill } from "./stills";
import { go } from "./use-page";
import { day } from "./words";

type Props = { store: Store; onStore: (s: Store) => void };

const people = (n: number) => (n === 1 ? "1 player" : `${n} players`);
const megabytes = (bytes: number) => (bytes < 100_000 ? "" : ` (${(bytes / 1_000_000).toFixed(1)} MB)`);

async function makeCopy(store: Store): Promise<File> {
  const kept: Owned[] = [];
  for (const { id, sample } of store.plans) {
    for (const slot of sample ? [] : SLOTS) {
      const still = await getStill(id, slot);
      if (still) kept.push({ id, slot, still });
    }
  }
  // Plain text, because that is a kind of file every phone will share.
  return new File([await writeCopy(store, kept)], `${BRAND_FILE}-players-${day(Date.now()).toLowerCase().replace(/\W+/g, "-")}.txt`, { type: "text/plain" });
}

/** Opens a copy, and adds what is in it to this browser. */
export function BringBack({ store, onStore }: Props) {
  const [trouble, setTrouble] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const open = async (file: File | undefined) => {
    if (!file) return;
    const copy = await readCopy(file).catch(() => null);
    const some = copy && copy.store.plans.length + (copy.store.teams?.length ?? 0) > 0;
    setTrouble(!some);
    if (!some) return;
    for (const { id, slot, still } of copy.stills) if (!(await getStill(id, slot))) await putStill(id, slot, still);
    onStore(bring(store, copy.store));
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

export function KeepCopy({ store, onStore }: Props) {
  const [made, setMade] = useState<{ of: Store["plans"]; file: File } | null>(null);
  const [busy, setBusy] = useState(false);
  const file = made?.of === store.plans ? made.file : null; // a player changed since then needs a new one
  const make = async () => {
    setBusy(true);
    setMade({ of: store.plans, file: await makeCopy(store) });
    setBusy(false);
  };
  const save = async (f: File) => {
    await sendFile(f);
    onStore({ ...store, copied: Date.now() });
  };
  return (
    <section className="flex flex-col gap-4 border-t pt-7">
      <div className="flex flex-col gap-2">
        <h2 className="text-[21px] leading-tight">Keep a copy</h2>
        <p className="max-w-[44em] text-[15px] leading-relaxed text-pretty text-(--soft)">
          Your players are kept in this browser only. A private tab forgets them when you close it, and an iPhone clears a page you haven&apos;t tapped for a week. Save a copy each week, or to move to another phone or laptop. A copy holds their names, counts and swing pictures.
        </p>
      </div>
      <div className="flex flex-col gap-2.5 sm:flex-row">
        {file ? (
          // Its own tap, because a phone only opens its share sheet straight from one.
          <Button type="button" onClick={() => void save(file)} className="self-start max-sm:w-full">
            <Download aria-hidden /> Save {store.plans.length ? people(store.plans.length) : "your team"}
            {megabytes(file.size)}
          </Button>
        ) : (
          <Button type="button" variant="outline" disabled={busy} onClick={() => void make()} className="self-start max-sm:w-full">
            <Download aria-hidden /> {busy ? "Making it" : "Make a copy"}
          </Button>
        )}
        <BringBack store={store} onStore={onStore} />
      </div>
      {store.copied && <p className="text-[14px] text-muted-foreground">Last copy: {day(store.copied)}</p>}
    </section>
  );
}
