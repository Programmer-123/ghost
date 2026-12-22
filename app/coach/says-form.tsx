"use client";

// The messages a coach sends most, in their own words. Each is shown as a player would get it while it's typed, with
// what the page adds, so there is nothing to imagine and nothing to break.

import { useEffect, useRef, useState } from "react";
import { Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { DISPLAY, Label, LinkButton } from "./bits";
import { AREA } from "./fix-fields";
import { Back } from "./menu";
import { LIMITS, SAY_IDS, cleanLines, type Plan, type SayId, type Says, type Store } from "./plan";
import { SAYS, strangers, type Blank } from "./says";
import { messageFor, praiseFor } from "./week";
import { ownOf } from "./words";

/** Nobody real, so a coach can see how it reads before any of their players get it. */
const EXAMPLE: Plan = {
  id: "example1", made: 0, coach: "", player: "Maya", hand: "right", aim: { on: "words", shot: "backhand", target: "Past the service line" }, fix: null, cue: "Racket up early.", drill: "", gap: 2, other: "",
  counts: [{ at: 0, kind: "first", hit: 14, of: 40 }, { at: 1, kind: "practice", hit: 13, of: 20 }], remote: true, noVideo: true, sample: true,
};
const LINK = "https://their.link";

export function SaysScreen({ store, at, onStore }: { store: Store; /** The one they came to change. */ at?: SayId; onStore: (s: Store) => void }) {
  const [says, setSays] = useState(() => Object.fromEntries(SAY_IDS.map((id) => [id, store.says?.[id] ?? SAYS[id].ours])) as Record<SayId, string>);
  const own = ownOf(store);
  const save = () => {
    // Only what is theirs is kept, so a better wording of ours still reaches whoever left it alone.
    const theirs = SAY_IDS.map((id) => [id, cleanLines(says[id], LIMITS.say)] as const).filter(([id, text]) => text && text !== SAYS[id].ours);
    onStore({ ...store, says: theirs.length ? Object.fromEntries(theirs) : undefined });
  };
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        save();
      }}
      className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-10 px-(--ghost-gutter) pt-2 pb-12"
    >
      <header className="flex flex-col gap-3">
        <Back href="#/week">This week</Back>
        <h1 className={cn(DISPLAY, "text-[clamp(40px,11vw,60px)] leading-none text-balance")}>What you say.</h1>
        <p className="max-w-[60ch] text-[16px] leading-relaxed text-pretty text-(--soft)">Write each one once. Every player gets their own name and numbers in it, and the page adds what to do next.</p>
      </header>
      <div className="flex flex-col gap-12">
        {SAY_IDS.map((id) => (
          <Say key={id} id={id} text={says[id]} says={{ ...own.says, ...says }} book={own.book} open={at === id} onText={(text) => setSays({ ...says, [id]: text })} />
        ))}
      </div>
      <footer className="flex flex-col gap-4 border-t pt-6">
        <div className="flex gap-2.5">
          <Button type="submit" className="h-14 px-8! max-sm:flex-1">Save</Button>
          <LinkButton variant="outline" href="#/week" className="h-14 px-6!">Cancel</LinkButton>
        </div>
        <p className="text-[14px] leading-relaxed text-pretty text-(--soft)">Your words are kept on this phone, and in any copy you save of your players.</p>
      </footer>
    </form>
  );
}

function Say({ id, text, says, book, open, onText }: { id: SayId; text: string; says: Says; book?: string; open: boolean; onText: (text: string) => void }) {
  const { title, when, ours, blanks } = SAYS[id];
  const box = useRef<HTMLTextAreaElement>(null);
  const odd = strangers(text);
  useEffect(() => {
    if (open) box.current?.focus();
  }, [open]);
  /** Where the cursor is, or over what's selected. */
  const drop = (blank: Blank) => {
    const el = box.current;
    if (!el) return;
    const [from, to] = [el.selectionStart, el.selectionEnd];
    const before = text.slice(0, from);
    const put = `${before && !/\s$/.test(before) ? " " : ""}[${blank}]`;
    onText(`${before}${put}${text.slice(to)}`.slice(0, LIMITS.say));
    window.setTimeout(() => {
      el.focus();
      el.setSelectionRange(from + put.length, from + put.length);
    });
  };
  const own = { says, book };
  const news = { at: 0, best: false, line: "", did: "13 of 20 on your backhand is your best yet, 65% in" };
  const [sent, link] = (id === "praise" ? praiseFor(EXAMPLE, news, own) : (messageFor(EXAMPLE, id, 0, LINK, own) ?? "")).split(LINK);
  return (
    <section aria-label={title} className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-2 lg:gap-x-20">
      <div className="flex min-w-0 flex-col gap-3.5">
        <label htmlFor={`say-${id}`} className="flex flex-col gap-1.5">
          <span className="text-[21px] leading-tight">{title}</span>
          <span className="text-[14px] text-(--soft)">{when}</span>
        </label>
        <textarea ref={box} id={`say-${id}`} rows={4} value={text} maxLength={LIMITS.say} onChange={(e) => onText(e.target.value)} className={cn(AREA, "[field-sizing:content] min-h-[120px]!")} />
        <div role="group" aria-label="Drop in" className="flex flex-wrap items-center gap-2">
          {blanks.map((b) => (
            <Button key={b} variant="outline" onClick={() => drop(b)} className="px-3!">
              + {b}
            </Button>
          ))}
          {text !== ours && (
            <Button variant="ghost" onClick={() => onText(ours)} className="px-2!">
              Use ours
            </Button>
          )}
        </div>
        {odd.length > 0 && (
          <p role="status" className="text-[14px] leading-relaxed">
            {odd.join(", ")} {odd.length === 1 ? "isn't one of the blanks, so it goes" : "aren't blanks, so they go"} out as you typed {odd.length === 1 ? "it" : "them"}.
          </p>
        )}
      </div>
      <div className="flex min-w-0 flex-col gap-3">
        <span className="flex flex-wrap items-baseline gap-2.5">
          <Label>What a player gets</Label>
          <Tag tone="mock">MOCK</Tag>
        </span>
        <p className="border-l border-(--line-strong) pl-4 text-[15px] leading-relaxed whitespace-pre-line text-(--soft) wrap-anywhere">
          {sent}
          {link !== undefined && <span className="block text-[12.5px] text-muted-foreground">Their own link</span>}
        </p>
      </div>
    </section>
  );
}
