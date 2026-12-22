"use client";

// Before a session: who's here, and how many courts. Everyone in the team starts ticked, because taking out the few who
// didn't come is quicker than ticking everyone who did. What is ticked and typed is kept, so a locked phone loses
// nothing.

import { useId, useState } from "react";
import { flushSync } from "react-dom";
import { ArrowLeft, Check } from "lucide-react";
import { Segment, Segments } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { DISPLAY, Label, LinkButton, RowLink } from "./bits";
import { MOST_COURTS, dropSetup, putSession, putSetup, type Book, type Session, type Setup } from "./book";
import { AREA, Field, Part, needWords } from "./fix-fields";
import { PRACTICE_BALLS, TEST_BALLS, hasTwin, type Plan, type Store, type Team } from "./plan";
import { addNames, begin, canCarryOn, carryOn, deal, namesIn, peopleOf, placeWords, sessionOf, setupOf, soon, soonWords, tallyOf } from "./session";
import { go } from "./use-page";
import { capital, day, joinedAt } from "./words";

/** A button that is somebody's name, as they write it. */
export const NAME = "h-auto! min-h-12! gap-2 py-2 text-[15px]! tracking-normal! whitespace-normal! normal-case! wrap-anywhere";

/** A tick box in the page's own black and white. Its label goes round it, and has to be `relative`. */
export const Tick = ({ checked, onChange }: { checked: boolean; onChange: () => void }) => (
  <>
    <input type="checkbox" checked={checked} onChange={onChange} className="peer sr-only" />
    <span aria-hidden className="grid size-6 shrink-0 place-items-center border border-(--line-strong) text-transparent peer-checked:border-foreground peer-checked:bg-foreground peer-checked:text-background peer-focus-visible:outline peer-focus-visible:outline-offset-3">
      <Check className="size-4" />
    </span>
  </>
);

type Props = { team: Team; store: Store; book: Book; now: number; onSave: (s: Store, b: Book) => void };

/** For the few days before a re-test is due: is today it? Only the captain can say, once for everyone. */
export function EarlyAsk({ plans, early, onPick }: { /** Whose is due soon. */ plans: readonly Plan[]; early: boolean | null; onPick: (early: boolean) => void }) {
  return (
    <>
      <p className="text-[15px] leading-relaxed text-pretty wrap-anywhere text-(--soft)">{soonWords(plans)}</p>
      <Segments aria-label="Re-test today?" className="[&>*]:min-w-0! [&>*]:flex-1 [&>*]:px-1!">
        <Segment pressed={early === true} onClick={() => onPick(true)} className="min-h-14!">
          Yes, {TEST_BALLS} balls
        </Segment>
        <Segment pressed={early === false} onClick={() => onPick(false)} className="min-h-14!">
          No, practice
        </Segment>
      </Segments>
      <p className="text-[14px] leading-relaxed text-pretty text-(--soft)">
        Yes sets today beside their first count. No is {PRACTICE_BALLS} balls, and they count again on the day.
      </p>
    </>
  );
}

const listed = (all: readonly (string | number)[]) => (all.length < 2 ? all.join("") : `${all.slice(0, -1).join(", ")} and ${all.at(-1)}`);

/** How they'll be split, in a line. */
function splitWords(n: number, courts: number, place: { one: string; many: string }): string {
  const sizes = deal(Array.from({ length: n }), courts).map((l) => l.length).filter(Boolean);
  const alone = sizes.filter((s) => s === 1).length;
  const fewer = Math.floor(n / 2);
  const split = sizes.length === 1 ? `All ${n} on one ${place.one}.` : `${n} on ${sizes.length} ${place.many}: ${listed(sizes)}.`;
  if (alone === 0) return split;
  if (n === 1) return "One of them, tapping their own.";
  return `${split} ${alone === 1 ? "One has" : `${capital(["", "", "two", "three", "four", "five", "six"][alone])} have`} nobody to tap for them. On ${fewer} ${fewer === 1 ? place.one : place.many} everyone would.`;
}

export function SessionSetup({ team, store, book, now, onSave }: Props) {
  const ids = { names: useId(), left: useId(), early: useId() };
  const [said, setSaid] = useState("");
  const [empty, setEmpty] = useState(false);
  const [early, setEarly] = useState<boolean | null>(null);
  const [unsaid, setUnsaid] = useState(false);
  const setup = setupOf(book, store, team);
  const text = setup.text ?? ""; // kept as it's typed: an iPhone can load the page again while they look a name up
  const people = peopleOf(store, team, setup.names);
  const members = people.flatMap((p) => p.plan ?? []);
  const here = people.filter((p) => !setup.off.includes(p.key)).length;
  const waiting = namesIn(text).length; // typed and not added yet
  const place = placeWords(team);
  const last = sessionOf(book, team.id);
  const was = last && tallyOf(store, last);
  const away = canCarryOn(store, last, now) ? last : null;
  const close = people.flatMap((p) => (p.plan && !setup.off.includes(p.key) && soon(p.plan, now) ? [p.plan] : []));
  // Which side of the court the box is on goes by the hand, so a new name has one. In another sport the captain's words do.
  const fresh = team.aim.on === "court" ? people.filter((p) => !p.plan && !p.last && !setup.off.includes(p.key)) : [];
  const keep = (next: Setup) => {
    setEmpty(false);
    onSave(store, putSetup(book, next));
  };
  const tick = (key: string) => keep({ ...setup, off: setup.off.includes(key) ? setup.off.filter((k) => k !== key) : [...setup.off, key] });
  const add = () => {
    if (!waiting) return; // the button stays in reach of the keyboard when the box is empty
    const got = addNames(store, team, setup, text);
    keep(got.setup);
    setSaid([got.added.length ? `Added ${listed(got.added)}.` : "", got.had.length ? `${listed(got.had)} ${got.had.length === 1 ? "was" : "were"} on the list.` : ""].filter(Boolean).join(" ") || "No names in that.");
  };
  const start = () => {
    const { setup: all, added } = addNames(store, team, setup, text); // whatever is still in the box counts too
    if (added.length && team.aim.on === "court") {
      flushSync(add); // on the list first, so the captain can say who is left-handed
      const ask = document.getElementById(ids.left);
      ask?.scrollIntoView({ block: "center" });
      return ask?.querySelector("button")?.focus({ preventScroll: true });
    }
    const made = begin(store, team, all, early === true && close.length > 0);
    if (!made) {
      setEmpty(true);
      return document.getElementById(ids.names)?.focus();
    }
    if (close.length > 0 && early === null) {
      setUnsaid(true);
      const ask = document.getElementById(ids.early);
      ask?.scrollIntoView({ block: "center" });
      return ask?.querySelector("button")?.focus({ preventScroll: true });
    }
    open(made);
  };
  const open = (made: { store: Store; session: Session }) => {
    flushSync(() => onSave(made.store, putSession(dropSetup(book, team.id), made.session)));
    go(`/team/${team.id}/session`);
    window.scrollTo({ top: 0, behavior: "instant" }); // the courts are at the address this page was at
    document.querySelector("main")?.focus({ preventScroll: true });
  };
  return (
    <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-9 px-(--ghost-gutter) pt-2">
      <header className="flex flex-col gap-3">
        <a href={`#/team/${team.id}`} className="ghost-inlineLink self-start">
          <ArrowLeft aria-hidden className="size-4" /> <span className="wrap-anywhere">{team.team.name}</span>
        </a>
        <h1 className={cn(DISPLAY, "text-[clamp(44px,12.4vw,72px)] leading-[0.98] wrap-anywhere")}>Who&apos;s here?</h1>
      </header>
      {away && was && (
        <section aria-label="The session you put away" className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 border-y border-(--line-strong) py-5">
          <p className="text-[17px] leading-snug text-pretty">
            Your last session isn&apos;t finished. <span className="text-(--soft)">{was.done.length} of {was.here} counted.</span>
          </p>
          <Button type="button" variant="outline" onClick={() => open(carryOn(store, team, away))} className="h-14 max-sm:w-full sm:px-7!">
            Go back to it
          </Button>
        </section>
      )}
      <div className="grid grid-cols-[minmax(0,1fr)] gap-10 lg:grid-cols-2 lg:gap-x-20">
        <div className="flex min-w-0 flex-col gap-8">
          {people.length > 0 && (
            <section aria-label="Players" className="flex flex-col gap-2">
              <div className="flex flex-wrap items-center justify-between gap-x-4">
                <h2 aria-live="polite" className="text-[21px] leading-tight">
                  {here === people.length ? (here === 1 ? "1 here." : `All ${here} here.`) : `${here} of ${people.length} here.`}
                </h2>
                <Button type="button" variant="ghost" className="px-0!" onClick={() => keep({ ...setup, off: here ? people.map((p) => p.key) : [] })}>
                  {here ? "Untick all" : "Tick all"}
                </Button>
              </div>
              <ul className="grid grid-cols-[repeat(auto-fill,minmax(min(100%,150px),1fr))] gap-x-5 border-t">
                {people.map((p) => (
                  <li key={p.key} className="border-b">
                    <label className="relative flex min-h-14 cursor-pointer items-center gap-3 py-2">
                      <Tick checked={!setup.off.includes(p.key)} onChange={() => tick(p.key)} />
                      <span className="flex min-w-0 flex-col text-muted-foreground peer-checked:text-foreground">
                        <span className="text-[18px] leading-snug wrap-anywhere">{p.name || "No name"}</span>
                        {p.plan && hasTwin(members, p.plan) && <span className="text-[12.5px] text-(--soft)">Joined {joinedAt(p.plan)}</span>}
                      </span>
                    </label>
                  </li>
                ))}
              </ul>
            </section>
          )}
          <Field id={ids.names} label={people.length ? "Anyone else" : "Their first names"}>
            <textarea
              id={ids.names}
              rows={people.length ? 2 : 4}
              value={text}
              autoCapitalize="words"
              autoComplete="off"
              spellCheck={false}
              placeholder={people.length ? undefined : "Sam, Priya, Jo"}
              className={AREA}
              onChange={(e) => {
                keep({ ...setup, text: e.target.value });
                setSaid("");
              }}
              aria-describedby={`${ids.names}-how${empty ? ` ${ids.names}-need` : ""}`}
              aria-invalid={empty || undefined}
            />
            {needWords(empty ? ids.names : null, ids.names, "Tick somebody, or type a name.")}
            <span id={`${ids.names}-how`} className="text-[14px] leading-relaxed text-(--soft)">
              Commas or a line each. Paste a list if you have one.
            </span>
            <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
              <Button type="button" variant="outline" onClick={add} aria-disabled={!waiting} className="h-12 aria-disabled:pointer-events-none aria-disabled:opacity-[.38]">
                {waiting > 1 ? `Add ${waiting} names` : "Add"}
              </Button>
              <span role="status" className="min-w-0 flex-1 text-[14px] leading-relaxed wrap-anywhere text-(--soft)">
                {said}
              </span>
            </div>
          </Field>
          {fresh.length > 0 && (
            <Part title="Anyone left-handed?">
              <div id={ids.left} role="group" aria-label="Left-handed" className="flex flex-wrap gap-2">
                {fresh.map((p) => {
                  const left = setup.left.includes(p.name);
                  return (
                    <Button key={p.key} type="button" variant="outline" aria-pressed={left} onClick={() => keep({ ...setup, left: left ? setup.left.filter((n) => n !== p.name) : [...setup.left, p.name] })} className={NAME}>
                      {p.name}
                      {left && <Check aria-hidden />}
                    </Button>
                  );
                })}
              </div>
              <p className="text-[14px] leading-relaxed text-(--soft)">It decides which side of the court they aim at. Everyone you don&apos;t tap is right-handed.</p>
            </Part>
          )}
        </div>
        <div className="flex min-w-0 flex-col gap-8">
          <Part title={`How many ${place.many}?`}>
            <Segments aria-label={`How many ${place.many}`} className="[&>*]:min-w-0! [&>*]:flex-1 [&>*]:px-0!">
              {Array.from({ length: MOST_COURTS }, (_, i) => (
                <Segment key={i} pressed={setup.courts === i + 1} onClick={() => keep({ ...setup, courts: i + 1 })} className="min-h-14! text-[17px]!">
                  {i + 1}
                </Segment>
              ))}
            </Segments>
            {here + waiting > 0 && (
              <p aria-live="polite" className="text-[16px] leading-relaxed text-pretty">
                {splitWords(here + waiting, setup.courts, place)}
              </p>
            )}
            <p className="text-[15px] leading-relaxed text-pretty text-(--soft)">
              One hits, the next one taps In or Out, then they move along. One phone is enough: pass it round. On a {place.one} with no phone, count on paper and type it in.
            </p>
          </Part>
          {close.length > 0 && (
            <Part title="Re-test today?">
              <div id={ids.early} className="flex flex-col gap-3.5">
                <EarlyAsk
                  plans={close}
                  early={early}
                  onPick={(e) => {
                    setEarly(e);
                    setUnsaid(false);
                  }}
                />
                {unsaid && (
                  <p role="alert" className="text-[14px] text-destructive">
                    Pick one, then start.
                  </p>
                )}
              </div>
            </Part>
          )}
          {last && was && was.here > 0 && !away && (
            <div className="flex flex-col">
              <Label className="pb-3">Last session</Label>
              <RowLink href={`#/team/${team.id}/session/end`}>
                <span className="text-[17px]">
                  {day(last.at)}. <span className="text-(--soft)">{was.done.length} of {was.here} counted.</span>
                </span>
              </RowLink>
            </div>
          )}
        </div>
      </div>
      <div className="sticky bottom-0 z-10 -mx-(--ghost-gutter) mt-auto flex gap-2.5 border-t bg-black px-(--ghost-gutter) pt-3 pb-[max(12px,env(safe-area-inset-bottom))]">
        <Button type="button" onClick={start} className="h-14 min-w-0 flex-1 text-[12px]! sm:max-w-sm">
          {here + waiting ? `Start with ${here + waiting}` : "Start"}
        </Button>
        <LinkButton variant="outline" href={`#/team/${team.id}`} className="h-14">
          Cancel
        </LinkButton>
      </div>
    </div>
  );
}

