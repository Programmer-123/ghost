"use client";

// A session, for whoever is running it: which court, who hits, who taps and who is next, big enough to read off a phone
// at arm's length. Nothing here is timed. A court moves along when that player's count is in, and there are three ways
// to get it in, each from that player's row.

import { useCallback, useEffect, useId, useMemo, useState, type FormEvent } from "react";
import { flushSync } from "react-dom";
import { ArrowLeft } from "lucide-react";
import { Segment, Segments, Summary } from "@/components/ghost/blocks";
import { Button, Input } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { DISPLAY, Label, LinkButton } from "./bits";
import { MOST_COURTS, putSession, type Book, type Session } from "./book";
import { Code } from "./code";
import { CountScreen } from "./count";
import { FIELD, Field, needWords } from "./fix-fields";
import { addCount, ballsFor, dropCount, dropOpen, encode, firstOf, nextRetest, planOf, putPlan, sameAim, takeIn, tapped, type Count, type Hand, type Kind, type Plan, type Route, type Store, type Team } from "./plan";
import { countedHow } from "./practice-words";
import { qrOf } from "./qr";
import { screenCode } from "./screen-code";
import { bringIn, countIn, courtsOf, goLater, isHere, isLive, kindNow, leave, namesIn, nextUp, peopleOf, placeWords, redeal, sessionOf, soon, tallyOf, typedCount, typedIn, whatNow, type Court } from "./session";
import { BeforeShot } from "./session-before";
import { SessionEnd } from "./session-end";
import { EarlyAsk, NAME, SessionSetup } from "./session-setup";
import { TwinAsk } from "./twin-ask";
import { questions } from "./twins";
import { useJoined } from "./use-joined";
import { go, swap, useLink } from "./use-page";
import { KIND_WORDS, capital, countWords, day, retestName, shotWords, targetWords, who } from "./words";

type Save = (s: Store, b: Book) => void;
type Props = { route: Extract<Route, { to: "session" }>; team: Team; store: Store; book: Book; now: number; onSave: Save };
type Running = Omit<Props, "route"> & { session: Session };

export const sessionAt = (team: string, rest = "") => `/team/${team}/session${rest}`;

export function SessionScreen({ route, ...rest }: Props) {
  const { team, store, book, now } = rest;
  const session = sessionOf(book, team.id);
  if (session && route.on === "end") return <SessionEnd {...rest} session={session} />;
  if (!isLive(session, now)) return <SessionSetup team={team} store={store} book={book} now={now} onSave={rest.onSave} />;
  const plan = planOf(store, route.who ?? "");
  if (route.on === "count" && plan && route.kind) return <SessionCount key={plan.id} {...rest} session={session} plan={plan} kind={route.kind} />;
  if (route.on === "code") return <OwnPhone team={team} session={session} plan={plan} now={now} />;
  return <Courts {...rest} session={session} just={route.who} />;
}

// ---- the courts ---------------------------------------------------------------------------------------------------

function Courts({ team, store, book, now, session, onSave, just }: Running & { /** The player who was just counted: their court is the one to show. */ just?: string }) {
  const place = placeWords(team);
  const courts = courtsOf(store, session);
  const tally = tallyOf(store, session);
  const all = tally.left.length === 0;
  const close = tally.left.filter((p) => soon(p, now));
  const [said, setSaid] = useState("");
  const joined = useJoined();
  // What there is to say or ask about whoever has just come in is at the top, so then the page stays there.
  const [stay] = useState(() => Boolean(joined?.steps.some((x) => x.keep === just)) || questions(store, book, team.id).some((q) => q.some((p) => p.id === just)));
  const theirs = courts.find((c) => c.all.some((p) => p.id === just))?.n;
  // After the page has gone to its top, as every new screen does.
  useEffect(() => {
    if (!theirs || theirs === 1 || stay) return;
    const frame = requestAnimationFrame(() => document.getElementById(`court-${theirs}`)?.scrollIntoView({ block: "start", behavior: "instant" }));
    return () => cancelAnimationFrame(frame);
  }, [theirs, just, stay]);

  const keep = (next: Session, st = store) => onSave(st, putSession(book, next));
  const put = (plan: Plan, kind: Kind, hit: number, of: number) => {
    const next = takeIn(dropOpen(store, plan.id), addCount(plan, typedIn(plan, kind, hit, of)));
    const up = nextUp(courtsOf(next, session).filter((c) => c.all.some((p) => p.id === plan.id)), plan.id);
    onSave(next, book);
    setSaid(`${who(plan)}: ${hit} of ${of} in.${up ? ` ${who(up.turn.hits)} is next.` : ""}`);
  };
  const takeOut = (plan: Plan, count: Count) => {
    onSave(putPlan(store, dropCount(plan, count)), book); // and it stays out, whichever phone brings it back
    setSaid(`${who(plan)}'s ${count.hit} of ${count.of} is out. They're to count again.`);
  };
  const open = courts.filter((c) => c.turns.length > 0);
  return (
    <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-8 px-(--ghost-gutter) pt-2">
      <header className="flex flex-col gap-2">
        <a href={`#/team/${team.id}`} className="ghost-inlineLink self-start">
          <ArrowLeft aria-hidden className="size-4" /> <span className="wrap-anywhere">{team.team.name}</span>
        </a>
        <h1 className={cn(DISPLAY, "text-[clamp(44px,12.4vw,72px)] leading-[0.98] wrap-anywhere")}>
          {tally.here === 0 ? "Nobody here." : all ? (tally.here === 1 ? "1 counted." : `All ${tally.here} counted.`) : `${tally.done.length} of ${tally.here} counted.`}
        </h1>
        <p className="text-[15px] leading-relaxed text-pretty text-(--soft)">
          {capital(shotWords(team))}. {targetWords(team)}.
        </p>
      </header>
      <p role="status" className="sr-only">
        {said}
      </p>

      <TwinAsk team={team} store={store} book={book} onSave={onSave} />
      <BeforeShot team={team} store={store} session={session} live />

      <div className={cn("grid grid-cols-[minmax(0,1fr)] gap-x-14 gap-y-9", courts.length > 1 && "md:grid-cols-2", courts.length > 2 && "xl:grid-cols-3")}>
        {courts.map((c) => (
          <CourtNow
            key={c.n}
            court={c}
            place={place.one}
            store={store}
            now={now}
            early={session.early}
            base={sessionAt(team.id)}
            lead={open.length === 1}
            onType={put}
            onTakeOut={takeOut}
            onLater={(p) => {
              keep(goLater(session, p.id));
              setSaid(`${who(p)} goes later.`);
            }}
            onLeave={(p) => {
              keep(leave(session, p.id));
              setSaid(`${who(p)} is off the ${place.many}.`);
            }}
          />
        ))}
      </div>

      <div className="flex flex-col gap-1 border-t pt-2 pb-8">
        <More team={team} store={store} session={session} onSave={(st, s) => keep(s, st)} />
        {close.length > 0 && (
          <details>
            <Summary>Re-test today?</Summary>
            <div className="flex max-w-md flex-col gap-3.5 pt-2 pb-4">
              <EarlyAsk plans={close} early={Boolean(session.early)} onPick={(early) => keep({ ...session, early: early || undefined })} />
            </div>
          </details>
        )}
        <details>
          <Summary>Change the {place.many}</Summary>
          <div className="flex max-w-md flex-col gap-3 pt-2 pb-4">
            <p className="text-[15px] leading-relaxed text-(--soft)">Everyone is dealt out again. Whoever is hitting now stays first.</p>
            <Segments aria-label={`How many ${place.many}`} className="[&>*]:min-w-0! [&>*]:flex-1 [&>*]:px-0!">
              {Array.from({ length: MOST_COURTS }, (_, i) => (
                <Segment key={i} pressed={session.lanes.length === i + 1} onClick={() => session.lanes.length !== i + 1 && keep(redeal(store, session, i + 1))} className="min-h-14! text-[17px]!">
                  {i + 1}
                </Segment>
              ))}
            </Segments>
          </div>
        </details>
      </div>

      <div className="sticky bottom-0 z-10 -mx-(--ghost-gutter) mt-auto flex gap-2.5 border-t bg-black px-(--ghost-gutter) pt-3 pb-[max(12px,env(safe-area-inset-bottom))]">
        <LinkButton variant="outline" href={`#${sessionAt(team.id, "/code")}`} className="h-14 min-w-0 flex-1 sm:max-w-60">
          Team code
        </LinkButton>
        <LinkButton variant={all ? "default" : "outline"} href={`#${sessionAt(team.id, "/end")}`} className="h-14 min-w-0 flex-1 sm:max-w-60">
          Finish
        </LinkButton>
      </div>
    </div>
  );
}

type Actions = { onType: (p: Plan, kind: Kind, hit: number, of: number) => void; onTakeOut: (p: Plan, c: Count) => void; onLater: (p: Plan) => void; onLeave: (p: Plan) => void };

function CourtNow({ court, place, store, now, early, base, lead, onType, onTakeOut, onLater, onLeave }: { court: Court; place: string; store: Store; now: number; early?: boolean; base: string; /** The only one still going, so its button is the screen's main one. */ lead: boolean } & Actions) {
  const { n, all, turns, done } = court;
  const [typing, setTyping] = useState<{ id: string; row: boolean } | null>(null);
  const [sure, setSure] = useState<string | null>(null);
  const id = useId();
  const [turn, next] = turns;
  const last = done[done.length - 1];
  // The field is there and has the cursor before the tap is over, or an iPhone won't bring its keyboard up.
  const type = (plan: Plan, row: boolean) => {
    flushSync(() => setTyping({ id: plan.id, row }));
    document.getElementById(`${id}-hit`)?.focus();
  };
  // To whoever is hitting now, when the button that was tapped has gone. When the whole court has, to the page.
  const settle = () => (document.getElementById(`${id}-now`) ?? document.querySelector("main"))?.focus({ preventScroll: true });
  const back = () => {
    flushSync(() => setTyping(null));
    settle();
  };
  const kind = (plan: Plan) => kindNow(plan, now, early);
  const form = (plan: Plan) => (
    <TypeIn
      key={plan.id + kind(plan)}
      id={id}
      plan={plan}
      kind={kind(plan)}
      onCancel={back}
      onSave={(hit, of) => {
        onType(plan, kind(plan), hit, of);
        back();
      }}
    />
  );
  const ways = (plan: Plan, row: boolean) => <Ways plan={plan} kind={kind(plan)} tapped={tapped(store, plan.id, kind(plan))} base={base} lead={lead && !row} onType={() => type(plan, row)} />;
  return (
    <section id={`court-${n}`} aria-label={`${capital(place)} ${n}`} className="flex min-w-0 scroll-mt-3 flex-col gap-4 border-t border-(--line-strong) pt-4">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 className="text-[19px] leading-tight">
          {capital(place)} {n}
          <span className="text-(--soft)">
            {" "}
            · {done.length} of {all.length} counted
          </span>
        </h2>
        {last && (
          <span className="flex min-w-0 items-baseline gap-2.5 text-[16px]">
            <span className="min-w-0 truncate">{who(last.plan)}</span>
            <span className={cn(mono.value, "text-(--you)")}>
              {last.count.hit}/{last.count.of}
            </span>
          </span>
        )}
      </div>

      {turn ? (
        <>
          <div className="flex flex-wrap items-end justify-between gap-x-4">
            <p id={`${id}-now`} tabIndex={-1} className="min-w-0 outline-none">
              <span className={cn(DISPLAY, "block leading-[1.02] wrap-anywhere", isLong(who(turn.hits)) ? "text-[clamp(36px,10vw,44px)]" : "text-[clamp(48px,14vw,64px)]")}>{who(turn.hits)}</span>{" "}
              <span className="block pt-1.5 text-[21px] leading-snug wrap-anywhere">
                hits{turn.taps ? <>. {who(turn.taps)} taps.</> : <> and taps.</>}
              </span>{" "}
              <span className="block pt-1.5 text-[17px] leading-snug wrap-anywhere text-(--soft)">{whatNow(turn.hits, kind(turn.hits))}</span>
            </p>
            {next && (
              <Button type="button" variant="ghost" onClick={() => onLater(turn.hits)} aria-label={`Later. ${who(turn.hits)} goes after the others.`} className="-mr-4 -mb-2 ml-auto px-4!">
                Later
              </Button>
            )}
          </div>
          {typing && !typing.row && typing.id === turn.hits.id ? form(turn.hits) : ways(turn.hits, false)}
          <p className="text-[21px] leading-snug wrap-anywhere text-(--soft)">
            {next ? (
              <>
                Next: <span className="text-foreground">{who(next.hits)}</span>
                {next.taps && `, ${who(next.taps)} taps`}.
              </>
            ) : (
              `Last one on this ${place}.`
            )}
          </p>
        </>
      ) : (
        <p id={`${id}-now`} tabIndex={-1} className={cn(DISPLAY, "text-[clamp(48px,14vw,64px)] leading-[1.02] outline-none")}>
          {all.length === 1 ? "Done." : all.length === 2 ? "Both done." : `All ${all.length} done.`}
        </p>
      )}

      <details>
        <Summary>Everyone on this {place}</Summary>
        <ul className="flex flex-col pt-1">
          {[...turns.map((t) => ({ plan: t.hits, count: undefined })), ...done].map(({ plan, count }) => (
            <li key={plan.id} id={`${id}-${plan.id}`} tabIndex={-1} className="flex scroll-mt-3 flex-col gap-3 border-t py-3.5 outline-none last:border-b">
              <div className="flex min-h-11 items-center justify-between gap-4">
                <span className="min-w-0 text-[19px] leading-snug wrap-anywhere">
                  {who(plan)}
                  {count && (
                    <span className={cn(mono.value, "pl-3 text-(--you)")}>
                      {count.hit} of {count.of}
                    </span>
                  )}
                  <span className="block pt-0.5 text-[14px] leading-snug text-(--soft)">{count ? madeAs(plan, count) : whatNow(plan, kind(plan))}</span>
                </span>
                {count ? (
                  <Button type="button" variant="ghost" aria-label={sure === plan.id ? `Tap again to take ${who(plan)}'s count out` : `Take it out: ${who(plan)}'s count`} onBlur={() => setSure(null)} onClick={() => {
                      if (sure !== plan.id) return setSure(plan.id);
                      // Their row is one to count again now, and "Not here" is where this button was.
                      flushSync(() => {
                        setSure(null);
                        onTakeOut(plan, count);
                      });
                      document.getElementById(`${id}-${plan.id}`)?.focus();
                    }} className="-mr-4 shrink-0">
                    {sure === plan.id ? "Tap again" : "Take it out"}
                  </Button>
                ) : (
                  <Button type="button" variant="ghost" aria-label={`Not here: ${who(plan)}`} onClick={() => {
                      flushSync(() => onLeave(plan));
                      settle();
                    }} className="-mr-4 shrink-0">
                    Not here
                  </Button>
                )}
              </div>
              {!count && (typing?.row && typing.id === plan.id ? form(plan) : ways(plan, true))}
            </li>
          ))}
        </ul>
      </details>
    </section>
  );
}

/** Which kind a count was, and how it was made when that wasn't at the team's own target. */
function madeAs(plan: Plan, count: Count): string {
  const how = countedHow(plan, count);
  return `${KIND_WORDS[count.kind]}${how ? `, ${how}` : ""}`;
}

/** Too long to be drawn at full size without breaking a word on a phone. */
const isLong = (name: string) => name.split(/[\s-]/).some((word) => word.length > 9);

const WAY = "h-auto! min-h-14! min-w-0 px-1.5! py-2 text-center leading-snug whitespace-normal!";

/** The three ways to get one player's count in. */
function Ways({ plan, kind, tapped, base, lead, onType }: { plan: Plan; kind: Kind; tapped: number; base: string; lead: boolean; onType: () => void }) {
  const here = tapped > 0 ? countWords(kind, tapped) : "Count here";
  const name = who(plan);
  return (
    <div className="grid grid-cols-3 gap-2">
      <LinkButton variant={lead ? "default" : "outline"} href={`#${base}/count/${plan.id}/${kind}`} aria-label={`${here}: ${name}`} className={cn(WAY, !lead && "border-foreground! text-foreground!")}>
        {here}
      </LinkButton>
      <Button type="button" variant="outline" onClick={onType} aria-label={`Type it in: ${name}`} className={WAY}>
        Type it in
      </Button>
      <LinkButton variant="outline" href={`#${base}/code/${plan.id}`} aria-label={`Own phone: ${name}`} className={WAY}>
        Own phone
      </LinkButton>
    </div>
  );
}

/** A count kept on paper, or shouted across. */
function TypeIn({ id, plan, kind, onSave, onCancel }: { id: string; plan: Plan; kind: Kind; onSave: (hit: number, of: number) => void; onCancel: () => void }) {
  const [hit, setHit] = useState("");
  const [of, setOf] = useState(String(ballsFor(kind)));
  const [wrong, setWrong] = useState<{ wrong: string; field: "hit" | "of" } | null>(null);
  const save = (e: FormEvent) => {
    e.preventDefault();
    const got = typedCount(hit, of);
    if (!("wrong" in got)) return onSave(got.hit, got.of);
    setWrong(got);
    document.getElementById(`${id}-${got.field}`)?.focus();
  };
  const field = (key: "hit" | "of", label: string, value: string, set: (v: string) => void) => (
    <Field id={`${id}-${key}`} label={label} className="flex-1">
      <Input
        id={`${id}-${key}`}
        value={value}
        inputMode="numeric"
        autoComplete="off"
        maxLength={3}
        className="h-16! px-1! text-center text-[28px]!"
        onChange={(e) => {
          set(e.target.value);
          setWrong(null);
        }}
        {...(wrong?.field === key ? { "aria-invalid": true, "aria-describedby": `${id}-need` } : {})}
      />
    </Field>
  );
  return (
    <form noValidate onSubmit={save} aria-label={`${who(plan)}'s count`} onKeyDown={(e) => e.key === "Escape" && onCancel()} className="flex flex-col gap-3">
      <div className="flex items-end gap-2.5">
        {field("hit", "In", hit, setHit)}
        <span aria-hidden className="pb-5 text-[17px] text-(--soft)">
          of
        </span>
        {field("of", "Hit", of, setOf)}
        <Button type="submit" className="h-16 min-w-0 flex-[1.3] px-2!">
          Save
        </Button>
      </div>
      {wrong && (
        <span id={`${id}-need`} role="alert" className="text-[14px] text-destructive">
          {wrong.wrong}
        </span>
      )}
      <Button type="button" variant="ghost" onClick={onCancel} className="self-start px-0!">
        Cancel
      </Button>
    </form>
  );
}

/** Somebody who wasn't here when it started. */
function More({ team, store, session, onSave }: { team: Team; store: Store; session: Session; onSave: (s: Store, session: Session) => void }) {
  const id = useId();
  const [text, setText] = useState("");
  const [said, setSaid] = useState("");
  const [empty, setEmpty] = useState(false);
  const place = placeWords(team);
  const away = peopleOf(store, team).filter((p) => !p.plan || !isHere(session, p.plan.id));
  const court = team.aim.on === "court"; // where the hand decides which side they aim at
  const add = (what: { key?: string; text?: string; hand?: Hand }) => {
    const got = bringIn(store, team, session, what);
    if (got.who.length === 0) {
      const known = namesIn(what.text ?? "").length > 0;
      setSaid(known ? "They're here already." : "");
      return setEmpty(!known);
    }
    setText("");
    setSaid(got.who.map((p) => `${who(p)} is on ${place.one} ${got.session.lanes.findIndex((l) => l.includes(p.id)) + 1}.`).join(" "));
    flushSync(() => onSave(got.store, got.session));
    if (what.key) document.getElementById(`${id}-said`)?.focus({ preventScroll: true }); // the name that was tapped has gone from the list
  };
  return (
    <details>
      <Summary>Someone else is here</Summary>
      <div className="flex max-w-md flex-col gap-4 pt-2 pb-4">
        {away.length > 0 && (
          <div role="group" aria-label="In the team, and not here yet" className="flex flex-wrap gap-2">
            {away.map((p) => (
              <Button key={p.key} type="button" variant="outline" onClick={() => add({ key: p.key })} className={NAME}>
                {p.name || "No name"}
              </Button>
            ))}
          </div>
        )}
        <form
          noValidate
          onSubmit={(e) => {
            e.preventDefault();
            if (!court) add({ text });
          }}
          className="flex flex-col gap-3"
        >
          <Field id={id} label="A new name">
            <Input
              id={id}
              value={text}
              autoComplete="off"
              autoCapitalize="words"
              className={FIELD}
              onChange={(e) => {
                setText(e.target.value);
                setEmpty(false);
                setSaid("");
              }}
              {...(empty ? { "aria-invalid": true, "aria-describedby": `${id}-need` } : {})}
            />
          </Field>
          {court ? (
            <div className="flex gap-2">
              {(["right", "left"] as const).map((hand) => (
                <Button key={hand} type="button" variant="outline" onClick={() => add({ text, hand })} className={cn(WAY, "flex-1")}>
                  Add, {hand}-handed
                </Button>
              ))}
            </div>
          ) : (
            <Button type="submit" variant="outline" className="h-14">
              Add
            </Button>
          )}
        </form>
        {needWords(empty ? id : null, id, "Type a name first.")}
        <p id={`${id}-said`} tabIndex={-1} role="status" className="text-[15px] leading-relaxed wrap-anywhere text-(--soft) outline-none empty:hidden">
          {said}
        </p>
      </div>
    </details>
  );
}

// ---- counting here, and on their own phone -------------------------------------------------------------------------

/** The counter every player has, on the captain's phone. Then the next player's, so one phone gets round everybody. */
function SessionCount({ team, store, book, now, session, plan, kind, onSave }: Running & { plan: Plan; kind: Kind }) {
  const base = sessionAt(team.id);
  const place = placeWords(team);
  const back = `${base}/at/${plan.id}`;
  const quit = useCallback(() => swap(back), [back]);
  // This address, opened again after that count went in: a reload, or the phone's own back button.
  const [counted] = useState(() => Boolean(countIn(plan, session)));
  useEffect(() => {
    if (counted) swap(back);
  }, [counted, back]);
  if (counted) return null;
  return (
    <CountScreen
      id={plan.id}
      kind={kind}
      other={false}
      store={store}
      onStore={(s) => {
        const p = planOf(s, plan.id);
        onSave(p && p.counts.length > plan.counts.length ? takeIn(s, p) : s, book);
      }}
      onLeave={quit}
      after={(_, s) => {
        const up = nextUp(courtsOf(s, session), plan.id);
        if (!up) {
          return (
            <>
              <Button onClick={() => swap(`${base}/end`)} className="h-16">
                See what it came to
              </Button>
              <Button variant="outline" onClick={quit} className="h-14">
                Back to the {place.many}
              </Button>
            </>
          );
        }
        const { hits, taps } = up.turn;
        const then = kindNow(hits, now, session.early);
        const moved = !sameAim(hits.aim, plan.aim); // the set that was just finished was on the shot before
        return (
          <>
            <p className="pb-1 text-[21px] leading-snug text-pretty wrap-anywhere">
              <span className="text-(--soft)">
                {capital(place.one)} {up.court.n}.
              </span>{" "}
              {who(hits)} hits{taps ? <>. Give {who(taps)} the phone.</> : <> next.</>}
              {(then !== kind || moved) && (
                <span className="block pt-1 text-[16px] text-(--soft)">
                  {moved && `${capital(shotWords(hits))}. `}
                  {whatNow(hits, then)}
                </span>
              )}
            </p>
            <Button onClick={() => swap(`${base}/count/${hits.id}/${then}`)} className="h-auto! min-h-16! py-3 text-[14px]! whitespace-normal! wrap-anywhere">
              {tapped(s, hits.id, then) ? `Carry on with ${who(hits)}` : `Count ${who(hits)}`}
            </Button>
            <Button variant="outline" onClick={quit} className="h-14">
              Back to the {place.many}
            </Button>
          </>
        );
      }}
    />
  );
}

/**
 * The code a player scans to count on their own phone. The team's code is everyone's: whoever scans it says who they
 * are. A player with counts already gets a code of their own, which takes those counts to a phone that never had them
 * or has lost them, so their next count is a re-test there too. So does one whose count was taken out: it comes off
 * their phone with this, and they can count again.
 */
function OwnPhone({ team, session, plan, now }: { team: Team; session: Session; plan?: Plan; now: number }) {
  const link = useLink();
  const own = useMemo(() => (plan && (plan.counts.length || plan.out) ? screenCode(link("plan", encode(plan))) : null), [plan, link]);
  const squares = useMemo(() => own ?? qrOf(link("team", encode(team))), [own, team, link]);
  const place = placeWords(team);
  const name = plan && who(plan);
  const again = plan && firstOf(plan) && kindNow(plan, now) === "retest";
  const due = plan && session.early && soon(plan, now) ? nextRetest(plan) : null; // only this phone knows it's today
  const bad = plan?.out && !firstOf(plan);
  const steps = [
    own ? `${name} points their camera at this.${again ? " Their first count comes with it." : bad ? " It takes the old count off their phone." : ""}` : `${name ?? "They"} ${name ? "points" : "point"} ${name ? "their" : "a"} camera at this.`,
    own ? "They count on their own page." : name ? `They put in "${name}", or tap it if it's there, and count.` : "They put in their first name, and count.",
    "When they finish, their phone shows a code. Point your camera at it, and the count is in.",
  ];
  return (
    <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-6 px-(--ghost-gutter) pt-2 pb-12">
      <header className="flex flex-col gap-2">
        <a href={`#${sessionAt(team.id, plan ? `/at/${plan.id}` : "")}`} className="ghost-inlineLink self-start">
          <ArrowLeft aria-hidden className="size-4" /> The {place.many}
        </a>
        <h1 className={cn(DISPLAY, "text-[clamp(38px,10.6vw,64px)] leading-[1.02] text-balance wrap-anywhere")}>{name ? `${name}, on their own phone.` : "On their own phones."}</h1>
      </header>
      {plan && due !== null && (
        <section aria-label="Their re-test" className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 border-y border-(--line-strong) py-5">
          <p className="min-w-0 text-[17px] leading-snug text-pretty wrap-anywhere">
            {name}&apos;s own phone would count practice: it has the {retestName(plan) === "Re-test" ? "re-test" : "second check"} down for {day(due)}. <span className="text-(--soft)">To have it today, count it here.</span>
          </p>
          <LinkButton href={`#${sessionAt(team.id, `/count/${plan.id}/retest`)}`} className="h-14 max-sm:w-full sm:px-7!">
            Count here
          </LinkButton>
        </section>
      )}
      <div className="grid grid-cols-[minmax(0,1fr)] gap-7 lg:grid-cols-[minmax(0,440px)_minmax(0,1fr)] lg:gap-x-20">
        <div className="flex flex-col gap-3">
          {squares ? <Code squares={squares} label={own ? `A code that opens ${name}'s page` : `A code that opens the link for ${team.team.name}`} className="max-w-[440px]" /> : <p className="text-[16px] leading-relaxed text-(--soft)">This link is too long for a code. Send it from the team&apos;s page.</p>}
          <Label>{own ? `Only for ${name}` : `For anyone in ${team.team.name}`}</Label>
        </div>
        <div className="flex flex-col gap-6">
          <ol className="flex flex-col">
            {steps.map((words, i) => (
              <li key={i} className="grid grid-cols-[28px_1fr] items-baseline gap-2 border-t py-3.5 text-[17px] leading-relaxed text-pretty last:border-b">
                <span className={cn(mono.value, "text-(--soft)")}>{i + 1}</span>
                <span className="min-w-0 wrap-anywhere">{words}</span>
              </li>
            ))}
          </ol>
          <Button type="button" variant="outline" onClick={() => go(sessionAt(team.id, plan ? `/at/${plan.id}` : ""))} className="h-14 sm:self-start sm:px-7!">
            Back to the {place.many}
          </Button>
        </div>
      </div>
    </div>
  );
}
