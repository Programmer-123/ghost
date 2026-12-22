"use client";

// The coach page's frame: which screen the address asks for, and what happens to the plans when a link is opened or a
// count comes in. Two people use it, each on their own phone. The coach's players live in one store and a player's
// own copy in another, so opening a plan link never fills a player's phone with the coach's side of the page.

import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { Front } from "../front/front";
import { pageHref, type PageId } from "../front/pages";
import { Play } from "../front/play";
import { Teams } from "../front/teams";
import { BRAND } from "./brand";
import { CountLink } from "./count-link";
import { Home } from "./home";
import { Mended } from "./mended";
import { Header } from "./menu";
import { JoinScreen } from "./join";
import { CountScreen, type Made } from "./count";
import { DISPLAY, LinkButton, SendBox } from "./bits";
import { BringBack } from "./keep-copy";
import { NotKept } from "./not-kept";
import { PlanForm } from "./plan-form";
import { PlayerLink, BadLink, Gone, OntoTheList, WhereToSend } from "./player-link";
import { PlayerScreen } from "./player";
import { Players } from "./players";
import { Record } from "./record-page";
import { Reply } from "./reply";
import { CardScreen, ResultLink } from "./result";
import { EMPTY_STORE, TEST_BALLS, addCount, adding, firstOf, filmsToo, keepOpen, keepsFor, retestOf, ballsFor, clock, countOf, decode, dropCount, dropPlan, dropTeam, encode, gained, isTeam, lastOf, membersOf, merge, needsYou, parseRoute, planOf, plansOf, putPlan, putTeam, refresh, retestsOf, sameAim, stateOf, takeIn, tapped, teamsOf, verdict, wantsSecond, wasRemoved, dropPlayer, FILM_KEY, type Count, type Kind, type Plan, type Store, type Team } from "./plan";
import { practiceNow, reworded } from "./practice";
import { countMessage, nextUp } from "./practice-words";
import { samplePlans } from "./sample";
import { TeamScreen } from "./team";
import { TeamForm } from "./team-form";
import { dropStills, getStill, isLatest, putStill } from "./stills";
import { LOOSE, dropBodies } from "../swing/store";
import { go, swap, useHash, useLink, useMine, useNow, usePlayers } from "./use-page";
import { askWords, capital, coachName, planMessage, shotWords, sportOf, who } from "./words";

// Only a player who films is sent the part that reads videos.
const FilmApp = lazy(() => import("../film/film-app").catch(() => ({ default: NotLoaded })));
// The body check brings the body tracker's code with it, so it too is only fetched when it's opened.
const SwingCheck = lazy(() => import("../swing/swing-check").then((m) => ({ default: m.SwingCheck })).catch(() => ({ default: NotLoaded })));

const ReportScreen = lazy(() => import("./report-page").then((m) => ({ default: m.ReportScreen })).catch(() => ({ default: NotLoaded })));
/** Everything this browser keeps in pictures for these players goes with them: the swings and the body checks. */
const dropKept = (gone: readonly Plan[]) => {
  const ids = gone.map((p) => p.id);
  void dropStills(ids);
  void dropBodies(ids);
};

/** The page has been replaced since this phone opened it, or the signal went. */
function NotLoaded() {
  return (
    <div className="mx-auto flex w-full max-w-[640px] flex-1 flex-col justify-center gap-5 px-(--ghost-gutter) py-16">
      <h1 className={cn(DISPLAY, "text-[clamp(36px,10vw,56px)] leading-[1.02]")}>That part didn&apos;t load.</h1>
      <p className="text-[16px] leading-relaxed text-(--soft)">Check you&apos;re online, then load the page again. Your counts are kept.</p>
      <Button onClick={() => window.location.reload()} className="h-14 self-start px-7!">
        Load it again
      </Button>
    </div>
  );
}

export function CoachApp({ at }: { /** The page this address is for. The static site says, so it can be drawn before the script has started. */ at?: PageId }) {
  const hash = useHash();
  const now = useNow();
  const [store, setStore] = usePlayers();
  const [mine, setMine] = useMine();
  const main = useRef<HTMLElement>(null);
  const read = useRef<string | null>(null); // the counts link already added, so its own save doesn't add it twice
  const route = useMemo(() => {
    const r = parseRoute(hash ?? "");
    return r.to === "home" && at && at !== "front" ? { to: "page" as const, page: at } : r;
  }, [hash, at]);
  const opened = useMemo(() => ("code" in route ? decode(route.code) : null), [route]);

  // The plan opened last, so the front page and the menu can go back to it before this phone has kept anything of it.
  const [seen, setSeen] = useState<Plan | null>(null);
  if (route.to === "plan" && opened && seen !== opened) setSeen(opened);
  if (route.to === "gone" && seen) setSeen(null); // they took themselves off this phone

  // A new screen starts at its top. The first one stays where it is, for someone who began reading before it woke up.
  const last = useRef<string | null>(null);
  useEffect(() => {
    if (hash === null) return;
    if (last.current !== null && last.current !== hash) window.scrollTo(0, 0);
    last.current = hash;
    main.current?.focus({ preventScroll: true });
  }, [hash]);

  // Each screen has its own name, for a screen reader, the phone's list of tabs and its history.
  const named = useRef<string | null>(null);
  useEffect(() => {
    const at = main.current;
    if (!at) return;
    const own = (named.current ??= document.title);
    const name = () => {
      const says = at.querySelector("h1")?.textContent?.trim().replace(/\.$/, "");
      const next = says && hash && hash !== "#" ? `${says} · ${BRAND}` : own;
      if (document.title !== next) document.title = next;
    };
    name();
    // Some screens wait for a picture or another part of the page, and a reply changes its heading as it goes.
    const watch = new MutationObserver(name);
    watch.observe(at, { childList: true, characterData: true, subtree: true });
    return () => watch.disconnect();
  }, [hash]);

  // A player's counts, added to that player, who is then shown. A player this phone doesn't have (a new phone, or a
  // cleared one) comes back whole, because the link holds everything.
  const add = useCallback(() => {
    if (route.to !== "counts" || !opened || read.current === route.code) return;
    read.current = route.code;
    const known = planOf(store, opened.id);
    const next = known ? merge(known, opened) : opened;
    setStore(takeIn(store, next));
    if (next.team) return swap(`/team/${next.team.id}/new/${next.id}`);
    swap(`/p/${next.id}/new/${known ? gained(known, next) : next.counts.length}`);
  }, [route, opened, store, setStore]);
  // Opened on the coach's own phone, that happens by itself. Anyone else in the chat it was sent to only sees the count.
  const kept = Boolean(opened && keepsFor(store, opened));
  useEffect(() => {
    if (route.to !== "counts") read.current = null;
    else if (kept) add();
  }, [route, kept, add]);

  // What the coach's players look like now, for the header.
  const waiting = store.plans.filter((p) => needsYou(stateOf(p, now))).length;
  const teams = teamsOf(store);
  const any = store.plans.length + teams.length > 0;
  const own = teams.length > 0 || store.plans.some((p) => !p.sample); // a coach who has started, not one looking round
  const due = waiting > 0 && route.to !== "home" && route.to !== "players"; // the list says it in its heading
  const loose = own ? { href: "#/players", label: "Players" } : { href: pageHref("front"), label: "Front page" }; // what a tool opened by itself goes back to
  const plan = "id" in route && route.id ? planOf(store, route.id) : undefined;

  const screen = () => {
    if (hash === null && !at) return null;
    if (route.to === "page") return page(route.page);
    if (route.to === "home" && !own) return page("front");
    if (route.to === "counts") return !opened ? <BadLink /> : kept ? null : <CountLink plan={opened} own={planOf(mine, opened.id)} removed={wasRemoved(store, opened)} onAdd={add} />;
    if (route.to === "plan") return opened ? <Practice key={hash} plan={opened} mine={mine} onMine={setMine} now={now} list={teams.some((t) => t.id === opened.team?.id) ? store : null} /> : <BadLink />;
    if (route.to === "film") return <Suspense><FilmApp onLeave={() => go(loose.href)} /></Suspense>;
    if (route.to === "swing" && !route.id) {
      return (
        <Suspense>
          <SwingCheck id={LOOSE} title="Compare two swings." back={loose}>
            <p className="max-w-[60ch] text-[16px] leading-relaxed text-pretty text-(--soft)">Open a video from before and one from after. Each hit is found by its sound and the body measured at the moment of the hit, on this phone.</p>
          </SwingCheck>
        </Suspense>
      );
    }
    if (route.to === "gone") return <Gone />;
    if (route.to === "result") return opened ? <ResultLink plan={opened} /> : <BadLink />;
    if (route.to === "join") {
      const join = (p: Plan) => {
        setMine(putPlan(mine, p));
        go(`plan=${encode({ ...p, counts: [] })}`); // this phone has the counts, and nothing says the coach has them yet
      };
      return isTeam(opened) ? <JoinScreen key={opened.id} team={opened} mine={mine} onJoin={join} onForget={(p) => forget(mine, setMine, p)} /> : <BadLink />;
    }
    if (route.to === "new-team") {
      const save = (t: Team) => {
        const real = { ...store, plans: store.plans.filter((p) => !p.sample) }; // as the first real player does
        dropKept(store.plans.filter((p) => p.sample));
        setStore({ ...putTeam(real, t), coach: t.coach || store.coach });
        if (route.id) go(`/team/${t.id}`);
        else swap(`/team/${t.id}`);
      };
      return <TeamForm key={hash} coach={store.coach} from={teams.find((t) => t.id === route.id)} onSave={save} />;
    }
    const team = route.to === "team" ? teams.find((t) => t.id === route.id) : undefined;
    if (team) {
      const drop = () => {
        dropKept(membersOf(store, team.id));
        setStore(dropTeam(store, team.id));
        go("/players");
      };
      return <TeamScreen key={team.id} team={team} store={store} now={now} from={route.to === "team" ? route.from : undefined} onDrop={drop} />;
    }
    if (route.to === "new") {
      const from = planOf(store, route.edit ?? route.from ?? "");
      const next = Boolean(from && route.from);
      return (
        <PlanForm
          key={hash}
          coach={store.coach}
          from={from}
          next={next}
          like={store.plans.filter((p) => !p.sample && !p.team).sort((a, b) => b.made - a.made)[0]}
          onSave={(p) => {
            // A new fix on the same shot takes over from the last one. On another shot, both keep going: the last one
            // still has its second check to come.
            const same = next && from && sameAim(from.aim, p.aim);
            const closed = same ? putPlan(store, { ...from, ended: true }) : store;
            // The last re-test is this fix's first count, so the swing that went with it is this one's before.
            if (same) void getStill(from.id, "after").then((s) => s && isLatest(s, retestsOf(from)) && putStill(p.id, "before", s));
            if (!p.sample) dropKept(store.plans.filter((o) => o.sample));
            setStore({ ...putPlan(closed, from && !next ? reworded(from, p, clock()) : p), coach: p.coach || store.coach });
            // Going back from here goes to where they came from, not to an empty form that would save this one twice.
            if (route.edit) go(`/p/${p.id}`);
            else swap(`/p/${p.id}`);
          }}
        />
      );
    }
    if (plan && route.to === "card") return <CardScreen key={plan.id} plan={plan} pick={route.pick} onPlan={(p) => setStore(putPlan(store, p))} />;
    if (plan && route.to === "swing") {
      const first = firstOf(plan), last = retestOf(plan);
      return (
        <Suspense>
          <SwingCheck
            key={plan.id}
            id={plan.id}
            hand={plan.hand}
            title={`${who(plan)}'s swing.`}
            back={{ href: `#/p/${plan.id}`, label: who(plan) }}
            counts={first && last ? { before: `${first.hit}/${first.of}`, after: `${last.hit}/${last.of}`, moved: ["up", "down"].includes(verdict(first, last)) } : null}
          >
            <p className="max-w-[60ch] text-[16px] leading-relaxed text-pretty text-(--soft)">Their video from before the fix, and one since. Each hit is found by its sound and the body measured at the moment of the hit, on this phone.</p>
          </SwingCheck>
        </Suspense>
      );
    }
    if (plan && route.to === "report") {
      return (
        <Suspense>
          <ReportScreen key={hash} plan={plan} now={now} at={route.at} onPlan={(p) => setStore(putPlan(store, p))} />
        </Suspense>
      );
    }
    if (plan && route.to === "reply") return <Reply key={plan.id} plan={plan} onPlan={(p) => setStore(putPlan(store, reworded(plan, p, clock())))} />;
    if (plan && route.to === "count") return <CoachCount key={hash} plan={plan} kind={route.kind} other={route.other} add={route.add} now={now} store={store} onStore={setStore} />;
    if (plan) {
      return (
        <PlayerScreen
          key={plan.id}
          plan={plan}
          store={store}
          now={now}
          news={route.to === "player" ? route.news : 0}
          onPlan={(p) => setStore(putPlan(store, p))}
          onDropCount={(c) => setStore(putPlan(store, dropCount(plan, c)))}
          onDrop={() => {
            const all = plansOf(store, plan);
            setStore(all.reduce<Store>((s, p) => dropPlan(s, p.id), store));
            dropKept(all);
            go(plan.team ? `/team/${plan.team.id}` : "/players");
          }}
        />
      );
    }
    if (!any) return page("coach");
    if (route.to === "record") return <Record store={store} now={now} />;
    return <Players store={store} now={now} onStore={setStore} onClearSamples={clearSamples} />;
  };
  const page = (id: PageId) => {
    if (id === "coach") return <Home onLookRound={own ? undefined : lookRound} bringBack={<BringBack store={store} onStore={setStore} />} />;
    return id === "play" ? <Play mine={mine} seen={seen} /> : id === "team" ? <Teams /> : <Front mine={mine} seen={seen} waiting={own ? waiting : null} />;
  };
  const clearSamples = () => {
    dropKept(store.plans.filter((p) => p.sample));
    setStore({ ...store, plans: store.plans.filter((p) => !p.sample) });
  };
  const lookRound = () => setStore({ ...EMPTY_STORE, coach: store.coach, plans: samplePlans(Date.now(), store.coach) });

  return (
    <div className="dark ghost-theme ghost-swing flex min-h-dvh flex-col">
      <Header players={any} waiting={waiting} due={due} mine={mine} seen={seen} />
      <NotKept className="mx-auto w-full max-w-[1240px] px-(--ghost-gutter)" />
      <main ref={main} tabIndex={-1} className="flex min-w-0 flex-1 flex-col outline-none">
        <Mended at={hash}>{screen()}</Mended>
      </main>
    </div>
  );
}

/** A player taken off this phone: every plan of theirs, and the balls marked in videos, which carry nobody's name. */
function forget(mine: Store, onMine: (s: Store) => void, p: Plan) {
  onMine(dropPlayer(mine, p));
  try {
    window.localStorage.removeItem(FILM_KEY);
  } catch {
    // Nothing is kept in a browser that won't let us look.
  }
}

/** A count on the coach's phone, and what comes after it. */
function CoachCount({ plan, kind, other, add = false, now, store, onStore }: { plan: Plan; kind: Kind; other: boolean; /** Another set of the count before it. */ add?: boolean; now: number; store: Store; onStore: (s: Store) => void }) {
  const link = useLink();
  const here = `/p/${plan.id}`;
  const leave = useCallback(() => go(here), [here]);
  const compare = plan.other && kind !== "practice" && !other && !add;
  // There is one first count. Coming back to its address, with the phone's own back button, doesn't start another, and
  // the address of an added set starts none once it isn't the day for one.
  const [before] = useState(() => (kind === "first" && !add ? plan.counts.find((c) => c.kind === "first" && !c.other === !other) : undefined));
  const [shut] = useState(() => add && adding(plan, now) !== kind);
  if (before) return <AlreadyCounted plan={plan} count={before} />;
  if (shut) return <NoMoreSets plan={plan} />;
  const early = wantsSecond(plan); // the fix waits for the second set
  return (
    <CountScreen
      id={plan.id}
      kind={kind}
      other={other}
      add={add}
      store={store}
      onStore={onStore}
      onLeave={leave}
      after={() => (
        <>
          {compare && (
            <LinkButton href={`#${here}/count/${kind}/other`} className="h-14">
              Now {TEST_BALLS} {plan.other}
            </LinkButton>
          )}
          {!compare && early && <p className="text-[15.5px] leading-relaxed text-pretty text-(--soft)">The second set is for another day. Hold the fix back until it&apos;s in.</p>}
          {!compare && !early && kind === "first" && <SendBox text={planMessage(plan, link("plan", encode(plan)))} label={`Send ${who(plan)} the plan`} />}
          {!compare && kind === "retest" && (
            <LinkButton href={`#${here}/report`} className="h-14">
              Write the lesson report
            </LinkButton>
          )}
          {!compare && !early && kind === "first" && (
            <LinkButton variant="outline" href={`#${here}/report`} className="h-14">
              Write the lesson report
            </LinkButton>
          )}
          <LinkButton variant={early && !compare ? "default" : "outline"} href={`#${here}`} className={cn((kind === "practice" || early) && "h-14")}>
            Back to {who(plan)}
          </LinkButton>
        </>
      )}
    />
  );
}

function AlreadyCounted({ plan, count }: { plan: Plan; count: Count }) {
  return (
    <div className="mx-auto flex w-full max-w-[640px] flex-1 flex-col justify-center gap-5 px-(--ghost-gutter) py-16">
      <h1 className={cn(DISPLAY, "text-[clamp(36px,10vw,56px)] leading-[1.02]")}>That count is in.</h1>
      <p className="text-[16px] leading-relaxed text-(--soft)">
        {capital(count.other ? plan.other : shotWords(plan))}, {count.hit} out of {count.of}. To count it again, take this one off {who(plan)}&apos;s page first.
      </p>
      <LinkButton href={`#/p/${plan.id}`} className="h-14 self-start px-7!">
        Back to {who(plan)}
      </LinkButton>
    </div>
  );
}

/** The address of an added set that was counted already, or isn't wanted any more. */
function NoMoreSets({ plan }: { plan: Plan }) {
  return (
    <div className="mx-auto flex w-full max-w-[640px] flex-1 flex-col justify-center gap-5 px-(--ghost-gutter) py-16">
      <h1 className={cn(DISPLAY, "text-[clamp(36px,10vw,56px)] leading-[1.02]")}>No more sets today.</h1>
      <p className="text-[16px] leading-relaxed text-(--soft)">Each set has a day of its own, so that one good or bad day doesn&apos;t decide it. {who(plan)}&apos;s page says what comes next.</p>
      <LinkButton href={`#/p/${plan.id}`} className="h-14 self-start px-7!">
        Back to {who(plan)}
      </LinkButton>
    </div>
  );
}

/** A player's side of a plan link: their own copy, with the counts they have made on this phone. On their own, that is
 *  the first count and the re-test too, with the shot that isn't coached after each. */
function Practice({ plan, mine, onMine, now, list }: { plan: Plan; mine: Store; onMine: (s: Store) => void; now: number; /** The team's list, when this phone is its captain's too. */ list: Store | null }) {
  const [counting, setCounting] = useState<{ kind: Kind; other: boolean; /** Another set of the count before it. */ add?: boolean; made?: Made } | null>(null);
  const [filming, setFilming] = useState<Kind | null>(null);
  const link = useLink();
  const kept = planOf(mine, plan.id);
  // The link has the coach's latest words; this phone has the latest counts.
  const all = kept ? refresh(kept, plan) : plan;
  const here = kept ? putPlan(mine, all) : putPlan(mine, plan);
  const leave = useCallback(() => setCounting(null), []);
  const adds = (kind: Kind) => adding(all, now) === kind;
  // A step the coach has just set is kept as soon as its link is opened, because the player may come back by an older one.
  const news = Boolean(kept && plan.practice && plan.practice.at > (kept.practice?.at ?? 0));
  useEffect(() => {
    if (news) onMine(here);
  }, [news, here, onMine]);
  if (filming) {
    const use = (marks: string) => {
      const add = adds(filming);
      setFilming(null);
      if (add && marks.length < TEST_BALLS) { // an added set needs all its balls, so the rest are tapped in
        onMine(keepOpen(here, { id: plan.id, kind: filming, add, marks }));
        return setCounting({ kind: filming, other: false, add });
      }
      const count = countOf(marks, filming, false, practiceNow(all)?.step, add);
      onMine(keepOpen(putPlan(here, addCount(all, count)), { id: plan.id, kind: filming, ...(add ? { add } : {}), marks: "" }));
      setCounting({ kind: filming, other: false, add, made: { marks, count } });
    };
    return (
      <Suspense>
        <FilmApp shot={{ words: shotWords(plan), sport: sportOf(plan), ...(plan.aim.on === "court" ? { court: { aim: plan.aim, hand: plan.hand } } : {}) }} question={askWords(plan)} goal={ballsFor(filming)} most={TEST_BALLS} onUse={use} onLeave={() => setFilming(null)} />
      </Suspense>
    );
  }
  if (counting) {
    const { kind, other, add = false, made } = counting;
    const message = (_: Count, s: Store) => {
      const p = planOf(s, plan.id) ?? all;
      const last = lastOf(p);
      const then = kind === "practice" && last ? nextUp({ ...p, counts: p.counts.filter((c) => c !== last) }, p) : null;
      if (plan.other && kind !== "practice" && !other && !add) {
        return (
          <Button onClick={() => setCounting({ kind, other: true })} className="h-14">
            Now {TEST_BALLS} {plan.other}
          </Button>
        );
      }
      return last ? (
        <>
          {list ? <OntoTheList plan={p} /> : <SendBox text={countMessage(p, last, link("counts", encode(p)))} label={`Send it to ${coachName(plan)}`} />}
          {plan.team && !list && <WhereToSend coach={coachName(plan)} />}
          {then && <p className="text-[15px] leading-relaxed text-pretty text-(--soft)">{then}</p>}
          {wantsSecond(p) && <p className="text-[15px] leading-relaxed text-pretty text-(--soft)">Next, another {TEST_BALLS} on a different day. Open your page again then.</p>}
          {kind !== "practice" && !add && filmsToo(plan) && <p className="text-[14px] leading-relaxed text-(--soft)">Then send your video in the same chat.</p>}
        </>
      ) : null;
    };
    return <CountScreen key={String(other)} id={plan.id} kind={kind} other={other} add={add} store={here} onStore={onMine} onLeave={leave} after={message} made={made} />;
  }
  const drop = () => {
    forget(mine, onMine, all);
    swap("/gone"); // their name is in the address too
  };
  return <PlayerLink plan={all} captain={Boolean(list)} sent={Math.max(plan.counts.length, (list && planOf(list, plan.id)?.counts.length) ?? 0)} tapped={(kind) => tapped(mine, plan.id, kind, adds(kind))} now={now} onStart={(kind) => setCounting({ kind, other: false, add: adds(kind) })} onFilm={setFilming} onForget={kept && drop} />;
}
