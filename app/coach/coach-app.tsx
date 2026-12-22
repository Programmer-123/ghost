"use client";

// The coach page's frame: which screen the address asks for, and what happens to the plans when a link is opened or a
// count comes in. Two people use it, each on their own phone. The coach's players live in one store and a player's
// own copy in another, so opening a plan link never fills a player's phone with the coach's side of the page.

import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { forgetTeam, nowOf, putSession, type Book } from "./book";
import { Front } from "../front/front";
import { MyShot } from "../front/my-shot";
import { pageHref, type PageId } from "../front/pages";
import { Play } from "../front/play";
import { Teams } from "../front/teams";
import { AddScreen } from "../install/add";
import { AppHome, FromIcon } from "../install/app-home";
import { iconCode, liveOf } from "../install/carry";
import { NoSignal } from "../install/no-signal";
import { useApple, useInside, useSignal } from "../install/phone";
import { BRAND } from "./brand";
import { Reach } from "./by";
import { CountLink } from "./count-link";
import { Home } from "./home";
import { Mended } from "./mended";
import { Back, Header } from "./menu";
import { JoinScreen } from "./join";
import { ListBack } from "./list-back";
import { bringList, decodeList, dropReminded, offers, teamRemoved } from "./list-link";
import { CountScreen, type Made } from "./count";
import { DISPLAY, LinkButton, SendBox } from "./bits";
import { ScanBack } from "./code";
import { playerReminder } from "./calendar";
import { BringBack } from "./keep-copy";
import { movePictures } from "./move-pictures";
import { NotKept } from "./not-kept";
import { PlanForm } from "./plan-form";
import { PlayerLink, BadLink, Gone, OntoTheList, WhereToSend } from "./player-link";
import { PlayerScreen } from "./player";
import { Players } from "./players";
import { Record } from "./record-page";
import { Remember, useReminders } from "./remember";
import { Reply } from "./reply";
import { CardScreen, ResultLink } from "./result";
import { EMPTY_STORE, TEST_BALLS, addCount, firstOf, filmsToo, keepOpen, keepsFor, retestOf, ballsFor, clock, coached, countOf, decode, dropCount, dropPlan, dropTeam, encode, isTeam, lastOf, membersOf, needsYou, parseRoute, planOf, plansOf, putPlan, putTeam, refresh, retestsOf, sameAim, sameWords, stateOf, tapped, teamsOf, verdict, dropPlayer, FILM_KEY, nameFrom, signed, unsigned, EARS_KEY, putBack, type Count, type Kind, type Plan, type Store, type Team } from "./plan";
import { practiceNow, reworded } from "./practice";
import { countMessage, nextUp } from "./practice-words";
import { samplePlans } from "./sample";
import { isLive, onShot, seat, sessionOf } from "./session";
import { SessionScreen } from "./session-screen";
import { TeamScreen } from "./team";
import { TeamForm } from "./team-form";
import { decodeSetup } from "../live/setup";
import { dropStills, getStill, isLatest, putStill } from "./stills";
import { decodeDrill } from "../ghosting/drill";
import { LOOSE, dropBodies } from "../swing/store";
import { useKeeping } from "../keep/client";
import { KEEPING } from "../keep/on";
import { arrive, here as hereAs, takenOff } from "./twins";
import { useBook, useFresh } from "./use-book";
import { noteJoined } from "./use-joined";
import { go, swap, useHash, useLink, useMine, useNow, usePlayers } from "./use-page";
import { VERDICT_WORDS, askWords, capital, coachName, outcome, planMessage, shotWords, sportOf, who } from "./words";

// Only a player who films is sent the part that reads videos.
const FilmApp = lazy(() => import("../film/film-app").catch(() => ({ default: NotLoaded })));
const GhostingApp = lazy(() => import("../ghosting/ghosting-app").then((m) => ({ default: m.GhostingApp })).catch(() => ({ default: NotLoaded })));
// The body check brings the body tracker's code with it, so it too is only fetched when it's opened.
const SwingCheck = lazy(() => import("../swing/swing-check").then((m) => ({ default: m.SwingCheck })).catch(() => ({ default: NotLoaded })));
const ShotsApp = lazy(() => import("../shots/shots-app").then((m) => ({ default: m.ShotsApp })).catch(() => ({ default: NotLoaded })));
const LiveApp = lazy(() => import("../live/live-app").then((m) => ({ default: m.LiveApp })).catch(() => ({ default: NotLoaded })));
const Filming = lazy(() => import("../filming/filming").then((m) => ({ default: m.Filming })).catch(() => ({ default: NotLoaded })));
const ReportScreen = lazy(() => import("./report-page").then((m) => ({ default: m.ReportScreen })).catch(() => ({ default: NotLoaded })));
const DetailsScreen = lazy(() => import("./details-page").then((m) => ({ default: m.DetailsScreen })).catch(() => ({ default: NotLoaded })));
/** How the body check knows when to measure, and when not to trust it. */
const FOUND = "It listens for each hit and measures the body at that moment, on this phone. A loud hall, somebody hitting on the next court or a very soft shot can fool it, so film somewhere quiet with one player hitting.";

// Signing in and saving to the coach's other devices, where the site has somewhere to save to. Written out in full, not
// with KEEPING, or the build that has none would still carry the whole of it.
const Account = lazy(() => (process.env.COACH_KEEP === "on" ? import("../keep/account").then((m) => ({ default: m.Account })) : Promise.reject(new Error("switched off"))).catch(() => ({ default: NotLoaded })));
const OpenKey = lazy(() => (process.env.COACH_KEEP === "on" ? import("../keep/account").then((m) => ({ default: m.OpenKey })) : Promise.reject(new Error("switched off"))).catch(() => ({ default: NotLoaded })));

/** Everything this browser keeps in pictures for these players goes with them: the swings and the body checks. */
const dropKept = (gone: readonly Plan[]) => {
  const ids = gone.map((p) => p.id);
  void dropStills(ids);
  void dropBodies(ids);
};

/** The page has been replaced since this phone opened it, or the signal went. With no signal and no copy of the site kept
 *  on the phone (site/offline), loading it again would swap this page for the browser's own error, so it goes back instead. */
function NotLoaded() {
  const signal = useSignal();
  const stuck = !signal && !navigator.serviceWorker?.controller;
  const back = () => (window.history.length > 1 ? window.history.back() : go(""));
  return (
    <div className="mx-auto flex w-full max-w-[640px] flex-1 flex-col justify-center gap-5 px-(--ghost-gutter) py-16">
      <h1 className={cn(DISPLAY, "text-[clamp(36px,10vw,56px)] leading-[1.02]")}>That part didn&apos;t load.</h1>
      <p className="text-[16px] leading-relaxed text-(--soft)">{stuck ? "You have no signal, and this phone hasn't got it yet. Your counts are kept. Go back, and open it again when you have signal." : "Check you're online, then load the page again. Your counts are kept."}</p>
      <Button onClick={() => (stuck ? back() : window.location.reload())} className="h-14 self-start px-7!">
        {stuck ? "Go back" : "Load it again"}
      </Button>
    </div>
  );
}

export function CoachApp({ at }: { /** The page this address is for. The static site says, so it can be drawn before the script has started. */ at?: PageId }) {
  const hash = useHash();
  const now = useNow();
  const [store, keep] = usePlayers();
  const setStore = useCallback((to: Store | ((was: Store) => Store)) => keep((was) => unsigned(typeof to === "function" ? to(was) : to)), [keep]);
  const [mine, setMine] = useMine();
  const [inside, apple] = [useInside(), useApple()];
  const [book, setBook] = useBook();
  const [reminders, setReminders] = useReminders();
  useFresh();
  const main = useRef<HTMLElement>(null);
  const read = useRef<string | null>(null); // the counts link already added, so its own save doesn't add it twice
  const route = useMemo(() => {
    const r = parseRoute(hash ?? "");
    return r.to === "home" && at && at !== "front" ? { to: "page" as const, page: at } : r;
  }, [hash, at]);
  const opened = useMemo(() => ("code" in route && route.to !== "ghosting" ? decode(route.code) : null), [route]);

  /** The coach's side of the page, and not a player's or a parent's. Practice tools are anybody's, so there it depends on whose phone it is. */
  const own = teamsOf(store).length > 0 || store.plans.some((p) => !p.sample); // a coach who has started, not one looking round
  const players = ["plan", "result", "join", "film", "gone", "my-shot"].includes(route.to) || (route.to === "page" && route.page === "play");
  const anybodys = ["ghosting", "live", "shots", "app"].includes(route.to) || (route.to === "home" && inside && liveOf(mine).length > 0);
  const coachs = hash !== null && !players && (own || !anybodys);
  useKeeping(coachs);

  // The plan opened last, so the front page and the menu can go back to it before this phone has kept anything of it.
  const [seen, setSeen] = useState<Plan | null>(null);
  if (route.to === "plan" && opened && seen !== opened) setSeen(opened);
  if (route.to === "gone" && seen) setSeen(null); // they took themselves off this phone

  // A new screen starts at its top. The first one stays where it is, for someone who began reading before it woke up.
  const last = useRef<string | null>(null);
  useEffect(() => {
    if (hash === null) return;
    if (last.current !== null && last.current !== hash) window.scrollTo({ top: 0, behavior: "instant" }); // the stylesheet's smooth scroll stops halfway when the screen changes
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
    const got = arrive(store, book, coached(opened, store.coach)); // somebody who set their own shot has a coach now
    const { plan: next } = got;
    if (next.team && got.steps.length) noteJoined(next.team.id, false, got.steps);
    setStore(got.store);
    if (!next.team) {
      setBook(got.book);
      return swap(`/p/${next.id}/new/${got.news}`);
    }
    // While the team is counting, whoever sends a count for its shot is part of it, and the captain goes back to the courts.
    const team = next.team.id;
    const here = seat(got.store, teamsOf(got.store).find((t) => t.id === team), sessionOf(got.book, team), next, now);
    setBook(here ? putSession(got.book, here) : got.book);
    swap(here ? `/team/${team}/session/at/${next.id}` : `/team/${team}/new/${next.id}`);
  }, [route, opened, store, setStore, book, setBook, now]);
  // Opened on the coach's own phone, that happens by itself. Anyone else in the chat it was sent to only sees the count.
  const removed = Boolean(opened && takenOff(store, book, opened));
  const kept = Boolean(opened && !removed && keepsFor(store, hereAs(store, book, opened)));
  useEffect(() => {
    if (route.to !== "counts") read.current = null;
    else if (kept) add();
  }, [route, kept, add]);

  // The reminder in a captain's calendar. A phone that still has everything in it goes straight to the team.
  const list = useMemo(() => (route.to === "list" ? decodeList(route.code) : null), [route]);
  const back = list ? offers(store, book, list) : [];
  const nobody = list !== null && back.length === 0;
  useEffect(() => {
    if (list && nobody) swap(`/team/${list.team.id}`);
  }, [list, nobody]);

  // What the coach's players look like now, for the header.
  const waiting = store.plans.filter((p) => needsYou(stateOf(p, now))).length;
  // Whatever is sent has the coach's details on it. The same plan for as long as nothing has changed, because a picture is
  // drawn again when its plan is another one.
  const teams = useMemo(() => teamsOf(store).map((t) => signed(store, t)), [store]);
  const id = "id" in route ? route.id : undefined;
  const plan = useMemo(() => {
    const p = id ? (planOf(store, id) ?? planOf(store, nowOf(book, id))) : undefined; // one that was joined into another opens that one
    return p && signed(store, p);
  }, [store, book, id]);
  const any = store.plans.length + teams.length > 0;
  const due = waiting > 0 && route.to !== "home" && route.to !== "players"; // the list says it in its heading
  const loose = own ? { href: "#/players", label: "Players" } : inside ? { href: "#", label: "Home" } : { href: pageHref("front"), label: "Front page" }; // what a tool opened by itself goes back to
  const saveBoth = (s: Store, b: Book) => {
    setStore(s);
    setBook(b);
  };

  /** A tool opened by itself, under its way back. The ones with steps of their own put it on the first. */
  const tool = (children: ReactNode) => (
    <>
      <div className="mx-auto w-full max-w-[1240px] px-(--ghost-gutter) pt-2">
        <Back href={loose.href}>{loose.label}</Back>
      </div>
      {children}
    </>
  );

  const screen = () => {
    if (hash === null && !at) return null;
    if (route.to === "page") return page(route.page);
    if (route.to === "app") return route.icon && inside ? <FromIcon icon={route.icon} mine={mine} onMine={setMine} /> : tool(<AddScreen icon={route.icon} store={store} mine={mine} own={own} onStore={setStore} />);
    // From the Home Screen the plain address is somebody's own page, not the one for a stranger.
    if (route.to === "home" && !own) return inside && (apple || liveOf(mine).length > 0) ? <AppHome store={store} mine={mine} onStore={setStore} /> : page("front");
    if (route.to === "counts") return !opened ? <BadLink /> : kept ? null : <CountLink plan={opened} own={planOf(mine, opened.id)} removed={removed} onAdd={add} />;
    if (route.to === "plan") return opened ? <Practice key={hash} plan={opened} mine={mine} onMine={setMine} now={now} list={teams.some((t) => t.id === opened.team?.id) ? store : null} /> : <BadLink />;
    if (route.to === "list") {
      if (!list) return <BadLink />;
      const open = () => swap(`/team/${list.team.id}`);
      return nobody ? null : (
        <ListBack
          key={hash}
          list={list}
          offers={back}
          here={teams.some((t) => t.id === list.team.id)}
          removed={teamRemoved(store, list)}
          onBring={(picked) => {
            const got = bringList(store, book, list, picked);
            for (const [gone, next] of got.joined) void movePictures(gone, next);
            saveBoth(got.store, got.book);
            open();
          }}
          onOpen={open}
        />
      );
    }
    if (KEEPING && route.to === "account") return <Suspense><Account store={store} now={now} /></Suspense>;
    if (KEEPING && (route.to === "key" || route.to === "add")) return <Suspense><OpenKey key={hash} what={route.to} code={route.secret} store={store} /></Suspense>;
    if (route.to === "ghosting") {
      const drill = route.code === undefined ? undefined : decodeDrill(route.code);
      if (drill === null) return <BadLink />;
      const app = <Suspense><GhostingApp key={hash} linked={drill} /></Suspense>;
      return drill ? app : tool(app); // somebody sent a drill has nowhere it came from
    }
    if (route.to === "film") return <Suspense><FilmApp onLeave={() => go(loose.href)} /></Suspense>;
    if (route.to === "my-shot") {
      const start = (p: Plan) => {
        setMine(putPlan(mine, p));
        go(`plan=${encode(p)}`);
      };
      return tool(<MyShot onStart={start} />);
    }
    if (route.to === "shots") return <Suspense><ShotsApp back={loose} /></Suspense>;
    if (route.to === "live") {
      const setup = route.setup !== undefined ? decodeSetup(route.setup) : undefined;
      return setup === null ? <BadLink /> : <Suspense><LiveApp key={hash} linked={setup} back={loose} /></Suspense>;
    }
    if (route.to === "filming") return <Suspense><Filming key={route.about} about={route.about} onLeave={() => (window.history.length > 1 ? window.history.back() : go(loose.href))} /></Suspense>;
    if (route.to === "swing" && !route.id) {
      return (
        <Suspense>
          <SwingCheck id={LOOSE} title="Compare two swings." back={loose}>
            <p className="max-w-[60ch] text-[16px] leading-relaxed text-pretty text-(--soft)">Open a video from before and one from after. {FOUND}</p>
          </SwingCheck>
        </Suspense>
      );
    }
    if (route.to === "gone") return <Gone shot={route.shot} />;
    if (route.to === "result") return opened ? <ResultLink plan={opened} /> : <BadLink />;
    if (route.to === "join") {
      const join = (p: Plan) => {
        setMine(putPlan(mine, p));
        go(`plan=${encode({ ...p, counts: [] })}`); // this phone has the counts, and nothing says the coach has them yet
      };
      if (!isTeam(opened)) return <BadLink />;
      const runs = teams.some((t) => t.id === opened.id);
      const run = () => {
        // Set up again by the captain themselves, so nothing says it was removed. Its players still were.
        if (!runs) setStore(putTeam(putBack({ ...store, plans: store.plans.filter((p) => !p.sample) }, [opened.id]), opened));
        go(`/team/${opened.id}`);
      };
      return <JoinScreen key={opened.id} team={opened} mine={mine} onJoin={join} onForget={(p) => forget(mine, setMine, p)} runs={runs} onRun={run} />;
    }
    if (route.to === "details") {
      return (
        <Suspense>
          <DetailsScreen store={store} back={route.back ?? "/players"} onStore={setStore} />
        </Suspense>
      );
    }
    if (route.to === "new-team") {
      const from = teams.find((t) => t.id === route.id);
      const save = (t: Team) => {
        const real = { ...store, plans: store.plans.filter((p) => !p.sample) }; // as the first real player does
        dropKept(store.plans.filter((p) => p.sample));
        const next = nameFrom(putTeam(real, t), t.coach, from?.coach || store.coach);
        // Changed while they're on court: everyone still there counts the new shot.
        const session = sessionOf(book, t.id);
        const on = isLive(session, now) ? onShot(next, t, session) : null;
        setStore(on?.store ?? next);
        if (on) setBook(putSession(book, on.session));
        if (route.id) go(`/team/${t.id}`);
        else swap(`/team/${t.id}`);
      };
      return <TeamForm key={hash} coach={store.coach} from={from} onSave={save} />;
    }
    const team = route.to === "team" || route.to === "session" ? teams.find((t) => t.id === route.id) : undefined;
    if (team && route.to === "session") return <SessionScreen route={route} team={team} store={store} book={book} now={now} onSave={saveBoth} />;
    if (team) {
      const drop = () => {
        dropKept(membersOf(store, team.id));
        setStore(dropTeam(store, team.id));
        setBook(forgetTeam(book, team.id));
        setReminders(dropReminded(reminders, team.id));
        go("/players");
      };
      return <TeamScreen key={team.id} team={team} store={store} now={now} from={route.to === "team" ? route.from : undefined} onDrop={drop} book={book} onSave={saveBoth} />;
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
          plans={store.plans}
          onSave={(p) => {
            // A new fix on the same shot takes over from the last one. On another shot, both keep going: the last one
            // still has its second check to come.
            const same = next && from && sameAim(from.aim, p.aim);
            const closed = same ? putPlan(store, { ...from, ended: true }) : store;
            // The last re-test is this fix's first count, so the swing that went with it is this one's before.
            if (same) void getStill(from.id, "after").then((s) => s && isLatest(s, retestsOf(from)) && putStill(p.id, "before", s));
            if (!p.sample) dropKept(store.plans.filter((o) => o.sample));
            setStore(nameFrom(putPlan(closed, from && !next ? reworded(from, p, clock()) : p), p.coach, from?.coach || store.coach));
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
            counts={first && last ? { before: `${first.hit}/${first.of}`, after: `${last.hit}/${last.of}`, moved: ["up", "down"].includes(verdict(first, last)), at: last.at } : null}
          >
            <p className="max-w-[60ch] text-[16px] leading-relaxed text-pretty text-(--soft)">Their video from before the fix, and one since. {FOUND}</p>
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
    if (plan && route.to === "reply") return <Reply key={plan.id} plan={plan} plans={store.plans} onPlan={(p) => setStore(putPlan(store, reworded(plan, p, clock())))} />;
    if (plan && route.to === "count") return <CoachCount key={hash} plan={plan} kind={route.kind} other={route.other} store={store} onStore={setStore} />;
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
    if (id === "coach") return <Home onLookRound={own ? undefined : lookRound} bringBack={<><BringBack store={store} onStore={setStore} />{store.by && <a href="#/details" className="ghost-inlineLink self-start">Your details</a>}</>} />;
    return id === "play" ? <Play mine={mine} seen={seen} /> : id === "team" ? <Teams /> : <Front mine={mine} seen={seen} waiting={own ? waiting : null} />;
  };
  const clearSamples = () => {
    dropKept(store.plans.filter((p) => p.sample));
    setStore({ ...store, plans: store.plans.filter((p) => !p.sample) });
  };
  const lookRound = () => setStore({ ...EMPTY_STORE, coach: store.coach, by: store.by, was: store.was, plans: samplePlans(Date.now(), store.coach) });

  return (
    <div className="dark ghost-theme ghost-swing flex min-h-dvh flex-col">
      <Header players={any} waiting={waiting} due={due} mine={mine} seen={seen} account={coachs} inside={inside} />
      <NoSignal className="mx-auto w-full max-w-[1240px] px-(--ghost-gutter)" />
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
    for (const key of [FILM_KEY, EARS_KEY]) window.localStorage.removeItem(key);
  } catch {
    // Nothing is kept in a browser that won't let us look.
  }
}

/** A count on the coach's phone, and what comes after it. */
function CoachCount({ plan, kind, other, store, onStore }: { plan: Plan; kind: Kind; other: boolean; store: Store; onStore: (s: Store) => void }) {
  const link = useLink();
  const here = `/p/${plan.id}`;
  const leave = useCallback(() => go(here), [here]);
  const compare = plan.other && kind !== "practice" && !other;
  // There is one first count. Coming back to its address, with the phone's own back button, doesn't start another.
  const [before] = useState(() => (kind === "first" ? plan.counts.find((c) => c.kind === "first" && !c.other === !other) : undefined));
  if (before) return <AlreadyCounted plan={plan} count={before} />;
  return (
    <CountScreen
      id={plan.id}
      kind={kind}
      other={other}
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
          {!compare && kind === "first" && <SendBox text={planMessage(plan, link("plan", encode(plan)))} label={`Send ${who(plan)} the plan`} />}
          {!compare && kind === "retest" && (
            <LinkButton href={`#${here}/report`} className="h-14">
              Write the lesson report
            </LinkButton>
          )}
          {!compare && kind === "first" && (
            <LinkButton variant="outline" href={`#${here}/report`} className="h-14">
              Write the lesson report
            </LinkButton>
          )}
          <LinkButton variant="outline" href={`#${here}`} className={cn(kind === "practice" && "h-14")}>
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

/** A player's side of a plan link: their own copy, with the counts they have made on this phone. On their own, that is
 *  the first count and the re-test too, with the shot that isn't coached after each. */
function Practice({ plan, mine, onMine, now, list }: { plan: Plan; mine: Store; onMine: (s: Store) => void; now: number; /** The team's list, when this phone is its captain's too. */ list: Store | null }) {
  const [counting, setCounting] = useState<{ kind: Kind; other: boolean; made?: Made } | null>(null);
  const [filming, setFilming] = useState<Kind | null>(null);
  const link = useLink();
  const kept = planOf(mine, plan.id);
  // The link has the coach's latest words; this phone has the latest counts.
  const all = kept ? refresh(kept, plan) : plan;
  const here = kept ? putPlan(mine, all) : putPlan(mine, plan);
  const leave = useCallback(() => setCounting(null), []);
  // What the coach has just said is kept as soon as its link is opened, because the player may come back another way.
  const news = kept !== undefined && !sameWords(kept, all);
  useEffect(() => {
    if (news) onMine(here);
  }, [news, here, onMine]);
  if (filming) {
    const use = (marks: string) => {
      const count = countOf(marks, filming, false, practiceNow(all)?.step);
      onMine(keepOpen(putPlan(here, addCount(all, count)), { id: plan.id, kind: filming, marks: "" }));
      setFilming(null);
      setCounting({ kind: filming, other: false, made: { marks, count } });
    };
    return (
      <Suspense>
        <FilmApp shot={{ words: shotWords(all), sport: sportOf(all), ...(all.aim.on === "court" ? { court: { aim: all.aim, hand: all.hand } } : {}) }} question={askWords(all)} goal={ballsFor(filming)} most={TEST_BALLS} onUse={use} onLeave={() => setFilming(null)} />
      </Suspense>
    );
  }
  if (counting) {
    const { kind, other, made } = counting;
    const message = (_: Count, s: Store) => {
      const p = planOf(s, plan.id) ?? all;
      const last = lastOf(p);
      const due = kind === "practice" ? null : playerReminder(p, link("plan", encode(p)));
      const then = kind === "practice" && last ? nextUp({ ...p, counts: p.counts.filter((c) => c !== last) }, p) : null;
      if (all.other && kind !== "practice" && !other) {
        return (
          <Button onClick={() => setCounting({ kind, other: true })} className="h-14">
            Now {TEST_BALLS} {all.other}
          </Button>
        );
      }
      if (all.solo) {
        const o = kind === "retest" ? outcome(p) : null;
        return (
          <>
            {o && <p className="text-[17px] leading-relaxed text-pretty">{VERDICT_WORDS[o.means]}</p>}
            <Button onClick={leave} className="h-14">
              Done
            </Button>
          </>
        );
      }
      return last ? (
        <>
          {list ? <OntoTheList plan={p} /> : <SendBox text={countMessage(p, last, link("counts", encode(p)))} label={`Send it to ${coachName(all)}`} to={p.by?.phone} />}
          {all.team && !list && !p.by?.phone && <WhereToSend coach={coachName(all)} />}
          {!list && <ScanBack plan={p} />}
          {due && <Remember reminder={due} said={`Count ${TEST_BALLS} again on`} className="border-t pt-5" />}
          {then && <p className="text-[15px] leading-relaxed text-pretty text-(--soft)">{then}</p>}
          {kind !== "practice" && filmsToo(all) && <p className="text-[14px] leading-relaxed text-(--soft)">Then send your video in the same chat.</p>}
          {!list && <Reach plan={p} only="book" />}
        </>
      ) : null;
    };
    return <CountScreen key={String(other)} id={plan.id} kind={kind} other={other} store={here} onStore={onMine} onLeave={leave} after={message} made={made} />;
  }
  const drop = () => {
    forget(mine, onMine, all);
    swap(all.solo ? "/gone/shot" : "/gone"); // their name is in the address too
  };
  return <PlayerLink plan={all} captain={Boolean(list)} sent={Math.max(plan.counts.length, (list && planOf(list, plan.id)?.counts.length) ?? 0)} tapped={(kind) => tapped(mine, plan.id, kind)} now={now} onStart={(kind) => setCounting({ kind, other: false })} onFilm={setFilming} onForget={kept && drop} icon={iconCode(mine, all)} />;
}
