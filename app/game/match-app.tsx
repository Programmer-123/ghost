"use client";

// A match somebody taps in, from the empty form to the last point: which of its screens the address asks for, and what a
// link does on each phone it's opened on. Every tap is kept on this phone as it's made (store.ts), so a phone that locks
// or rings half way through a game opens again on the same question.

import { useCallback, useEffect, useState } from "react";
import { BadLink } from "../coach/player-link";
import { nameFrom, unsigned, type Route, type Store } from "../coach/plan";
import { go, swap, usePlayers } from "../coach/use-page";
import { storedHook } from "../ghost/target/on-court";
import { decodeMatch, dropMatch, isBlank, putMatch, type Match } from "./match";
import { Court } from "./match-court";
import { MatchPage, NotHere, Waiting, gameHref, homeOf, type Out } from "./match-page";
import { PointsOver, PutRight } from "./match-points";
import { AskedToTap, NewMatch } from "./match-setup";
import { STEP_KEY, parseStep, putRight, takeOut, type Tapping } from "./match-tap";
import { coaches, goesIn, isTheirs } from "./match-words";
import { useMatches } from "./store";

const useStep = storedHook(STEP_KEY, parseStep);
type Props = { route: Extract<Route, { to: "new-match" | "match" | "match-link" }>; /** The coach's players, for their names and details. Empty on anyone else's phone. */ store: Store; back: Out };

export function MatchApp({ route, store, back }: Props) {
  if (route.to === "match") return <OneMatch id={route.id} store={store} back={back} />;
  if (route.to === "match-link") return <FromLink code={route.code} store={store} back={back} />;
  return <Begin name={route.name} store={store} back={back} />;
}

function Begin({ name, store, back }: { name: string; store: Store; back: Out }) {
  const [all, setAll] = useMatches();
  const [, setPlayers] = usePlayers();
  const start = (m: Match) => {
    setAll(putMatch(all, m));
    swap(`/match/${m.id}`);
  };
  return (
    <NewMatch
      name={name}
      store={store}
      like={all.list.find((m) => !m.sample)?.format}
      back={back}
      onStart={start}
      onAsk={(m) => {
        // Said once, for this match and every link after it. It's how the match is known as theirs when it comes back.
        if (m.coach && !isTheirs(store, m)) setPlayers(unsigned(nameFrom(store, m.coach, "")));
        start(m);
      }}
    />
  );
}

/** Left longer than this and nobody is still at the court, so it opens on the score and not on the next point. */
const STILL_ON_MS = 12 * 3_600_000;

function OneMatch({ id, store, back }: { id: string; store: Store; back: Out }) {
  const [all, setAll] = useMatches();
  const [step, setStep] = useStep();
  const m = all.list.find((o) => o.id === id);
  // Sent to somebody else to tap in, and still empty here.
  const sent = Boolean(m && isBlank(m) && isTheirs(store, m));
  const [tapping, setTapping] = useState(() => Boolean(m && !m.done && !sent && Date.now() - m.at < STILL_ON_MS));
  const [over, setOver] = useState<{ on: "points" } | { on: "fix"; i: number } | null>(null);
  const leave = useCallback(() => setTapping(false), []);
  const close = useCallback(() => setOver(null), []);
  // Off the court screen, and back on it, starts at the top.
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [tapping]);

  if (!m) return <NotHere back={back} />;
  const save = (next: Match) => setAll(putMatch(all, next));
  const tap = (t: Tapping) => {
    save(t.m);
    setStep(t.step);
  };
  const finish = () => {
    save({ ...m, done: true });
    setStep(null);
    setTapping(false);
  };
  const carryOn = () => {
    const next = { ...m };
    delete next.done;
    save(next);
    setTapping(true);
  };
  const drop = () => {
    setAll(dropMatch(all, m.id));
    go(homeOf(m, store, back).href);
  };
  const fixed = over?.on === "fix" && m.points[over.i] ? over.i : null;
  const fix = fixed !== null && (
    <PutRight
      key={fixed}
      m={m}
      i={fixed}
      onSave={(p) => {
        save(putRight(m, fixed, p));
        setOver(null);
      }}
      onTakeOut={() => {
        save(takeOut(m, fixed));
        setOver(null);
      }}
      onLeave={close}
    />
  );
  if (tapping) {
    if (fix) return fix;
    if (over) return <PointsOver m={m} onPick={(i) => setOver({ on: "fix", i })} onLeave={close} />;
    return <Court now={{ m, step }} onTap={tap} onFinish={finish} onLeave={leave} onPoints={() => setOver({ on: "points" })} />;
  }
  if (sent) return <Waiting m={m} store={store} back={back} onTap={() => setTapping(true)} onDrop={drop} />;
  return (
    <>
      {/* Still there under the point being put right, so the list is where it was afterwards. */}
      <div inert={fix !== false} className="flex flex-1 flex-col">
        <MatchPage m={m} store={store} back={back} onCarryOn={carryOn} onFinish={finish} onDrop={drop} onPick={(i) => setOver({ on: "fix", i })} />
      </div>
      {fix}
    </>
  );
}

function FromLink({ code, store, back }: { code: string; store: Store; back: Out }) {
  const [all, setAll] = useMatches();
  const [m] = useState(() => decodeMatch(code));
  const [here] = useState(() => all.list.find((o) => o.id === m?.id)); // as it was when the link was opened
  const gone = Boolean(m && !here && all.gone?.includes(m.id));
  const blank = Boolean(m && isBlank(m));
  const joins = Boolean(m && !gone && (blank ? here : goesIn(store, here, m)));
  // Whoever tapped it in, opening their own link again, goes to their match. Its coach goes to all of that player's.
  const to = m && (blank || (m.coach && !isTheirs(store, m)) || !coaches(store) || !m.player ? `/match/${m.id}` : gameHref(m.player).slice(1));
  useEffect(() => {
    if (!m || !joins || !to) return;
    if (!blank) setAll(putMatch(all, m, true));
    swap(to);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- once, as the link is opened: its own save must not do it again
  }, []);
  if (!m) return <BadLink />;
  if (joins) return null;
  if (blank) {
    const start = (begun: Match) => {
      setAll(putMatch(all, begun));
      swap(`/match/${begun.id}`);
    };
    return <AskedToTap m={m} onStart={start} />;
  }
  const keep = () => {
    // Kept by somebody it was shown to: there is nobody they were asked to send it to.
    const mine = { ...m };
    if (!isTheirs(store, m)) delete mine.coach;
    setAll(putMatch(all, mine));
    swap(goesIn(store, undefined, m) ? to! : `/match/${m.id}`);
  };
  return <MatchPage m={m} store={store} back={back} is={gone ? "gone" : "link"} onKeep={keep} />;
}
