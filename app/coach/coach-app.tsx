"use client";

// The coach page's frame: which screen the address asks for, and what happens to the plans when a link is opened or a
// count comes in. Two people use it, each on their own phone. The coach's players live in one store and a player's
// own copy in another, so opening a plan link never fills a player's phone with the coach's side of the page.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { BRAND } from "./brand";
import { Home } from "./home";
import { CountScreen } from "./count";
import { LinkButton, SendBox } from "./bits";
import { BringBack } from "./keep-copy";
import { PlanForm } from "./plan-form";
import { PlayerLink, BadLink } from "./player-link";
import { PlayerScreen } from "./player";
import { Players } from "./players";
import { Record } from "./record-page";
import { Reply } from "./reply";
import { CardScreen, ResultLink } from "./result";
import { EMPTY_STORE, TEST_BALLS, decode, dropPlan, encode, gained, lastOf, merge, needsYou, parseRoute, planOf, putPlan, sameAim, stateOf, type Count, type Kind, type Plan, type Store } from "./plan";
import { samplePlans } from "./sample";
import { dropStills, getStill, putStill } from "./stills";
import { go, swap, useHash, useLink, useMine, useNow, usePlayers } from "./use-page";
import { coachName, countMessage, planMessage, who } from "./words";

export function CoachApp() {
  const hash = useHash();
  const now = useNow();
  const [store, setStore] = usePlayers();
  const [mine, setMine] = useMine();
  const main = useRef<HTMLElement>(null);
  const read = useRef<string | null>(null); // the counts link already added, so its own save doesn't add it twice
  const route = useMemo(() => parseRoute(hash ?? ""), [hash]);
  const opened = useMemo(() => ("code" in route ? decode(route.code) : null), [route]);

  // A new screen starts at its top.
  useEffect(() => {
    window.scrollTo(0, 0);
    main.current?.focus({ preventScroll: true });
  }, [hash]);

  // A player's counts, opened on the coach's phone: added to that player, who is then shown. A player this phone
  // doesn't have (a new phone, or a cleared one) comes back whole, because the link holds everything.
  useEffect(() => {
    if (route.to !== "counts" || !opened) {
      read.current = null;
      return;
    }
    if (read.current === route.code) return;
    read.current = route.code;
    const known = planOf(store, opened.id);
    const next = known ? merge(known, opened) : opened;
    setStore(putPlan(store, next));
    swap(`/p/${next.id}/new/${known ? gained(known, next) : next.counts.length}`);
  }, [route, opened, store, setStore]);

  // What the coach's players look like now, for the header.
  const waiting = store.plans.filter((p) => needsYou(stateOf(p, now))).length;
  const nav = route.to !== "plan" && route.to !== "result" && store.plans.length > 0;
  const plan = "id" in route ? planOf(store, route.id) : undefined;

  const screen = () => {
    if (hash === null || route.to === "counts") return "code" in route && !opened ? <BadLink /> : null;
    if (route.to === "plan") return opened ? <Practice plan={opened} mine={mine} onMine={setMine} now={now} /> : <BadLink />;
    if (route.to === "result") return opened ? <ResultLink plan={opened} /> : <BadLink />;
    if (route.to === "new") {
      const from = planOf(store, route.edit ?? route.from ?? "");
      const next = Boolean(from && route.from);
      return (
        <PlanForm
          key={hash}
          coach={store.coach}
          from={from}
          next={next}
          onSave={(p) => {
            // A new fix on the same shot takes over from the last one. On another shot, both keep going: the last one
            // still has its second check to come.
            const same = next && from && sameAim(from.aim, p.aim);
            const closed = same ? putPlan(store, { ...from, ended: true }) : store;
            // The last re-test is this fix's first count, so the swing that went with it is this one's before.
            if (same) void getStill(from.id, "after").then((s) => s && putStill(p.id, "before", s));
            if (!p.sample) void dropStills(store.plans.filter((o) => o.sample).map((o) => o.id));
            setStore({ ...putPlan(closed, p), coach: p.coach || store.coach });
            go(`/p/${p.id}`);
          }}
        />
      );
    }
    if (plan && route.to === "card") return <CardScreen key={plan.id} plan={plan} pick={route.pick} />;
    if (plan && route.to === "reply") return <Reply key={plan.id} plan={plan} onPlan={(p) => setStore(putPlan(store, p))} />;
    if (plan && route.to === "count") return <CoachCount key={hash} plan={plan} kind={route.kind} other={route.other} store={store} onStore={setStore} />;
    if (plan) {
      return (
        <PlayerScreen
          key={plan.id}
          plan={plan}
          now={now}
          news={route.to === "player" ? route.news : 0}
          onDrop={() => {
            setStore(dropPlan(store, plan.id));
            void dropStills([plan.id]);
            go("/players");
          }}
        />
      );
    }
    if (store.plans.length === 0) return <Home onLookRound={lookRound} bringBack={<BringBack store={store} onStore={setStore} />} />;
    if (route.to === "record") return <Record store={store} now={now} />;
    return <Players store={store} now={now} onStore={setStore} onClearSamples={clearSamples} />;
  };
  const clearSamples = () => {
    void dropStills(store.plans.filter((p) => p.sample).map((p) => p.id));
    setStore({ ...store, plans: store.plans.filter((p) => !p.sample) });
  };
  const lookRound = () => setStore({ ...EMPTY_STORE, coach: store.coach, plans: samplePlans(Date.now(), store.coach) });

  return (
    <div className="dark ghost-theme ghost-swing flex min-h-dvh flex-col">
      <header className="mx-auto flex h-16 w-full max-w-[1240px] shrink-0 items-center justify-between gap-4 px-(--ghost-gutter)">
        <a href="#" className="site-brand" aria-label={`${BRAND} for coaches`}>
          {BRAND.toUpperCase()}
        </a>
        {nav && (
          <a href="#/players" className="ghost-inlineLink">
            Players
            {waiting > 0 && <span className="text-foreground tabular-nums">{waiting}</span>}
          </a>
        )}
      </header>
      <main ref={main} tabIndex={-1} className="flex min-w-0 flex-1 flex-col outline-none">
        {screen()}
      </main>
    </div>
  );
}

/** A count on the coach's phone, and what comes after it. */
function CoachCount({ plan, kind, other, store, onStore }: { plan: Plan; kind: Kind; other: boolean; store: Store; onStore: (s: Store) => void }) {
  const link = useLink();
  const here = `/p/${plan.id}`;
  const leave = useCallback(() => go(here), [here]);
  const compare = plan.other && kind !== "practice" && !other;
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
            <LinkButton href={`#${here}/result`} className="h-14">
              See the result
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

/** A player's side of a plan link: their own copy, with the counts they have made on this phone. On their own, that is
 *  the first count and the re-test too, with the shot that isn't coached after each. */
function Practice({ plan, mine, onMine, now }: { plan: Plan; mine: Store; onMine: (s: Store) => void; now: number }) {
  const [counting, setCounting] = useState<{ kind: Kind; other: boolean } | null>(null);
  const link = useLink();
  const kept = planOf(mine, plan.id);
  // The link has the coach's latest words; this phone has the latest counts.
  const all = kept ? merge(plan, kept) : plan;
  const leave = useCallback(() => setCounting(null), []);
  if (counting) {
    const { kind, other } = counting;
    const message = (_: Count, s: Store) => {
      const p = planOf(s, plan.id) ?? all;
      const last = lastOf(p);
      if (plan.other && kind !== "practice" && !other) {
        return (
          <Button onClick={() => setCounting({ kind, other: true })} className="h-14">
            Now {TEST_BALLS} {plan.other}
          </Button>
        );
      }
      return last ? (
        <>
          <SendBox text={countMessage(p, last, link("counts", encode(p)))} label={`Send it to ${coachName(plan)}`} />
          {kind !== "practice" && <p className="text-[14px] leading-relaxed text-(--soft)">Then send your video in the same chat.</p>}
        </>
      ) : null;
    };
    return <CountScreen key={String(other)} id={plan.id} kind={kind} other={other} store={kept ? putPlan(mine, all) : putPlan(mine, plan)} onStore={onMine} onLeave={leave} after={message} />;
  }
  return <PlayerLink plan={all} sent={plan.counts.length} now={now} onStart={(kind) => setCounting({ kind, other: false })} />;
}
