"use client";

// A player's count going to their coach by itself (posting.ts), on the two screens where it happens: the one a count ends
// on, and the player's own page, which carries on until it has gone. The message they could always send is there whenever
// it can't. What the page takes from here is nothing at all when this is switched off (`COACH_POST`), so that none of the
// rest is in the page then.

import { useEffect, useRef, useSyncExternalStore } from "react";
import { Send } from "lucide-react";
import { Summary } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { DISPLAY, SendBox } from "../coach/bits";
import { BRAND } from "../coach/brand";
import type { Plan } from "../coach/plan";
import { capital } from "../coach/words";
import { storedHook } from "../ghost/target/on-court";
import { Trouble, type Fetch, type Why } from "./api";
import { POSTING } from "./on";
import { isDue, notDue, parsePosted, passing, sendLetter, setDue, setSent, unsent, withoutPosted, writeLetter, type Letter, type Posted } from "./posting";

const usePosted = /* @__PURE__ */ storedHook("ghost.coach.posted.v1", parsePosted);
const now = () => parsePosted(usePosted.raw());
const change = (to: (was: Posted) => Posted) => usePosted.put(JSON.stringify(to(now())));
const ask: Fetch = (path, init) => fetch(path, init);

type How = { is: "sending"; since: number } | { is: "sent"; away: boolean } | { is: "stuck"; why: Why };
/** How each plan's last letter is getting on, for as long as the page is open. */
const going = new Map<string, How>();
const watchers = new Set<() => void>();
const say = (id: string, how: How) => {
  going.set(id, how);
  watchers.forEach((w) => w());
};
const watch = (on: () => void) => {
  watchers.add(on);
  return () => void watchers.delete(on);
};

/** A phone that is put away can leave a letter hanging. After this long it goes again, in the same place. */
const LONGEST_MS = 40_000;
async function post(p: Plan, ready?: Letter): Promise<void> {
  const how = going.get(p.id);
  if (how?.is === "sending" && Date.now() - how.since < LONGEST_MS) return; // whatever is still due when it's done goes next
  say(p.id, { is: "sending", since: Date.now() });
  try {
    const letter = ready ?? (await writeLetter(ask, now(), p));
    const { away } = await sendLetter(ask, letter, document.visibilityState === "hidden");
    change((was) => setSent(was, letter.plan));
    say(p.id, { is: "sent", away });
  } catch (e) {
    const why = e instanceof Trouble ? e.why : "later";
    if (!passing(why)) change((was) => notDue(was, p.id));
    say(p.id, { is: "stuck", why });
  }
}

/** Does this plan's coach get its counts by themselves? */
export const goes = (p: Plan): p is Plan & { post: string } => POSTING && Boolean(p.post) && !p.sample && !p.solo;

const useCount = (p: Plan, link: Plan): number | null => {
  const [posted] = usePosted();
  return goes(p) ? unsent(p, link, posted).length : null;
};
/** How many of this phone's counts its coach hasn't been sent, or null when they don't go by themselves. */
export const useUnsent: typeof useCount = process.env.COACH_POST === "on" ? useCount : () => null;

/** They've taken themselves off this phone, so nothing of theirs goes from it. */
export const forgetPosted: (ids: readonly string[]) => void = process.env.COACH_POST === "on" ? (ids) => change((was) => withoutPosted(was, ids)) : () => {};

const LOCKED = (coach: string) => `Locked on this phone first, so only ${coach} can read it.`;

const Nothing = () => null;
/** Under a count that has just ended. Until the player goes on from here they can still undo the last ball, so that's when
 *  it goes: a tap on this, closing the screen, or putting the phone away. */
function Finished({ plan, coach, onLeave }: { plan: Plan; coach: string; onLeave: () => void }) {
  const ready = useRef<Letter | undefined>(undefined);
  const counts = JSON.stringify(plan.counts);
  const latest = useRef(plan);
  useEffect(() => {
    latest.current = plan;
  });
  useEffect(() => {
    const p = latest.current;
    change((was) => setDue(was, p.id, p.counts));
    let over = false;
    writeLetter(ask, now(), p).then((l) => void (!over && (ready.current = l)), () => {});
    return () => {
      over = true;
      ready.current = undefined;
    };
  }, [counts]);
  const send = () => {
    void post(latest.current, ready.current);
    onLeave();
  };
  const onHide = useRef(send);
  useEffect(() => {
    onHide.current = send;
  });
  useEffect(() => {
    const hide = () => document.visibilityState === "hidden" && onHide.current();
    document.addEventListener("visibilitychange", hide);
    return () => document.removeEventListener("visibilitychange", hide);
  }, []);
  return (
    <>
      <Button onClick={send} className="h-14">
        <Send aria-hidden /> Send it to {coach}
      </Button>
      <p className="text-[14px] leading-relaxed text-(--soft)">Closing this screen sends it too. {LOCKED(coach)}</p>
    </>
  );
}
export const SendIt: typeof Finished | typeof Nothing = process.env.COACH_POST === "on" ? Finished : Nothing;

const AGAIN_MS = 30_000;
/** On the player's page: how their last count is getting on, and the message for when it can't go. */
function OnItsWay({ plan, link, coach, message, to, after }: { plan: Plan; /** The plan as it came. */ link: Plan; coach: string; message: string; /** Their coach's number, when they gave it. */ to?: string; /** What they do next. */ after?: string }) {
  const [posted] = usePosted();
  const how = useSyncExternalStore(watch, () => going.get(plan.id), () => undefined);
  const left = unsent(plan, link, posted);
  const due = isDue(plan, posted);
  const latest = useRef(plan);
  useEffect(() => {
    latest.current = plan;
  });
  const which = left.map((c) => c.at).join();
  useEffect(() => {
    if (!due) return;
    const go = () => void (document.visibilityState === "visible" && post(latest.current));
    go();
    const timer = window.setInterval(go, AGAIN_MS);
    window.addEventListener("online", go);
    document.addEventListener("visibilitychange", go);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("online", go);
      document.removeEventListener("visibilitychange", go);
    };
  }, [due, which]);

  const sent = how?.is === "sent" && !left.length;
  if (!left.length && !sent) return null;
  const stuck = how?.is === "stuck" ? how.why : null;
  const [title, words] = sent
    ? [`Sent to ${coach}.`, how.away ? `${capital(coach)} hasn't opened ${BRAND} for a week or more, so tell them it's there.` : `They'll see it next time they open ${BRAND}.`]
    : due
      ? !stuck
        ? [`Sending it to ${coach}.`, ""]
        : stuck === "offline"
          ? ["No signal.", "It goes by itself when you're back online with this page open. Or send it as a message."]
          : ["It hasn't gone yet.", "It tries again by itself while this page is open. Or send it as a message."]
      : [`Send it to ${coach}.`, stuck ? "It couldn't go by itself this time, so send it as a message." : LOCKED(coach)];
  return (
    <section className="flex flex-col gap-4">
      <div role="status" className="flex flex-col gap-2">
        <h2 className={cn(DISPLAY, "text-[30px] leading-tight")}>{title}</h2>
        {words && <p className="text-[15px] leading-relaxed text-pretty text-(--soft)">{words}</p>}
      </div>
      {!sent && !due && !stuck && (
        <Button onClick={() => change((was) => setDue(was, plan.id, left))} className="h-14 self-start px-7!">
          <Send aria-hidden /> Send my count
        </Button>
      )}
      {(stuck || (sent && how.away)) && <SendBox text={message} label={sent ? `Tell ${coach}` : "Send my count"} quiet={due} to={to} />}
      {sent && !how.away && (
        <details>
          <Summary>Send it as a message too</Summary>
          <div className="pt-3">
            <SendBox text={message} label="Send my count" quiet to={to} />
          </div>
        </details>
      )}
      {after && !(due && !stuck) && <p className="text-[14px] leading-relaxed text-(--soft)">{after}</p>}
    </section>
  );
}
export const Sending: typeof OnItsWay | typeof Nothing = process.env.COACH_POST === "on" ? OnItsWay : Nothing;
