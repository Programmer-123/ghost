// When the coach's players are saved and fetched: on opening the page, a moment after anything changes, when the signal
// comes back, when the page is looked at again, every so often while it is, and once more as it closes.

import { readLocal, stable } from "./book";
import { disk, isQuiet } from "./disk";
import { engine, type Engine } from "./engine";
import { POSTING } from "./on";
import { CHANGED, SIGNED_IN } from "../coach/touched";
import { usePlayers } from "../coach/use-page";

/** Long enough that a coach typing or tapping isn't a save each time. */
const SETTLE_MS = 1500;
const EVERY_MS = 120_000;
const RETRY_MS = 5000;
/** A team counting together, on their captain's screen: their counts land as they finish. */
const LIVE_MS = 20_000;

const alone = <T,>(work: () => Promise<T>): Promise<T> => (navigator.locks ? (navigator.locks.request("ghost.coach.keep", work) as Promise<T>) : work());
const said = () => stable(readLocal(disk.raw()));

export function start(): Engine {
  const e = engine({ disk, fetch: (path, init) => fetch(path, init), alone, posting: POSTING });
  const shown = () => document.visibilityState === "visible";

  let timer = 0;
  let failed = 0;
  const soon = (ms: number) => {
    window.clearTimeout(timer);
    timer = window.setTimeout(() => void go(), ms);
  };
  const go = () => {
    window.clearTimeout(timer);
    return e.sync();
  };
  let was = false;
  // After every round, a first save or a "Try now" as much as those started here.
  e.watch(() => {
    const { busy, trouble } = e.status();
    const over = was && !busy;
    was = busy;
    if (!over) return;
    // The signal, or the server, may be back in a moment. Anything else needs somebody to do something.
    failed = trouble === "offline" || trouble === "later" || trouble === "busy" ? failed + 1 : 0;
    if (failed && shown()) soon(Math.min(RETRY_MS * 3 ** (failed - 1), EVERY_MS));
  });
  const change = () => {
    e.touch();
    if (!e.status().signed) return;
    if (shown()) soon(SETTLE_MS);
    else void e.sync({ last: true }); // written as the phone was locked, and there may be no later
  };

  let before = said();
  usePlayers.subscribe((ev) => {
    const now = said();
    const same = now === before; // a ball tapped in a count that isn't finished stays on this phone
    before = now;
    if (!same && ev.type !== "storage" && !isQuiet()) change(); // another tab saves its own changes
  });
  window.addEventListener(CHANGED, change);
  window.addEventListener("online", () => void go());
  window.addEventListener("storage", (ev) => ev.key === SIGNED_IN && void go()); // signed in or out in another tab
  document.addEventListener("visibilitychange", () => void (shown() ? go() : e.sync({ last: true })));
  window.addEventListener("pagehide", () => void e.sync({ last: true }));
  window.setInterval(() => shown() && void go(), EVERY_MS);
  if (POSTING) window.setInterval(() => shown() && window.location.hash.startsWith("#/team/") && void go(), LIVE_MS);
  void go();
  return e;
}
