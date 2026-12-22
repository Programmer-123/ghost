// The page left at the old address. A browser saves things for one address only, so a coach's players and a player's
// counts don't follow a link to the new one by themselves. With nothing saved here, every link goes straight on, with
// the part after "#" kept. With something saved, one tap opens the new address beside this page and passes it across,
// inside the browser: it never goes to a server.

import { writeCopy, type Owned } from "@/app/coach/copy";
import { PLANS_KEY, encode, parseRoute, decode, planOf, refresh } from "@/app/coach/plan";
import { SLOTS, dropStills, getStill } from "@/app/coach/stills";
import { el, get, show } from "./bits";
import { MINE_KEY, MOVED_KEY, anySaved, ownHash, readSaved, type Answer, type HandOver } from "./saved";

declare const NEW_SITE: string; // put in by site/build.mjs, and always ends in "/"
const NEW_ORIGIN = new URL(NEW_SITE).origin;
const HOST = new URL(NEW_SITE).host;
const WAIT_MS = 20_000;

const saved = readSaved(get);
const hash = () => ownHash(window.location.hash);
const count = (n: number, one: string, many: string) => (n === 1 ? `1 ${one}` : `${n} ${many}`);
const players = saved.store.plans.length;
const coach = players + (saved.store.teams?.length ?? 0) > 0;
const what = players ? `Your ${count(players, "player is", "players are")}` : coach ? "Your team is" : "Your counts are";

/** The copy a coach can save by hand, and the first thing passed across. */
async function copy(): Promise<string> {
  const kept: Owned[] = [];
  for (const { id } of saved.store.plans) {
    for (const slot of SLOTS) {
      const still = await getStill(id, slot);
      if (still) kept.push({ id, slot, still });
    }
  }
  return writeCopy(saved.store, kept);
}

/** Where a link goes. A player's link carries the counts on this phone with it, so they arrive even without the tap. */
function onward(): string {
  const route = parseRoute(hash());
  const plan = route.to === "plan" ? decode(route.code) : null;
  const kept = plan && planOf(saved.mine, plan.id);
  return NEW_SITE + (plan && kept ? `#plan=${encode(refresh(kept, plan))}` : hash());
}

/** Once the new address has read everything back, nobody's name or counts stay behind here, where no page shows them. */
function clear() {
  void dropStills(saved.store.plans.map((p) => p.id));
  try {
    for (const key of [PLANS_KEY, MINE_KEY]) window.localStorage.removeItem(key);
  } catch {}
}

const without = () => el("a", { href: onward(), className: "quiet" }, coach ? "Carry on without them" : "Carry on");
const button = (label: string, onclick: () => void) => el("button", { type: "button", onclick }, label);

/** Must run straight from the tap, or Safari blocks the new page. */
function bring() {
  const opened = window.open(`${NEW_SITE}move/`, "_blank");
  if (!opened) return stuck();
  show("Bringing them across.", `Keep this page open until ${HOST} says it has them.`);
  const text = copy();
  text.catch(() => {}); // heard below, once the new page is ready
  const late = window.setTimeout(() => finish(false), WAIT_MS);
  const finish = (ok: boolean) => {
    window.clearTimeout(late);
    window.removeEventListener("message", hear);
    if (!ok) return stuck();
    try {
      window.localStorage.setItem(MOVED_KEY, String(Date.now()));
    } catch {}
    clear();
    show("That's everything.", `${coach ? "Your players are" : "Your counts are"} at ${HOST} now. You can close this page.`, el("a", { href: NEW_SITE + hash(), className: "button" }, "Open Regroove"));
  };
  const hear = async (e: MessageEvent<Answer>) => {
    if (e.origin !== NEW_ORIGIN || e.source !== opened) return;
    if (e.data?.ghost === "brought") return finish(e.data.ok === true);
    if (e.data?.ghost !== "ready") return;
    const made = await text.catch(() => null);
    if (made === null) return finish(false);
    const all: HandOver = { ghost: "hand-over", copy: made, mine: JSON.stringify(saved.mine), hash: hash() };
    opened.postMessage(all, NEW_ORIGIN);
  };
  window.addEventListener("message", hear);
}

function stuck() {
  const again = button("Try again", bring);
  if (!coach) return show("That didn't work.", "Your browser may have blocked the new page. Try again, or carry on and Regroove will bring the counts in this link.", again, without());
  const save = button("Save a copy instead", async () => {
    const url = URL.createObjectURL(new Blob([await copy()], { type: "text/plain" }));
    el("a", { href: url, download: "regroove-players.txt" }).click();
    window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
  });
  show("That didn't work.", `Nothing is lost. Your browser may have blocked the new page. Try again, or save a copy here and open it with "Bring back a copy" at ${HOST}.`, again, save, without());
}

function start() {
  if (get(MOVED_KEY)) clear();
  if (get(MOVED_KEY) || !anySaved(saved)) return window.location.replace(NEW_SITE + hash());
  show("Ghost is now Regroove.", `It's at ${HOST} now. ${what} still saved here. Tap once to bring ${players === 1 ? "that player" : coach && !players ? "it" : "them"} with you.`, button(coach && !players ? "Bring my team" : coach ? "Bring my players" : "Bring my counts", bring), without());
}
window.addEventListener("hashchange", () => window.location.reload()); // another old link, opened in this same tab
start();
