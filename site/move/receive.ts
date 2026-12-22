// The new address's end of the move, at /move/. It listens to one page only, the old address, and only when that page
// opened it. What comes is read by the same checks as "Bring back a copy", saved in this browser, read back, and only
// then called done. Nothing already saved here is replaced: two copies of a player are joined.

import { readCopy } from "@/app/coach/copy";
import { PLANS_KEY, parseStore } from "@/app/coach/plan";
import { getStill, putStill } from "@/app/coach/stills";
import { el, get, show } from "./bits";
import { MINE_KEY, addMine, addPlayers, allHere, ownHash, type Answer, type HandOver } from "./saved";

declare const OLD_SITE: string; // put in by site/build.mjs
const OLD_ORIGIN = new URL(OLD_SITE).origin;
const from = window.opener as Window | null;
const say = (answer: Answer) => from?.postMessage(answer, OLD_ORIGIN);

/** True when everything that came is saved here. */
async function keep(all: HandOver): Promise<boolean> {
  const copy = await readCopy(new Blob([String(all.copy)]));
  if (!copy) return false;
  const mine = parseStore(String(all.mine));
  let pictures = true;
  for (const { id, slot, still } of copy.stills) if (!(await getStill(id, slot)) && !(await putStill(id, slot, still))) pictures = false;
  if (copy.store.plans.length + (copy.store.teams?.length ?? 0)) window.localStorage.setItem(PLANS_KEY, JSON.stringify(addPlayers(parseStore(get(PLANS_KEY)), copy.store)));
  if (mine.plans.length) window.localStorage.setItem(MINE_KEY, JSON.stringify(addMine(parseStore(get(MINE_KEY)), mine)));
  return pictures && allHere(parseStore(get(PLANS_KEY)), copy.store) && allHere(parseStore(get(MINE_KEY)), mine);
}

const home = () => el("a", { href: "../", className: "button" }, "Open Ghost");

function start() {
  if (!from) return show("Nothing to bring.", "This page only does something when Ghost's old address opens it.", home());
  show("Bringing them across.", "This takes a few seconds.");
  let done = false;
  window.addEventListener("message", async (e: MessageEvent<HandOver>) => {
    if (e.origin !== OLD_ORIGIN || e.source !== from || e.data?.ghost !== "hand-over" || done) return;
    done = true;
    const ok = await keep(e.data).catch(() => false);
    say({ ghost: "brought", ok });
    if (ok) return window.location.replace(`../${ownHash(e.data.hash)}`);
    show("That didn't work.", "Nothing is lost: it's all still saved at the old address. Go back to that page and try again.", home());
  });
  say({ ghost: "ready" });
}
start();
