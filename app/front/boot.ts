// Runs before anything is drawn on the static site. Each page arrives already drawn, for a first look with no wait and
// for a search engine. That drawing is wrong for someone opening a link or a coach who has players, so it's held back for
// them until the page itself has started. And a link that came in by its own address (pages.ts) carries on from the front
// page's, where every screen after "#" lives.

import { PLANS_KEY } from "../coach/plan";
import { isApple, isInside } from "../install/where";

const page = document.documentElement;
const { hash } = window.location;

function hasPlayers(): boolean {
  try {
    const kept = JSON.parse(window.localStorage.getItem(PLANS_KEY) ?? "null") as { plans?: { sample?: boolean }[]; teams?: unknown[] } | null;
    return Boolean(kept?.teams?.length || kept?.plans?.some((p) => !p.sample));
  } catch {
    return false;
  }
}

if (page.dataset.at !== "front" && (hash.length > 1 || page.dataset.at === "link")) {
  window.history.replaceState(null, "", document.baseURI.replace(/#.*$/, "") + hash);
  page.dataset.at = "front";
}
// An iPhone's icon opens the address it was made from, which for a coach is the screen that shows how to make one.
const made = isInside() && hash === "#/app";
if (made) window.history.replaceState(null, "", document.baseURI.replace(/#.*$/, ""));
if ((hash.length > 1 && !made) || (page.dataset.at === "front" && (hasPlayers() || isInside()))) page.classList.add("wait");

// What the browser needs to offer a Home Screen icon. Not on an iPhone: with a manifest the icon opens the front page,
// and without one it opens the address it was made from, which is how a player's counts get into it (../install/carry).
if (!isApple()) {
  const manifest = document.createElement("link");
  manifest.rel = "manifest";
  manifest.href = "app.webmanifest";
  document.head.append(manifest);
}
