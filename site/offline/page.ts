// Runs on every page of the site, apart from the page's own script, so nothing here can stop a count. It starts the
// worker (worker.ts), and swaps a page that has been left open for a newer release when nobody is in the middle of
// anything. With the off switch used, it removes the worker and its files instead.

import { OURS, idOf, type Answer, type Ask, type Off, type Release } from "./names";

declare const SWITCHED_ON: boolean; // from switch.json, at build

/** app/ghost/saving.ts puts this on <html> while there's something the browser wouldn't save, so it's only on this page. */
const UNSAVED = "unsaved";
/** A phone in a pocket on court shouldn't ask over and over. */
const ASK_EVERY_MS = 30_000;

const page = document.documentElement;
const mine = idOf(document.head.innerHTML);
const workers = "serviceWorker" in navigator ? navigator.serviceWorker : null;

/** Newer than this page, and ready to open. */
let newer: string | null = null;
/** Set by a tap, a key or a scroll since the page last came into view: someone is using it. */
let inUse = false;
/** Set once a video or a file has been asked for on this screen. It's in the page's memory and nowhere else. */
let picked = false;
let askedAt = -ASK_EVERY_MS;

/** True when swapping the page loses nothing: no count, no form, no clip being read, nothing that says it's only on this
 *  screen (data-only-here), and nothing the browser failed to save. */
function atRest(): boolean {
  if (picked || UNSAVED in page.dataset) return false;
  return !document.querySelector('[role="dialog"], [aria-busy="true"], [data-only-here], video, textarea, input:not([type="file"])');
}

function swap() {
  if (!newer || document.visibilityState !== "visible" || !atRest()) return;
  try {
    if (sessionStorage.getItem("regroove.swapped") === newer) return; // once for each release, whatever happens
    sessionStorage.setItem("regroove.swapped", newer);
  } catch {
    return; // no storage at all, so what is on the page may be the only copy
  }
  location.reload();
}

async function forget() {
  for (const r of (await workers?.getRegistrations()) ?? []) await r.unregister();
  if ("caches" in window) for (const name of await caches.keys()) if (name.startsWith(OURS)) await caches.delete(name);
}

function ready(id: string) {
  if (id === mine) return;
  newer = id;
  if (!inUse) swap();
}

/** Asks the browser not to clear this site when the phone runs short of room, once there's something saved to lose.
 *  Safari and Chrome decide by themselves. Firefox would put a question on the screen, so it isn't asked. */
async function hold() {
  if (!navigator.storage?.persist || navigator.userAgent.includes("Firefox/")) return;
  if (Object.keys(localStorage).some((k) => k.startsWith("ghost.")) && !(await navigator.storage.persisted())) await navigator.storage.persist();
}

/** Is there a newer release? The worker answers when it has one whole. Without a worker, the site says. */
async function look() {
  if (document.visibilityState !== "visible" || performance.now() - askedAt < ASK_EVERY_MS) return;
  askedAt = performance.now();
  // Not the page's own controller: in Safari's engine that can be a worker that has been replaced and says nothing more.
  const here = await workers?.getRegistration().catch(() => undefined);
  if (here?.active) {
    here.active.postMessage({ regroove: "look" } satisfies Ask);
    void here.update().catch(() => {});
    return;
  }
  const release = (await (await fetch(new URL("release.json", document.baseURI), { cache: "no-store" })).json()) as Release | Off;
  ready(release.on ? release.id : "off");
}

let tries = 3;
/** Starts the worker, or finds it there already. A signal can die while it's being fetched. And when the off switch has just
 *  been switched back, Safari's engine can answer with the old worker on its way out, and never ask for the new one. So a
 *  moment later this looks for itself, and tries again if there's none. */
async function begin() {
  if (!workers || !tries--) return;
  await workers.register(new URL("sw.js", document.baseURI), { updateViaCache: "none" }).catch(() => {});
  setTimeout(() => void workers.getRegistration().then((r) => (r ? undefined : begin())).catch(() => {}), 5000);
}

if (document.readyState === "complete") void hold().catch(() => {});
else addEventListener("load", () => void hold().catch(() => {}));

if (!SWITCHED_ON) void forget().catch(() => {});
else {
  workers?.addEventListener("message", (e: MessageEvent<Answer | null>) => {
    if (e.data?.regroove === "kept") ready(e.data.id);
    if (e.data?.regroove === "off") void forget().then(() => ready("off")).catch(() => {});
  });
  workers?.startMessages();

  for (const on of ["pointerdown", "keydown", "wheel", "touchmove"]) addEventListener(on, () => (inUse = true), { capture: true, passive: true });
  addEventListener("click", (e) => (picked ||= e.target instanceof HTMLInputElement && e.target.type === "file"), true);
  addEventListener("drop", () => (picked = true), true);
  // Moving to another screen is the moment to swap for someone who never closes the tab: the address says which screen,
  // and everything on it is read back from what is saved. It waits for the new screen to be there first.
  addEventListener("hashchange", () => {
    picked = false;
    setTimeout(swap, 300);
  });
  const back = () => {
    if (document.visibilityState !== "visible") return;
    inUse = false;
    void look().catch(() => {});
    swap();
  };
  document.addEventListener("visibilitychange", back);
  addEventListener("pageshow", (e) => e.persisted && back());
  addEventListener("online", () => void look().catch(() => {}));

  const start = () => {
    void look().catch(() => {});
    // A second later, so a first visit on a slow line spends it on the page.
    setTimeout(() => void begin(), 1000);
  };
  if (document.readyState === "complete") start();
  else addEventListener("load", start);
}
