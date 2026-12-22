// Written into the head of every page of the static site, above anything the page loads. For the few seconds a release
// takes to go live, a new page can arrive before its own scripts have, and a phone would sit on a page where nothing works.
// So when a script or the styles don't come, this asks for them until they're all there, and then opens the page again. The
// same goes for a signal that drops just as the page opens.

const WAIT_MS = 3000;
const ASKS = 20;
/** Opened again this many times and still wrong: something else is the matter, such as a blocker, so it stops. */
const OPENS = 3;
const KEY = "regroove.again";

let asking = false;

addEventListener(
  "error",
  (e) => {
    const from = e.target;
    // Only what the page itself is made of, and only while it's opening. After that there may be work on the screen.
    if (asking || document.readyState === "complete" || !(from instanceof HTMLScriptElement || (from instanceof HTMLLinkElement && from.rel === "stylesheet"))) return;
    asking = true;
    setTimeout(() => void ask(ASKS), WAIT_MS);
  },
  true, // an error like this one doesn't bubble
);

async function ask(left: number) {
  const named = [...document.querySelectorAll<HTMLScriptElement>("script[src]")].map((s) => s.src);
  const styles = [...document.querySelectorAll<HTMLLinkElement>('link[rel="stylesheet"]')].map((s) => s.href);
  const parts = performance.getEntriesByType("resource").map((r) => r.name).filter((name) => /\.js$/.test(name)); // the ones a script asked for
  // "reload", so the browser drops an answer of "no such file" if it kept one.
  const here = await Promise.all([...new Set([...named, ...styles, ...parts])].map((file) => fetch(file, { cache: "reload" }).then((r) => r.ok, () => false)));
  if (here.includes(false)) return void (left > 1 && setTimeout(() => void ask(left - 1), WAIT_MS));
  try {
    const opens = Number(sessionStorage.getItem(KEY) ?? 0);
    if (opens >= OPENS) return;
    sessionStorage.setItem(KEY, String(opens + 1));
  } catch {
    return; // nothing to count with, and it must never go round for ever
  }
  location.reload();
}
