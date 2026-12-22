// Whether this browser is keeping what it is given. A private window, a full phone or a blocked page can refuse without
// a word, and what it refused is gone when the page closes, so whoever keeps something says here how that went. No React.

const refused = new Set<string>();
const CHANGED = "ghost:saving";

/** `what` was kept, or it wasn't and lasts only as long as the page is open. While anything is, <html> has data-unsaved, so
 *  a newer release waits instead of reloading it away (site/offline/page.ts). */
export function noteKept(what: string, ok: boolean): boolean {
  if (ok ? refused.delete(what) : !refused.has(what)) {
    if (!ok) refused.add(what);
    document.documentElement.toggleAttribute("data-unsaved", refused.size > 0);
    window.dispatchEvent(new Event(CHANGED));
  }
  return ok;
}

export const onSaving = (on: () => void) => {
  window.addEventListener(CHANGED, on);
  return () => window.removeEventListener(CHANGED, on);
};
/** What isn't being kept, as one line of text, so React can tell whether it has changed. */
export const notKept = () => [...refused].sort().join(" ");
