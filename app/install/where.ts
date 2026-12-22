// Where the page is running. No React in here, because the few lines that run before a page is drawn ask it too
// (../front/boot.ts).

/** Safari, and every other browser on an iPhone. Apple gives the Home Screen version storage of its own, so what was saved
 *  in the browser isn't in it, and links in a chat open in the browser. Elsewhere the two are one and the same. */
export const isApple = () => navigator.vendor.startsWith("Apple");

/** Opened from the Home Screen, with no browser round it. An iPhone icon made without a manifest only says so by `standalone`. */
export const isInside = () => window.matchMedia("(display-mode: standalone)").matches || (navigator as { standalone?: boolean }).standalone === true;
