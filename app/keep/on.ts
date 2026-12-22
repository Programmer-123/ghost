// Sign-in and saving across devices, on or off for the whole page. scripts/build-coach-site.mjs turns it on when the
// site has somewhere to save to (site/build.mjs looks in wrangler.jsonc); without that, none of it is in the page.

export const KEEPING = process.env.COACH_KEEP === "on";
