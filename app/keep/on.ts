// Sign-in and saving across devices, on or off for the whole page. scripts/build-coach-site.mjs turns it on when the
// site lets coaches save (`saving` in site/address.json); without that, none of it is in the page.

export const KEEPING = process.env.COACH_KEEP === "on";
