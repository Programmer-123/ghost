// What sw.js becomes when site/offline/switch.json says "on": false. A browser looks for a new sw.js each time the site is
// opened, whatever the old one does, so this reaches every phone that opens it with a signal. It takes over at once,
// removes every file the site kept, and then itself. Counts, players and pictures aren't in those caches, so they stay.

import { OURS } from "./names";

declare const self: { registration: ServiceWorkerRegistration; skipWaiting: () => Promise<void>; addEventListener: (on: "install" | "activate", run: (e: Event & { waitUntil: (p: Promise<unknown>) => void }) => void) => void };

self.addEventListener("install", (e) => e.waitUntil(self.skipWaiting()));
self.addEventListener("activate", (e) =>
  e.waitUntil(
    (async () => {
      for (const name of await caches.keys()) if (name.startsWith(OURS)) await caches.delete(name);
      await self.registration.unregister();
    })(),
  ),
);
