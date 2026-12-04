import type { Metadata } from "next";
import { Suspense } from "react";
import { GhostDemoFromUrl } from "@/app/ghost/ghost-demo";

export const metadata: Metadata = { title: "Demo · GHOST" };

export default function DemoPage() {
  return (
    <main className="site-demo">
      {/* The site header names the product and the steps head the page, so the 3D view fits the first screen. */}
      <h1 className="sr-only">The Ghost demo: the coach&apos;s call, your ghost making the fix, and the PREDICTED ball paths</h1>
      <Suspense
        fallback={
          <p role="status" className="ghost-label border p-6">
            Loading swings…
          </p>
        }
      >
        <GhostDemoFromUrl />
      </Suspense>
    </main>
  );
}
