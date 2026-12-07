// The 404 page in the Ghost look: black, the site's thin page heading, the way back to the home page and the demo.
// It renders inside the root layout. Under /ghost/* the site shell frames it (header and footer); anywhere else
// the shell steps aside, so the page brings its own dark theme and fills the window.

import type { Metadata } from "next";
import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { Tag } from "@/components/ghost/blocks";
import { Button } from "@/components/ui/button";

export const metadata: Metadata = { title: "Not found · GHOST" };

export default function NotFound() {
  return (
    // min-height: auto overrides the theme's full-window height, so inside the shell the footer isn't pushed off screen.
    <main className="dark ghost-theme flex flex-1 flex-col" style={{ minHeight: "auto" }}>
      <div className="mx-auto flex w-full max-w-[1600px] flex-1 flex-col justify-center px-(--ghost-gutter) py-16 sm:py-24">
        {/* The site's page heading (site-shell.css): a label, the thin display h1, then one soft line. */}
        <div className="site-page-heading">
          <p className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
            <Tag tone="plain">404</Tag>
            <span className="ghost-label">Page not found</span>
          </p>
          <h1>There&apos;s no swing at this address.</h1>
          <p>The link may be out of date. The demo walks through one swing from the coach&apos;s call to the ghost and the court.</p>
        </div>
        <div className="flex flex-wrap gap-3">
          <Button nativeButton={false} role="link" render={<Link href="/demo" />} className="min-h-11 px-5">
            Open the demo <ArrowRight aria-hidden />
          </Button>
          <Button nativeButton={false} role="link" variant="outline" render={<Link href="/" />} className="min-h-11 px-5">
            Home
          </Button>
        </div>
      </div>
    </main>
  );
}
