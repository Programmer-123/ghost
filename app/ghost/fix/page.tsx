// The click-to-fix page (Plan v3 Prompt 8 part 2): fix a flagged hit's ball on the wall and its contact
// frame, one hit at a time, from the keyboard. Local only: it needs the Python service on port 8000 and the
// session's clips in data/raw/sessions/<session>/phone/. Open /ghost/fix?session=<session>.
// Flow: fix-page.tsx. Data and the fixes.jsonl contract: services/measure/fixes.py.

import { Suspense } from "react";
import type { Metadata } from "next";
import Link from "next/link";
import { ArrowLeft } from "lucide-react";
import { FixPageFromUrl } from "./fix-page";

export const metadata: Metadata = {
  title: "Fix hits · Ghost",
  description: "Click the ball on the wall and check the contact frame of each flagged hit; every fix is marked hand-clicked.",
};

export default function FixPage() {
  return (
    <main className="dark flex flex-1 flex-col bg-background text-foreground">
      <div className="ghost-swing mx-auto flex w-full max-w-[1600px] flex-1 flex-col gap-5 px-4 pt-6 pb-6 sm:px-6 sm:pt-8 lg:px-16 lg:pb-4">
        <header className="flex flex-wrap items-end justify-between gap-x-6 gap-y-2">
          <div className="flex flex-col gap-1">
            <Link
              href="/ghost"
              className="inline-flex w-fit items-center gap-1.5 text-sm font-semibold tracking-[0.14em] text-muted-foreground uppercase hover:text-foreground"
            >
              <ArrowLeft aria-hidden className="size-3.5" />
              Ghost
            </Link>
            <h1 className="ghost-swing-display text-[26px] leading-tight tracking-[-0.6px] sm:text-[30px]">Fix flagged hits</h1>
          </div>
          <p className="max-w-xl text-sm text-pretty text-muted-foreground">
            Click the ball where it meets the front wall, check the ball is on the strings at contact, press Enter. Each fix is
            saved to the session&apos;s fixes.jsonl and marked hand-clicked when the table is rebuilt.
          </p>
        </header>
        <Suspense
          fallback={
            <p role="status" className="rounded-[20px] border bg-(--panel) p-6 text-sm text-muted-foreground">
              Loading…
            </p>
          }
        >
          <FixPageFromUrl />
        </Suspense>
      </div>
    </main>
  );
}
