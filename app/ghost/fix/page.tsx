// The click-to-fix page (Plan v3 Prompt 8 part 2): fix a flagged hit's ball on the wall and its contact
// frame, one hit at a time, from the keyboard. Local only: it needs the Python service on port 8000 and the
// session's clips in data/raw/sessions/<session>/phone/. Open /ghost/fix?session=<session>.
// Flow: fix-page.tsx. Data and the fixes.jsonl contract: services/measure/fixes.py.

import { Suspense } from "react";
import type { Metadata } from "next";
import Link from "next/link";
import { ArrowLeft } from "lucide-react";
import { cn } from "@/lib/utils";
import { look } from "../look";
import { FixPageFromUrl } from "./fix-page";

export const metadata: Metadata = {
  title: "Fix hits · Ghost",
  description: "Click the ball on the wall and check the contact frame of each flagged hit; every fix is marked hand-clicked.",
};

export default function FixPage() {
  return (
    <main className="dark flex flex-1 flex-col bg-background text-foreground">
      <div className="ghost-swing mx-auto flex w-full max-w-[1600px] flex-1 flex-col gap-8 px-(--ghost-gutter) pb-14">
        <header className="flex flex-col gap-2.5">
          <Link
            href="/ghost"
            className={cn(
              look.label,
              "inline-flex min-h-11 w-fit items-center gap-2.5 text-muted-foreground transition-colors hover:text-foreground",
            )}
          >
            <ArrowLeft aria-hidden className="size-3.5" strokeWidth={1.5} />
            Ghost
          </Link>
          <h1 className="ghost-swing-display text-[34px] leading-[1.05] sm:text-[44px]">Fix flagged hits</h1>
          <p className="max-w-3xl text-[15px] leading-relaxed text-pretty text-(--soft)">
            Click the ball where it meets the front wall, check the ball is on the strings at contact, press Enter.
          </p>
          <details className="group w-fit max-w-3xl">
            <summary
              className={cn(
                look.label,
                "inline-flex min-h-11 cursor-pointer list-none items-center gap-2.5 text-muted-foreground transition-colors hover:text-foreground [&::-webkit-details-marker]:hidden",
              )}
            >
              <span aria-hidden className="inline-block transition-transform group-open:rotate-90">
                ▸
              </span>
              Where each fix goes
            </summary>
            <p className="border-l border-(--line) pb-1 pl-4 text-[13.5px] leading-relaxed text-pretty text-muted-foreground">
              Each fix is saved to the session&apos;s fixes.jsonl and marked hand-clicked when the table is rebuilt.
            </p>
          </details>
        </header>
        <Suspense
          fallback={
            <p role="status" className="ghost-hud relative border px-5 py-9 sm:px-10">
              <span className="ghost-tag">Loading…</span>
            </p>
          }
        >
          <FixPageFromUrl />
        </Suspense>
      </div>
    </main>
  );
}
