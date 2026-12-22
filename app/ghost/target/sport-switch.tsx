// The switch between the target pages: squash (/ghost/target), the tennis serve (/ghost/target/serve) and tennis
// groundstrokes (/ghost/target/groundstrokes). Plain links, so it works without JavaScript; the current page is
// marked for screen readers.

import Link from "next/link";
import { cn } from "@/lib/utils";

const SPORTS = [
  { id: "squash", href: "/ghost/target", title: "Squash" },
  { id: "serve", href: "/ghost/target/serve", title: "Tennis serve" },
  { id: "groundstrokes", href: "/ghost/target/groundstrokes", title: "Groundstrokes" },
] as const;

export function SportSwitch({ current }: { current: (typeof SPORTS)[number]["id"] }) {
  return (
    <nav aria-label="Which sport" className="ghost-segments w-fit max-w-full flex-wrap">
      {SPORTS.map((s) => (
        <Link
          key={s.id}
          href={s.href}
          aria-current={s.id === current ? "page" : undefined}
          className={cn("ghost-segment hover:text-foreground max-sm:px-2.5!", s.id === current && "z-1 border-foreground text-foreground")}
        >
          {s.title}
        </Link>
      ))}
    </nav>
  );
}
