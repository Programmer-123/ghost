// The switch between the two target pages: the squash drive (/ghost/target) and the tennis serve
// (/ghost/target/serve). Plain links, so it works without JavaScript; the current page is marked for screen readers.

import Link from "next/link";
import { cn } from "@/lib/utils";

const SPORTS = [
  { id: "squash", href: "/ghost/target", title: "Squash drive" },
  { id: "serve", href: "/ghost/target/serve", title: "Tennis serve" },
] as const;

export function SportSwitch({ current }: { current: (typeof SPORTS)[number]["id"] }) {
  return (
    <nav aria-label="Which sport" className="ghost-segments w-fit">
      {SPORTS.map((s) => (
        <Link
          key={s.id}
          href={s.href}
          aria-current={s.id === current ? "page" : undefined}
          className={cn("ghost-segment hover:text-foreground", s.id === current && "z-1 border-foreground text-foreground")}
        >
          {s.title}
        </Link>
      ))}
    </nav>
  );
}
