"use client";

import type { ReactNode } from "react";
import { useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Menu, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogClose, DialogContent, DialogTitle, DialogTrigger } from "@/components/ui/dialog";

const destinations = [
  { label: "Home", href: "/" },
  { label: "Demo", href: "/demo" },
  // The full session: the demo, then the coach agent, the front wall and Watch both.
  { label: "Session", href: "/ghost" },
  { label: "Evidence", href: "/ghost/evidence" },
  { label: "Try your swing", href: "/upload" },
] as const;
const productRoutes = new Set(["/", "/demo", "/upload", "/ghost"]);

/** The route keeps ownership of its content and state; this layout only supplies the shared frame. */
export function SiteShell({ children }: { children: ReactNode }) {
  const path = usePathname();
  const [menuOpen, setMenuOpen] = useState(false);
  // Pages under /ghost (e.g. /ghost/evidence) share the frame too.
  if (!productRoutes.has(path) && !path.startsWith("/ghost/")) return children;
  const links = (numbered: boolean) =>
    destinations.map(({ label, href }, i) => (
      <Link key={href} href={href} aria-current={path === href ? "page" : undefined} onClick={() => setMenuOpen(false)}>
        {numbered && <span aria-hidden>{String(i + 1).padStart(2, "0")}</span>}
        {label}
      </Link>
    ));

  return (
    <div className="dark ghost-theme site-shell" data-home={path === "/"}>
      <a href="#site-content" className="site-skip">Skip to content</a>
      <header className="site-header">
        <Link href="/" aria-label="GHOST home" className="site-brand">GHOST</Link>
        <nav aria-label="Main navigation" className="site-nav">{links(false)}</nav>
        <p className="site-tagline">Your game. Another dimension.</p>
        <Dialog open={menuOpen} onOpenChange={setMenuOpen}>
          <DialogTrigger render={<Button variant="outline" className="site-menu-trigger" />}>
            <Menu aria-hidden /> Menu
          </DialogTrigger>
          <DialogContent showCloseButton={false} className="dark ghost-theme site-menu" style={{ translate: "none" }}>
            <div className="site-menu-heading">
              <DialogTitle className="site-brand">GHOST</DialogTitle>
              <DialogClose render={<Button variant="outline" />}>Close <X aria-hidden /></DialogClose>
            </div>
            <nav aria-label="Mobile navigation">{links(true)}</nav>
            <p className="site-eyebrow">Your game. Another dimension.</p>
          </DialogContent>
        </Dialog>
      </header>
      {/* /ghost already owns a main landmark; do not nest it in another main. */}
      <div id="site-content" className="site-content" tabIndex={-1}>{children}</div>
      <footer className="site-footer"><span>GHOST</span><span>Pose-tracked squash analysis</span></footer>
    </div>
  );
}
