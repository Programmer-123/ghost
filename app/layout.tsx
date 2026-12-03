import type { Metadata } from "next";
import localFont from "next/font/local";
import { SiteShell } from "@/components/layout/site-shell";
import "./globals.css";
import "@/components/ghost/ghost.css";
import "@/components/layout/site-shell.css";

// The Afterimage look's three faces, all OFL and served from this site (licences beside the files):
// Sora for words and big numerals, DM Mono for read-outs and labels, Instrument Serif for the coach's voice.
const sora = localFont({ src: "../public/ghost/fonts/sora-latin.woff2", weight: "100 800", variable: "--ghost-body", display: "swap" });
const mono = localFont({
  src: [
    { path: "../public/ghost/fonts/dm-mono-latin-400.woff2", weight: "400", style: "normal" },
    { path: "../public/ghost/fonts/dm-mono-latin-500.woff2", weight: "500", style: "normal" },
  ],
  variable: "--ghost-mono",
  display: "swap",
});
const serif = localFont({
  src: [
    { path: "../public/ghost/fonts/instrument-serif-latin-400.woff2", weight: "400", style: "normal" },
    { path: "../public/ghost/fonts/instrument-serif-latin-400-italic.woff2", weight: "400", style: "italic" },
  ],
  variable: "--ghost-serif",
  display: "swap",
});

export const metadata: Metadata = {
  title: "GHOST · Swing coach",
  description: "See a squash swing you haven't played yet.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${sora.variable} ${mono.variable} ${serif.variable} h-full antialiased`}
    >
      <body className="min-h-full flex flex-col"><SiteShell>{children}</SiteShell></body>
    </html>
  );
}

