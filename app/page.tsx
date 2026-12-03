import type { Metadata } from "next";
import { HowItWorks, LandingHero } from "@/components/ghost/landing";

export const metadata: Metadata = {
  title: "GHOST · See your swing. Find your edge.",
  description: "A squash swing you haven't played yet: the one fix that matters, shown by your ghost.",
};

export default function Home() {
  return (
    <main>
      <LandingHero />
      <HowItWorks />
    </main>
  );
}
