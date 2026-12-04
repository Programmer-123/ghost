import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { Button } from "@/components/ui/button";
import styles from "./styles";
import { SwingExposure } from "./swing-exposure";

/** The demo swing the hero's picture is made from, opened at the coach's call. */
const DEMO = "/demo?swing=7178110a0b06-swing-0027";

export function LandingHero() {
  return (
    <section className={styles.hero} aria-labelledby="hero-title">
      <SwingExposure />
      <div className={styles.heroFrame} aria-hidden />
      <div className={styles.heroBody}>
        <p className={styles.label}>Pose-tracked squash analysis</p>
        <h1 id="hero-title">
          See your swing.
          <br />
          Find your <em>edge.</em>
        </h1>
        <p className={styles.heroSub}>
          A squash swing you haven&apos;t played yet: the one fix that matters, shown by your ghost.
        </p>
        <div className={styles.heroActions}>
          <Button nativeButton={false} role="link" render={<Link href={DEMO} />} className={styles.heroCta}>
            See the demo <ArrowRight aria-hidden />
          </Button>
          <Button nativeButton={false} role="link" variant="outline" render={<Link href="/upload" />} className={styles.heroCta}>
            Analyse your swing
          </Button>
        </div>
      </div>
    </section>
  );
}

const STEPS = [
  { title: "Film one swing", text: "One phone, slow motion. Code turns the clip into a 3D skeleton and measures it." },
  { title: "The coach's call", text: "The coach names the one fix that matters most, quoting only what the code measured." },
  { title: "Your ghost", text: "A ghost of you makes that fix beside you, with the ball path PREDICTED for both swings." },
  { title: "The retest", text: "The prediction is written down first. Your next swing on court checks it." },
] as const;

export function HowItWorks() {
  return (
    <section aria-labelledby="how-title">
      <div className={styles.stepsHead}>
        <div>
          <p className={styles.label}>How it works</p>
          <h2 id="how-title">One swing in. One fix out.</h2>
        </div>
        <Link href="/ghost/evidence" className={styles.inlineLink}>
          Was the ghost right? See the evidence <ArrowRight aria-hidden className="size-3.5" />
        </Link>
      </div>
      <ol className={styles.steps}>
        {STEPS.map((step, i) => (
          <li key={step.title} className={styles.step}>
            <span className={styles.stepNo} aria-hidden>
              {String(i + 1).padStart(2, "0")}
            </span>
            <h3>{step.title}</h3>
            <p>{step.text}</p>
          </li>
        ))}
      </ol>
    </section>
  );
}
