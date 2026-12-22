"use client";

// "Send a clip": open a video, talk over it, see it, send it. The picker, the working screen (studio.tsx), and the clip
// ready to go. Nothing here is uploaded or kept by the page. The last clip stays in this tab's memory until the page is
// closed, so a tap on the wrong thing doesn't cost a coach what they've just said.

import { useEffect, useId, useState, type ReactNode } from "react";
import { Download, RotateCcw, Send } from "lucide-react";
import { Button, asButton } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { useWakeLock } from "../ghost/target/on-court";
import { DISPLAY, Label, MadeUp } from "../coach/bits";
import { BRAND_FILE } from "../coach/brand";
import { Back } from "../coach/menu";
import { faces, sendFile, shares, type Faces } from "../coach/picture";
import type { Plan } from "../coach/plan";
import { forget, urlOf } from "../coach/stage";
import { day, who } from "../coach/words";
import { endedWords, fileName, sizeWords } from "./clip";
import { Studio, type Open } from "./studio";
import { canMake, type Take } from "./take";

/** A finished clip, and the video as it was before it began, for doing it again. */
type Finished = { file: File; take: Take; left: Open };
/** The last clip made since the page was opened, and who it was for. */
let held: { id: string; clip: Finished } | null = null;

type Props = {
  /** Who it's for, when they're set up. */
  plan: Plan | null;
  /** The coach's name, as this phone has it. */
  coach: string;
  back: { href: string; label: string };
};

export function ClipPage({ plan, coach, back }: Props) {
  const id = plan?.id ?? "";
  const name = plan ? who(plan) : null;
  const [look, setLook] = useState<Faces | null>(null);
  const [step, setStep] = useState<"pick" | "work" | "done">("pick");
  const [open, setOpen] = useState<Open | null>(null);
  const [cant, setCant] = useState(false);
  const [words] = useState({ cue: plan?.cue ?? "", coach: plan?.coach || coach, mock: plan?.sample });
  const [clip, setClip] = useState<Finished | null>(() => (held?.id === id ? held.clip : null));
  useWakeLock(step === "work");
  useEffect(() => {
    let here = true;
    void faces().then((f) => here && setLook(f));
    return () => {
      here = false;
    };
  }, []);
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [step]);

  const work = (next: Open) => {
    setCant(false);
    setOpen(next);
    setStep("work");
  };
  const finish = (take: Take, left: Open) => {
    if (clip) forget(clip.file);
    const next = { file: new File([take.blob], fileName(BRAND_FILE, day(Date.now())), { type: "video/mp4" }), take, left };
    held = { id, clip: next };
    setClip(next);
    setStep("done");
  };

  if (step === "work" && open && look) {
    return (
      <Studio
        open={open}
        words={words}
        name={name}
        faces={look}
        onTake={finish}
        onClose={() => setStep(clip?.left.file === open.file ? "done" : "pick")}
        onCant={() => {
          setCant(true);
          setStep("pick");
        }}
      />
    );
  }

  const done = step === "done" ? clip : null;
  return (
    <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-7 px-(--ghost-gutter) pt-2 pb-12">
      <header className="flex flex-col gap-2">
        <Back href={back.href}>{back.label}</Back>
        <h1 className={cn(DISPLAY, "text-[clamp(40px,11vw,64px)] leading-[0.98] text-balance wrap-anywhere")}>{done ? (name ? `Send it to ${name}.` : "Ready to send.") : name ? `Send ${name} a clip.` : "Send a clip."}</h1>
      </header>
      {done ? (
        <Done clip={done} onAgain={() => work(done.left)} />
      ) : (
        <div className="flex max-w-[34em] flex-col gap-7">
          <p className="text-[17px] leading-relaxed text-pretty text-(--soft)">Open their video and talk over it, as you would beside them. Slow it, stop it and draw on it. It goes to them as a normal video.</p>
          {cant && (
            <p role="alert" className="border-l border-destructive pl-4 text-[15.5px] leading-relaxed text-pretty">
              This browser can&apos;t open that video. Try it on your phone, or a copy that has been sent on WhatsApp.
            </p>
          )}
          <Pick onFile={(file) => work({ file, at: 0, strokes: [] })}>
            {clip && (
              <Button variant="outline" onClick={() => setStep("done")} className="h-14 px-7!">
                Back to your last clip
              </Button>
            )}
          </Pick>
          <p className="text-[14.5px] leading-relaxed text-pretty text-(--soft)">Your voice is recorded only between record and stop. The clip is made on this phone and nothing is uploaded.</p>
        </div>
      )}
      {plan?.sample && <MadeUp className="max-w-[34em]" />}
    </div>
  );
}

/** The way in: one video. A browser that can't make a clip says so here, before anybody has said anything into it. */
function Pick({ onFile, children }: { onFile: (f: File) => void; children: ReactNode }) {
  const id = useId();
  const [able] = useState(canMake);
  if (!able) return <p className="border-l border-(--line-strong) pl-4 text-[16px] leading-relaxed text-pretty">This browser can&apos;t make a video that plays on every phone. Open this page in Safari on an iPhone, or in Chrome.</p>;
  return (
    <div className="flex flex-col gap-2.5 sm:flex-row">
      <input
        id={id}
        type="file"
        accept="video/*"
        onChange={(e) => {
          const file = e.target.files?.[0];
          e.target.value = ""; // so the same one can be chosen twice
          if (file) onFile(file);
        }}
        className="peer sr-only"
      />
      <label htmlFor={id} {...asButton("default", "h-14 cursor-pointer px-7! peer-focus-visible:outline peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-foreground")}>
        Choose a video
      </label>
      {children}
    </div>
  );
}

function Done({ clip: { file, take }, onAgain }: { clip: Finished; onAgain: () => void }) {
  const [phone] = useState(() => shares([file]));
  const note = endedWords(take.why, take.voice, take.cut);
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-6 lg:grid-cols-[minmax(0,1.7fr)_minmax(300px,1fr)] lg:gap-x-20">
      <video
        src={urlOf(file)}
        poster={take.poster ? urlOf(take.poster) : undefined}
        controls
        playsInline
        preload="metadata"
        aria-label="Your clip"
        className="mx-auto max-h-[56svh] max-w-full border bg-black lg:mx-0 lg:max-h-[calc(100svh-230px)]"
        style={{ aspectRatio: `${take.size.w} / ${take.size.h}` }}
      />
      <div className="flex min-w-0 flex-col gap-4">
        {note && (
          <p role="status" className="border-l border-(--line-strong) pl-4 text-[15.5px] leading-relaxed text-pretty">
            {note}
          </p>
        )}
        <Label>{sizeWords(take.ms, file.size)}</Label>
        <div className="flex flex-col gap-2.5">
          <Button onClick={() => void sendFile(file)} className="h-14">
            {phone ? <Send aria-hidden /> : <Download aria-hidden />} {phone ? "Send it" : "Save the video"}
          </Button>
          <Button variant="outline" onClick={onAgain} className="h-14">
            <RotateCcw aria-hidden /> Do it again
          </Button>
        </div>
        <p className="text-[14.5px] leading-relaxed text-pretty text-(--soft)">{phone ? "Pick the chat you want it in." : "Then drop it into a chat."} The page doesn&apos;t keep it, so send it or save it before you close this.</p>
      </div>
    </div>
  );
}
