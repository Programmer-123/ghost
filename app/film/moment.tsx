"use client";

// Finding one moment in one clip by hand: for a ball the sound missed, and for putting a clip with no sound beside the
// others by picking the same hit in both.

import { useEffect, useRef, useState, type CSSProperties } from "react";
import { ChevronLeft, ChevronRight, Pause, Play } from "lucide-react";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { Label } from "../coach/bits";
import { urlOf } from "../coach/stage";
import { told, wake } from "./together";

const STEPS = [
  ["Back a second", -1, "−1 s"],
  ["Back a little", -0.03, null],
  ["On a little", 0.03, null],
  ["On a second", 1, "+1 s"],
] as const;
const clockOf = (t: number) => `${Math.floor(t / 60)}:${(t % 60).toFixed(2).padStart(5, "0")}`;

export function FindMoment({ file, name, seconds, at, little = 0.03, tall = "max-h-[38svh]", onAt }: { file: File; name: string; seconds: number; at: number; /** How far the small steps go, s. */ little?: number; tall?: string; onAt: (t: number) => void }) {
  const video = useRef<HTMLVideoElement>(null);
  const [long, setLong] = useState(seconds);
  const [playing, setPlaying] = useState(false);
  const [awake, setAwake] = useState(false);
  const want = useRef<number | null>(at);

  // The newest place asked for, one at a time: a phone that is asked to jump while it is jumping does neither.
  useEffect(() => {
    if (!awake) return;
    let stopped = false;
    const follow = async () => {
      while (!stopped) {
        const [v, to] = [video.current, want.current];
        if (v && to !== null) {
          want.current = null;
          v.pause();
          if (Math.abs(v.currentTime - to) > 0.001) {
            const there = told(v, "seeked");
            v.currentTime = to;
            await there;
          }
        } else await new Promise((done) => window.setTimeout(done, 30));
      }
    };
    void follow();
    return () => {
      stopped = true;
    };
  }, [awake]);

  const move = (to: number) => {
    const t = Math.min(Math.max(0, to), Math.max(0, long - 0.03));
    want.current = t;
    onAt(t);
  };
  const toggle = () => {
    const v = video.current;
    if (!v) return;
    if (v.paused) v.play().catch(() => {});
    else v.pause();
  };
  return (
    <div className="flex min-w-0 flex-col gap-2.5">
      <Label>{name}</Label>
      <video
        ref={video}
        src={urlOf(file)}
        muted
        playsInline
        preload="auto"
        disablePictureInPicture
        onLoadedMetadata={(e) => {
          const v = e.currentTarget;
          if (Number.isFinite(v.duration)) setLong(v.duration);
          void wake(v).then(() => setAwake(true));
        }}
        onPlay={() => awake && setPlaying(true)}
        onPause={() => setPlaying(false)}
        onTimeUpdate={(e) => awake && !e.currentTarget.paused && onAt(e.currentTarget.currentTime)}
        onClick={toggle}
        className={cn("block w-full border bg-black object-contain", tall)}
      />
      <div className="flex items-center gap-3">
        <input
          type="range"
          min={0}
          max={long || 1}
          step={0.01}
          value={Math.min(at, long)}
          onChange={(e) => move(Number(e.target.value))}
          aria-label={`Where in ${name.toLowerCase()}`}
          aria-valuetext={clockOf(at)}
          className="ghost-swing-range h-11! flex-1 [&::-webkit-slider-thumb]:mt-3!"
          style={{ "--fill": `${long ? (100 * at) / long : 0}%` } as CSSProperties}
        />
        <span className={cn(mono.value, "w-16 shrink-0 text-right text-[13px] text-(--soft)")}>{clockOf(at)}</span>
      </div>
      <div className="flex justify-between">
        {STEPS.slice(0, 2).map(([words, by, text]) => (
          <Step key={words} words={words} text={text} back onClick={() => move(at + (Math.abs(by) === 1 ? by : Math.sign(by) * little))} />
        ))}
        <Button type="button" variant="outline" aria-label={playing ? "Pause" : "Play"} onClick={toggle} className="h-11 min-w-16 flex-1 p-0!">
          {playing ? <Pause aria-hidden /> : <Play aria-hidden />}
        </Button>
        {STEPS.slice(2).map(([words, by, text]) => (
          <Step key={words} words={words} text={text} onClick={() => move(at + (Math.abs(by) === 1 ? by : Math.sign(by) * little))} />
        ))}
      </div>
    </div>
  );
}

function Step({ words, text, back = false, onClick }: { words: string; text: string | null; back?: boolean; onClick: () => void }) {
  return (
    <Button type="button" variant="outline" aria-label={text ? `${text}. ${words}` : words} title={words} onClick={onClick} className="h-11 min-w-14 flex-1 p-0!">
      {text ?? (back ? <ChevronLeft aria-hidden /> : <ChevronRight aria-hidden />)}
    </Button>
  );
}
