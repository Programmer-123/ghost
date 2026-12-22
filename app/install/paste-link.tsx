"use client";

// A link in a chat opens in the browser, and on an iPhone that is somewhere other than the Home Screen version. So there
// the message is copied and pasted in here, whole, and the link in it opens as if it had been tapped.

import { useId, useState } from "react";
import { ClipboardPaste } from "lucide-react";
import { Button, Input } from "@/components/ghost/controls";
import { go } from "../coach/use-page";
import { pasted } from "./carry";

export function PasteLink({ label = "Paste a link you were sent", quiet = true }: { label?: string; quiet?: boolean }) {
  const id = useId();
  const [typing, setTyping] = useState(false); // the phone wouldn't hand over what was copied, so they paste it themselves
  const [none, setNone] = useState(false);
  const open = (text: string) => {
    const to = pasted(text);
    setNone(!to);
    if (to) go(to);
  };
  const read = async () => {
    try {
      open(await navigator.clipboard.readText());
    } catch {
      setTyping(true);
      setNone(false);
    }
  };
  return (
    <div className="flex flex-col gap-2.5">
      {typing ? (
        <>
          <label htmlFor={id} className="text-[15px]">
            Hold down in the box, then tap Paste.
          </label>
          <Input id={id} autoFocus autoComplete="off" autoCapitalize="off" spellCheck={false} className="h-14 px-4 text-[16px]" onChange={(e) => (e.target.value.trim() ? open(e.target.value) : setNone(false))} />
        </>
      ) : (
        <Button variant={quiet ? "outline" : "default"} onClick={() => void read()} className="h-14 self-start px-7! max-sm:w-full">
          <ClipboardPaste aria-hidden /> {label}
        </Button>
      )}
      <p role="status" className="text-[14px] leading-relaxed text-(--soft)">
        {none && "There's no Regroove link in that. Hold down on the message in your chat, tap Copy, and try again."}
      </p>
    </div>
  );
}
