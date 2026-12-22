"use client";

// Answering a player's video from anywhere: find the moment, draw on it, say the one thing, send it. Three steps on
// one screen. The frame and the drawing are kept as they are made, so a phone that reloads the page mid-way loses
// nothing but the video itself.

import { useCallback, useId, useMemo, useState } from "react";
import { ArrowLeft, Send } from "lucide-react";
import { Button } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { DISPLAY, Label, MadeUp, SendBox } from "./bits";
import { BRAND_FILE } from "./brand";
import { FixFields } from "./fix-fields";
import { FIX_IDS, type FixId } from "./fixes";
import { drawReply, fileOf, sendFile } from "./picture";
import { Back } from "./menu";
import { LIMITS, clean, encode, practiceOf, retestOf, retestsOf, type Plan } from "./plan";
import { saidBefore } from "./said";
import { EXAMPLE_SWING } from "./sample";
import { DrawOn, FIT, FindFrame, urlOf, type Clip } from "./stage";
import { dropStill, getStill, isLatest, putStill, type Still } from "./stills";
import { useLink } from "./use-page";
import { useKeptAs, usePhoto, usePicture, useStill } from "./use-stills";
import { planMessage, who } from "./words";

/**
 * The frame doubles as one half of the before and after, where the coach hasn't chosen one: a reply to their first
 * video is the before, and a reply to the re-test is the after. One from the weeks between is neither.
 */
async function keepForCard(plan: Plan, still: Still) {
  const clear = { ...still, marks: [] };
  if (retestOf(plan)) {
    const [old, retests] = [await getStill(plan.id, "after"), retestsOf(plan)];
    if (!old || !isLatest(old, retests)) await putStill(plan.id, "after", { ...clear, of: retests.at(-1)?.at });
  } else if (practiceOf(plan).length === 0) await putStill(plan.id, "before", clear);
}

/** The words typed so far, kept in this tab until the reply is made: opening a video can make a phone load the page
 *  again. They only come back to the plan they were typed over. */
const DRAFT = "ghost.coach.reply.v1";
type Words = { fix: FixId | null; cue: string; drill: string };
const wordsOf = ({ fix, cue, drill }: Words): Words => ({ fix, cue, drill });
function typed(plan: Plan): Words {
  try {
    const d = JSON.parse(window.sessionStorage.getItem(DRAFT) ?? "null") as ({ id: string; was: string } & Record<string, unknown>) | null;
    if (d && d.id === plan.id && d.was === JSON.stringify(wordsOf(plan))) return { fix: FIX_IDS.find((f) => f === d.fix) ?? null, cue: clean(d.cue, LIMITS.cue), drill: clean(d.drill, LIMITS.drill) };
  } catch {
    // Nothing kept, so the plan's own words are where they start.
  }
  return wordsOf(plan);
}
function keepTyped(plan: Plan, words: Words | null) {
  try {
    if (words) window.sessionStorage.setItem(DRAFT, JSON.stringify({ id: plan.id, was: JSON.stringify(wordsOf(plan)), ...words }));
    else window.sessionStorage.removeItem(DRAFT);
  } catch {
    // A browser that won't keep it loses only what was typed since the page loaded.
  }
}

export function Reply({ plan, plans, onPlan }: { plan: Plan; /** Everybody on this phone, for what the coach has said before. */ plans: readonly Plan[]; onPlan: (p: Plan) => void }) {
  const [still, setStill] = useStill(plan.id, "reply");
  const [clip, setClip] = useState<Clip | null>(null); // their video, so another frame doesn't mean opening it again
  const [fix, setFix] = useState(() => typed(plan));
  const [missing, setMissing] = useState<string | null>(null);
  const [ready, setReady] = useState(false);
  const ids = { cue: useId(), drill: useId() };
  const said = useMemo(() => saidBefore(plans, plan), [plans, plan]);
  useKeptAs(plan.id, "reply", still);
  if (still === undefined) return null;

  const again = () => {
    setStill(null);
    setReady(false);
    void dropStill(plan.id, "reply");
  };
  const save = () => {
    const cue = clean(fix.cue, LIMITS.cue);
    if (!cue) {
      setMissing(ids.cue);
      document.getElementById(ids.cue)?.focus();
      return;
    }
    onPlan({ ...plan, fix: plan.aim.on === "court" ? fix.fix : null, cue, drill: clean(fix.drill, LIMITS.drill) });
    keepTyped(plan, null);
    if (still) void keepForCard(plan, still);
    setReady(true);
    window.scrollTo(0, 0);
  };
  const step = !still ? 0 : ready ? 2 : 1;
  return (
    <div className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-6 px-(--ghost-gutter) pt-2 pb-12">
      <header className="flex flex-col gap-2">
        {ready ? (
          <button type="button" onClick={() => setReady(false)} className="ghost-inlineLink self-start">
            <ArrowLeft aria-hidden className="size-4" /> Drawing
          </button>
        ) : (
          <Back href={`#/p/${plan.id}`}>{who(plan)}</Back>
        )}
        <h1 className={cn(DISPLAY, "text-[clamp(34px,9.4vw,56px)] leading-none text-balance")}>{["Find the moment.", "Draw on it.", "Send it back."][step]}</h1>
      </header>

      {!still && (
        <FindFrame
          action="Draw on this"
          from={clip}
          example={plan.sample ? EXAMPLE_SWING : undefined}
          onKeep={(s, from) => {
            setStill(s);
            setClip(from);
          }}
        />
      )}

      {still && !ready && (
        <div className="grid grid-cols-[minmax(0,1fr)] gap-10 lg:grid-cols-2 lg:gap-x-20">
          <DrawOn still={still} onStill={(next) => setStill((s) => (s ? next(s) : s))} />
          <div className="flex min-w-0 flex-col gap-6">
            <FixFields
              aim={plan.aim}
              fix={fix}
              onFix={(f) => {
                const words = { ...fix, ...f };
                setFix(words);
                keepTyped(plan, words);
                setMissing(null);
              }}
              ids={ids}
              missing={missing}
              tucked
              said={said}
            />
            <div className="flex gap-2.5">
              <Button type="button" onClick={save} className="h-14 flex-1 max-[359px]:px-2!">
                Make the reply
              </Button>
              <Button type="button" variant="outline" onClick={again} className="h-14">
                Another frame
              </Button>
            </div>
          </div>
        </div>
      )}

      {still && ready && <SendReply plan={plan} still={still} />}
    </div>
  );
}

function SendReply({ plan, still }: { plan: Plan; still: Still }) {
  const link = useLink();
  const photo = usePhoto(Boolean(plan.by));
  const make = useCallback(async () => (photo === undefined ? null : fileOf(await drawReply(plan, still, photo), `${BRAND_FILE}-reply`, true)), [plan, still, photo]);
  const file = usePicture(make);
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-10 lg:grid-cols-2 lg:gap-x-20">
      <div className={cn("flex flex-col gap-3", FIT)}>
        {file ? (
          // eslint-disable-next-line @next/next/no-img-element -- drawn on this phone, which no server can resize
          <img src={urlOf(file)} alt={`Your reply to ${who(plan)}: their swing with your drawing on it, and "${plan.cue}"`} className="w-full border" />
        ) : (
          <div role="status" className="grid aspect-4/5 place-items-center border">
            <Label>Making the picture</Label>
          </div>
        )}
        {plan.sample && <MadeUp />}
      </div>
      <div className="flex min-w-0 flex-col gap-9">
        <section className="flex flex-col gap-3.5">
          <h2 className="text-[21px] leading-tight">1. Send the picture</h2>
          <Button type="button" disabled={!file} onClick={() => file && sendFile(file)} className="h-14 max-sm:w-full sm:self-start sm:px-7!">
            <Send aria-hidden /> Send the picture
          </Button>
          <p className="text-[14px] leading-relaxed text-(--soft)">More to say? Add a voice note in the same chat.</p>
        </section>
        <section className="flex flex-col gap-3.5">
          <h2 className="text-[21px] leading-tight">2. Send the plan</h2>
          <SendBox text={planMessage(plan, link("plan", encode(plan)))} label="Send the plan" />
        </section>
      </div>
    </div>
  );
}
