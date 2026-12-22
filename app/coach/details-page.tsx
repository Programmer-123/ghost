"use client";

// What a coach says about themselves, once, for everything they send: the name players know them by, a line under it, a
// photo or the club's badge, and how to reach them. All of it goes on reports and pictures. A link has the name, the
// number and the booking page and no more, because anyone could change it to show another club or another face.

import { useCallback, useId, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { Camera, Trash2 } from "lucide-react";
import { Segment, Segments } from "@/components/ghost/blocks";
import { Button, Input } from "@/components/ghost/controls";
import { cn } from "@/lib/utils";
import { useKeep } from "../keep/client";
import { DISPLAY, Label, LinkButton } from "./bits";
import { Reach, canReach } from "./by";
import { typedBook, typedPhone, type Details } from "./details";
import { FIELD, Field, needWords } from "./fix-fields";
import { SQUARE, filling, panBy } from "./frame";
import { Back } from "./menu";
import { openPhoto, squareOf, type Picked } from "./photo";
import { LIMITS, clean, inOtherNames, putDetails, yourName, type Store } from "./plan";
import { Stage, Zoom, forget, spot, urlOf } from "./stage";
import { dropPhoto, putPhoto } from "./stills";
import { go } from "./use-page";
import { useMade, usePhoto } from "./use-stills";

const SMALL = "text-[14px] leading-relaxed text-pretty text-(--soft)";

/** What they save goes on the players as they are by then: a count can come in while this is open. */
type Save = (s: (was: Store) => Store) => void;

export function DetailsScreen({ store, back, onStore }: { store: Store; /** Where they came from, and go back to. */ back: string; onStore: Save }) {
  const photo = usePhoto();
  return photo !== undefined && <Form store={store} photo={photo} back={back} onStore={onStore} />;
}

function Form({ store, photo, back, onStore }: { store: Store; photo: Blob | null; back: string; onStore: Save }) {
  const signed = useKeep().signed;
  const [mine] = useState(() => ({ ...store, coach: yourName(store) }));
  const [d, setD] = useState({ name: mine.coach, line: mine.by?.line ?? "", phone: mine.by?.phone ? `+${mine.by.phone}` : "", book: mine.by?.book ?? "" });
  const [picked, setPicked] = useState<Picked | null>(null);
  const [off, setOff] = useState(false); // the photo that was there, taken off
  const [unread, setUnread] = useState(false);
  const [missing, setMissing] = useState<string | null>(null);
  const [all, setAll] = useState(false);
  const [sure, setSure] = useState(false);
  const [busy, setBusy] = useState(false);
  const file = useRef<HTMLInputElement>(null);
  const ids = { name: useId(), line: useId(), phone: useId(), book: useId() };

  const make = useCallback(async () => (picked ? squareOf(picked) : null), [picked]);
  const { made } = useMade(make);
  const face = picked ? made : off ? null : photo;

  const name = clean(d.name, LIMITS.coach);
  const [phone, book] = [typedPhone(d.phone), typedBook(d.book)];
  const line = clean(d.line, LIMITS.line);
  const by: Details = { ...(line ? { line } : {}), ...(phone.value ? { phone: phone.value } : {}), ...(book.value ? { book: book.value } : {}) };
  const others = inOtherNames(mine);
  const renamed = Boolean(mine.coach) && name !== mine.coach && mine.plans.some((p) => !p.sample);
  const some = Boolean(store.coach || store.by || photo);

  const set = (patch: Partial<typeof d>) => {
    setD({ ...d, ...patch });
    setMissing(null);
  };
  const open = async (chosen: File | undefined) => {
    if (!chosen) return;
    const next = await openPhoto(chosen, urlOf(chosen));
    setUnread(!next);
    if (!next) return forget(chosen);
    if (picked) forget(picked.file);
    setPicked(next);
  };
  const takeOff = () => {
    if (picked) forget(picked.file);
    setPicked(null);
    setOff(true);
    setUnread(false);
  };
  const save = async (e: FormEvent) => {
    e.preventDefault();
    const wrong = phone.trouble ? ids.phone : book.trouble ? ids.book : null;
    setMissing(wrong);
    if (wrong) return document.getElementById(wrong)?.focus();
    setBusy(true);
    const square = picked && (await squareOf(picked));
    if (square) await putPhoto(square);
    else if (off) await dropPhoto();
    onStore((was) => putDetails({ ...was, coach: yourName(was) }, name, by, all));
    go(back);
  };
  const remove = async () => {
    if (!sure) return setSure(true);
    await dropPhoto();
    onStore((was) => ({ ...putDetails({ ...was, coach: yourName(was) }, "", {}), was: undefined }));
    go("/players");
  };
  const wrong = (id: string) => (missing === id ? { "aria-invalid": true, "aria-describedby": `${id}-need` } : {});

  return (
    <form onSubmit={(e) => void save(e)} noValidate className="mx-auto flex w-full max-w-[1240px] flex-1 flex-col gap-9 px-(--ghost-gutter) pt-2">
      <header className="flex flex-col gap-3">
        <Back href={`#${back}`}>{back.endsWith("/report") ? "Report" : back.endsWith("/result") ? "Result" : "Players"}</Back>
        <h1 className={cn(DISPLAY, "text-[clamp(40px,11vw,60px)] leading-none text-balance")}>Your details.</h1>
        <p className="max-w-[36em] text-[16px] leading-relaxed text-pretty text-(--soft)">These go on what you send your players. Fill in as much as you like.</p>
      </header>

      <div className="grid grid-cols-[minmax(0,1fr)] gap-10 lg:grid-cols-2 lg:gap-x-20">
        <div className="flex min-w-0 flex-col gap-7">
          <Field id={ids.name} label="Your name, as they know you">
            <Input id={ids.name} value={d.name} maxLength={LIMITS.coach} autoComplete="name" autoCapitalize="words" className={FIELD} onChange={(e) => set({ name: e.target.value })} />
            {renamed && <p role="status" className={SMALL}>Your players get the {name ? "new name" : "change"} with the next link you send. The links they have still work.</p>}
          </Field>
          {others.players > 0 && (
            <label className="flex min-h-11 cursor-pointer items-center gap-3 text-[15px] leading-snug">
              <input type="checkbox" checked={all} onChange={(e) => setAll(e.target.checked)} className="size-4 shrink-0 accent-(--foreground)" />
              <span className="wrap-anywhere">{`${others.players === 1 ? "1 player" : `${others.players} players`} here came from ${others.names.join(" and ")}. That's me too.`}</span>
            </label>
          )}
          <Field id={ids.line} label="A line under it">
            <Input id={ids.line} value={d.line} maxLength={LIMITS.line} autoComplete="organization-title" placeholder="Head coach, your club" className={FIELD} onChange={(e) => set({ line: e.target.value })} />
          </Field>

          <section aria-label="Your photo or badge" className="flex flex-col gap-3">
            <Label>Photo or club badge</Label>
            <input ref={file} type="file" accept="image/*" className="sr-only" tabIndex={-1} aria-hidden onClick={(e) => (e.currentTarget.value = "")} onChange={(e) => void open(e.target.files?.[0])} />
            {picked && <Crop picked={picked} onPicked={setPicked} />}
            <div className="flex flex-wrap gap-2.5">
              <Button variant="outline" onClick={() => file.current?.click()}>
                <Camera aria-hidden /> {face || picked ? "Change it" : "Choose a picture"}
              </Button>
              {(picked || (photo && !off)) && (
                <Button variant="ghost" onClick={takeOff}>
                  Take it off
                </Button>
              )}
            </div>
            {unread && (
              <p role="alert" className="text-[13.5px] text-destructive">
                That picture wouldn&apos;t open. Try a photo, or a screenshot of the badge.
              </p>
            )}
            <p className={SMALL}>It goes on your reports and pictures, and is {signed ? "saved with your players" : "kept on this phone only"}.</p>
          </section>

          <Field id={ids.phone} label="WhatsApp number">
            <Input id={ids.phone} type="tel" value={d.phone} maxLength={32} autoComplete="tel" placeholder="+44 7700 900123" className={FIELD} onChange={(e) => set({ phone: e.target.value })} {...wrong(ids.phone)} />
            {needWords(missing, ids.phone, phone.trouble)}
          </Field>
          <Field id={ids.book} label="Booking page">
            <Input id={ids.book} type="url" inputMode="url" value={d.book} maxLength={400} autoComplete="url" autoCapitalize="none" spellCheck={false} placeholder="yourclub.co.uk/lessons" className={FIELD} onChange={(e) => set({ book: e.target.value })} {...wrong(ids.book)} />
            {needWords(missing, ids.book, book.trouble)}
          </Field>
          <p className={SMALL}>Your number and booking page go to every player you send a link or a report to, and to anyone they pass it on to.</p>
        </div>

        <section aria-label="What a player sees on a report" className="flex min-w-0 flex-col gap-3 lg:sticky lg:top-24 lg:self-start">
          <Label>What a player sees on a report</Label>
          <div className="ghost-hud relative flex flex-col gap-6 p-5 sm:p-7">
            <div className="flex min-w-0 items-center gap-4">
              {face && (
                // eslint-disable-next-line @next/next/no-img-element -- a picture from the coach's own phone, which no server can resize
                <img src={urlOf(face)} alt="Your photo or badge" className="size-20 shrink-0 sm:size-24" />
              )}
              <div className="flex min-w-0 flex-col gap-1">
                <p className={cn("leading-tight wrap-anywhere", name.length > 20 ? "text-[17px] sm:text-[22px]" : "text-[22px]")}>{name || "Your coach"}</p>
                {line && <p className="text-[15px] leading-snug text-(--soft) wrap-anywhere">{line}</p>}
              </div>
            </div>
            {canReach({ by }) ? <Reach plan={{ coach: name, by }} /> : <p className={SMALL}>Add a number or a booking page, and they get a button for it.</p>}
          </div>
          <p className={SMALL}>Your line and photo go on reports and pictures. A link has only your name and the buttons.{canReach({ by }) && " Try them here before you save."}</p>
        </section>
      </div>

      {some && (
        <div className="flex flex-col gap-1 border-t pt-4">
          <Button variant="ghost" className="self-start px-0!" onBlur={() => setSure(false)} onClick={() => void remove()}>
            <Trash2 aria-hidden /> {sure ? "Tap again to remove" : "Remove my details"}
          </Button>
          <p role="status" className={SMALL}>
            {sure && `Your name, photo and all the rest go from ${signed ? "every phone you use" : "this phone"}. Links and reports you've sent still have them.`}
          </p>
        </div>
      )}

      <div className="sticky bottom-0 z-10 -mx-(--ghost-gutter) mt-auto flex gap-2.5 border-t bg-black px-(--ghost-gutter) pt-3 pb-[max(12px,env(safe-area-inset-bottom))]">
        <Button type="submit" disabled={busy} className="h-14 flex-1 text-[12px]! sm:max-w-sm">
          Save
        </Button>
        <LinkButton variant="outline" href={`#${back}`} className="h-14">
          Cancel
        </LinkButton>
      </div>
    </form>
  );
}

/** Moving and sizing the picture in its square, and what goes behind a badge. */
function Crop({ picked, onPicked }: { picked: Picked; onPicked: (next: (p: Picked | null) => Picked | null) => void }) {
  const { file, size, view, seeThrough, behind } = picked;
  const onView = useCallback((next: (v: Picked["view"]) => Picked["view"]) => onPicked((p) => p && { ...p, view: next(p.view) }), [onPicked]);
  const nudge = (e: KeyboardEvent) => {
    const by = ({ ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] } as Record<string, [number, number]>)[e.key];
    if (!by) return;
    e.preventDefault();
    onView((v) => panBy(v, size, by[0] / 25, by[1] / 25, SQUARE));
  };
  const edges = seeThrough || view.zoom < filling(size, SQUARE) - 0.001;
  return (
    <div className="flex max-w-[320px] flex-col gap-3">
      <div role="group" aria-label="Your picture in its square. Move it with the arrow keys" tabIndex={0} onKeyDown={nudge}>
        <Stage size={size} view={view} onView={onView} label="Drag to move it, pinch to size it" win={SQUARE}>
          <span aria-hidden className="absolute inset-0" style={{ background: behind }} />
          {/* eslint-disable-next-line @next/next/no-img-element -- as above */}
          <img src={urlOf(file)} alt="" draggable={false} className="absolute max-w-none" style={spot(view, size, SQUARE)} />
        </Stage>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Zoom size={size} onView={onView} win={SQUARE} />
        {edges && (
          <Segments aria-label="What goes behind it">
            {(["black", "white"] as const).map((b) => (
              <Segment key={b} pressed={behind === b} onClick={() => onPicked((p) => p && { ...p, behind: b })}>
                {b}
              </Segment>
            ))}
          </Segments>
        )}
      </div>
    </div>
  );
}
