"use client";

// The coach's account: saving their players with a passkey, signing in on another phone, and everything they can do with
// what is saved. There is no email and no password, so the page says plainly what opens their players and what doesn't.

import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Check, Copy, Download, Plus, Send, Trash2 } from "lucide-react";
import { Summary } from "@/components/ghost/blocks";
import { Button } from "@/components/ghost/controls";
import { mono } from "@/components/ghost/mono";
import { cn } from "@/lib/utils";
import { DISPLAY, Label, LinkButton } from "../coach/bits";
import { BRAND, BRAND_FILE } from "../coach/brand";
import { Back } from "../coach/menu";
import { sendFile } from "../coach/picture";
import { DAY_MS, EMPTY_STORE, parseStore, type Store } from "../coach/plan";
import { qrOf } from "../coach/qr";
import { dropPhoto, dropStills } from "../coach/stills";
import { Code } from "../coach/team";
import { go, swap, useCanShare, usePlayers } from "../coach/use-page";
import { day } from "../coach/words";
import { LOOSE, dropBodies } from "../swing/store";
import type { Way } from "./api";
import { keeper, useKeep } from "./client";
import type { Engine, EngineTrouble } from "./engine";
import { random, readSecret } from "./lock";
import { POSTING } from "./on";
import { PasskeyTrouble, askPasskey, canPasskey, makePasskey } from "./passkey";
import { TROUBLE_WORDS, clockTime, isSaved, savedWords, tappedWords } from "./words";

type Bytes = Uint8Array<ArrayBuffer>;

const real = (s: Store) => s.plans.filter((p) => !p.sample).length;
const people = (n: number) => (n === 1 ? "1 player" : `${n} players`);
const linkOf = (what: "key" | "add", secret: string) => `${window.location.origin}${window.location.pathname}#${what}=${secret}`;
/** Browsers without these can't open what another one locked. */
const oldBrowser = () => typeof DecompressionStream !== "function" || !window.crypto?.subtle || !window.indexedDB;

const troubleOf = (e: unknown): EngineTrouble | null => {
  const why = (e as { why?: string } | null)?.why;
  return why && why in TROUBLE_WORDS ? (why as EngineTrouble) : null;
};
const NO_PASSKEY = "This browser can't open players with a passkey. A spare key does the same job: a private link that only you keep.";
function wordsFor(e: unknown): string {
  if (e instanceof PasskeyTrouble) return e.why === "can't" ? NO_PASSKEY : "That was closed, or there's no passkey for this page here. Nothing has changed.";
  const why = troubleOf(e);
  return tappedWords(why ?? (navigator.onLine ? "later" : "offline"));
}

/** Marks <html> with data-only-here, so a newer release waits instead of reloading this away (site/offline/page.ts): a key
 *  that is shown once, or a passkey made and not used yet, is only on this page. */
let holding = 0;
function useHold(on: boolean) {
  useEffect(() => {
    if (!on) return;
    const count = (by: number) => document.documentElement.toggleAttribute("data-only-here", (holding += by) > 0);
    count(1);
    return () => void count(-1);
  }, [on]);
}

/** One thing at a time, with what is happening and what went wrong. */
function useDoing() {
  const [doing, setDoing] = useState("");
  useHold(Boolean(doing));
  const [trouble, setTrouble] = useState("");
  const run = async (what: string, work: (e: Engine) => Promise<void>) => {
    setDoing(what);
    setTrouble("");
    try {
      await work(await keeper());
    } catch (e) {
      setTrouble(wordsFor(e));
    }
    setDoing("");
  };
  return { doing, trouble, setTrouble, run };
}

const Trouble = ({ children }: { children: ReactNode }) =>
  children ? (
    <p role="alert" className="max-w-[40em] border-l border-destructive pl-4 text-[15px] leading-relaxed text-pretty">
      {children}
    </p>
  ) : null;

function Frame({ label, title, back = true, children }: { label: string; title: string; back?: boolean; children: ReactNode }) {
  return (
    <div className="mx-auto w-full max-w-[1240px] flex-1 px-(--ghost-gutter) pt-2 pb-14">
      <div className="flex max-w-[640px] flex-col gap-8">
        <header className="flex flex-col gap-3">
          {back && <Back href="#/players">Players</Back>}
          <Label>{label}</Label>
          <h1 className={cn(DISPLAY, "text-[clamp(40px,11vw,64px)] leading-none text-balance")}>{title}</h1>
        </header>
        {children}
      </div>
    </div>
  );
}
const Words = ({ children }: { children: ReactNode }) => <p className="max-w-[34em] text-[16.5px] leading-relaxed text-pretty text-(--soft)">{children}</p>;

function Facts({ rows }: { rows: [string, string][] }) {
  return (
    <dl className="flex flex-col">
      {rows.map(([k, v]) => (
        <div key={k} className="grid grid-cols-[84px_1fr] items-baseline gap-3 border-t py-3 last:border-b">
          <dt className={cn(mono.label, "text-muted-foreground")}>{k}</dt>
          <dd className="text-[15px] leading-relaxed text-pretty">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

function Section({ title, words, children }: { title: string; words: string; children: ReactNode }) {
  return (
    <section className="flex flex-col gap-4 border-t pt-7">
      <div className="flex flex-col gap-2">
        <h2 className="text-[21px] leading-tight">{title}</h2>
        <p className="max-w-[40em] text-[15px] leading-relaxed text-pretty text-(--soft)">{words}</p>
      </div>
      {children}
    </section>
  );
}

// ---- secrets shown on the screen -----------------------------------------------------------------------------------

/** A private link, with the ways to put it somewhere. Never handed to WhatsApp as the page's other links are. */
function PrivateLink({ link, save, onTaken }: { link: string; /** The name of a file to save it in. */ save?: string; onTaken?: () => void }) {
  const canShare = useCanShare();
  const [copied, setCopied] = useState<boolean | null>(null);
  const box = useRef<HTMLParagraphElement>(null);
  useHold(true);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(link);
      setCopied(true);
    } catch {
      setCopied(false);
      if (box.current) window.getSelection()?.selectAllChildren(box.current);
    }
    onTaken?.();
  };
  return (
    <div className="flex flex-col gap-3">
      <p ref={box} className={cn(mono.value, "border px-4 py-3 text-[13px] leading-relaxed break-all whitespace-normal! select-all")}>
        {link}
      </p>
      <div className="flex flex-wrap gap-2">
        <Button onClick={copy} className="max-sm:flex-1">
          {copied ? <Check aria-hidden /> : <Copy aria-hidden />} {copied ? "Copied" : "Copy"}
        </Button>
        {save ? (
          <Button variant="outline" className="max-sm:flex-1" onClick={() => void sendFile(new File([`${BRAND} spare key. Anyone with this link can open your players, so keep it private.\n\n${link}\n`], `${save}.txt`, { type: "text/plain" })).then(onTaken)}>
            <Download aria-hidden /> Save as a file
          </Button>
        ) : (
          canShare && (
            <Button variant="outline" className="max-sm:flex-1" onClick={() => void navigator.share({ url: link }).catch(() => {})}>
              <Send aria-hidden /> Send it to yourself
            </Button>
          )
        )}
      </div>
      {copied === false && (
        <p role="status" className="text-[13px] text-(--soft)">
          This browser won&apos;t copy for the page. The link is selected: copy it yourself.
        </p>
      )}
    </div>
  );
}

function SpareKey({ secret, onDone }: { secret: string; onDone: () => void }) {
  const [taken, setTaken] = useState(false);
  return (
    <div className="flex flex-col gap-5">
      <PrivateLink link={linkOf("key", secret)} save={`${BRAND_FILE}-spare-key`} onTaken={() => setTaken(true)} />
      <p className="max-w-[40em] text-[15px] leading-relaxed text-pretty">Anyone with this link can open your players. Keep it where only you look: a password manager, a locked note, or on paper at home. It isn&apos;t shown again.</p>
      <Button variant={taken ? "default" : "outline"} disabled={!taken} onClick={onDone} className="h-14 self-start px-7! max-sm:w-full">
        I&apos;ve kept it
      </Button>
    </div>
  );
}

// ---- not signed in ------------------------------------------------------------------------------------------------

function SignIn({ store, onNew }: { store: Store; /** Saved for the first time, with a passkey. */ onNew: () => void }) {
  const { doing, trouble, setTrouble, run } = useDoing();
  const [able, setAble] = useState(true);
  const [again, setAgain] = useState<Bytes | null>(null); // a passkey that needs one more tap to give its secret
  const [empty, setEmpty] = useState(false);
  useHold(Boolean(again));
  const made = useRef<Bytes | null>(null); // so that trying again doesn't make a second passkey
  useEffect(() => {
    void canPasskey().then(setAble);
  }, []);
  const n = real(store);

  const passkey = async (give: () => Promise<Bytes>) => {
    try {
      made.current ??= await give();
      setAgain(null);
    } catch (e) {
      if (!(e instanceof PasskeyTrouble)) throw e;
      if (e.why === "can't") setAble(false);
      if (e.why !== "again" || !e.id) throw e;
      setAgain(e.id);
    }
  };
  const save = (give = () => makePasskey(store.coach)) =>
    run("save", async (e) => {
      await passkey(give);
      if (!made.current) return;
      await e.start("passkey", made.current);
      if (isSaved(e.status())) onNew();
    });
  const saveWithKey = () => run("key", (e) => e.start("spare", random(32))); // and then it is shown
  const signIn = () =>
    run("in", async (e) => {
      const secret = await askPasskey().catch((t) => {
        if (t instanceof PasskeyTrouble && t.why === "can't") setAble(false);
        throw t;
      });
      let master: Bytes;
      try {
        master = await e.look(secret);
      } catch (t) {
        if (troubleOf(t) !== "gone") throw t;
        made.current = secret;
        setEmpty(true);
        return setTrouble("Nothing is saved with that passkey any more.");
      }
      await e.join(master);
      if (!e.status().trouble) go("/players");
    });

  const first = (
    <Button key="save" variant={n || empty ? "default" : "outline"} disabled={Boolean(doing)} onClick={() => void save()} className="h-14 px-7!">
      {doing === "save" ? "One moment" : empty ? "Save them with it" : n ? "Save my players" : "I'm new here"}
    </Button>
  );
  const second = (
    <Button key="in" variant={n || empty ? "outline" : "default"} disabled={Boolean(doing)} onClick={() => void signIn()} className="h-14 px-7!">
      {doing === "in" ? "One moment" : "Sign in"}
    </Button>
  );
  return (
    <Frame label="Your players" title={n ? "On every phone you use." : "Sign in."}>
      <Words>
        {n
          ? `Your ${n === 1 ? "player is" : `${n} players are`} in this browser only. Lose the phone and they go with it. Save them once, and they're on every phone and laptop you sign in on.`
          : "The same players, here too. Sign in the way you did on your last phone or laptop."}
      </Words>
      <div className="flex flex-col gap-3">
        {again ? (
          <Button disabled={Boolean(doing)} onClick={() => void save(() => askPasskey(again))} className="h-14 self-start px-7! max-sm:w-full">
            {doing ? "One moment" : "One more tap to finish"}
          </Button>
        ) : able ? (
          <div className="flex flex-col gap-2.5 sm:flex-row">{n || empty ? [first, second] : [second, first]}</div>
        ) : (
          <Button disabled={Boolean(doing)} onClick={() => void saveWithKey()} className="h-14 self-start px-7! max-sm:w-full">
            {doing ? "One moment" : "Save them with a spare key"}
          </Button>
        )}
        {again && !trouble && <p className="text-[14px] leading-relaxed text-(--soft)">Your passkey is made. Use it once and your players are saved.</p>}
        <Trouble>{trouble || (able ? "" : NO_PASSKEY)}</Trouble>
        {n > 0 && able && !again && <p className="text-[14px] leading-relaxed text-(--soft)">Saved some on another phone already? Sign in, and the {n === 1 ? "one" : "ones"} here join them.</p>}
        {n === 0 && <p className="text-[14px] leading-relaxed text-(--soft)">Have a spare key? Open that link here. Or on the other phone, tap Saved at the top, then Add a phone or laptop.</p>}
      </div>
      <Facts
        rows={[
          ["Passkey", "Your face, your fingerprint, or the code you unlock with. No email, and no password to remember."],
          ["Locked", "Everything is locked on this device before it's sent. We can't read a name, a count or a picture, and nor can anyone who breaks in."],
          ...(POSTING ? ([["Counts", "When a player finishes one on their own phone, it comes to you by itself. No link to open."]] as [string, string][]) : []),
          ["Videos", "Never sent. They stay on the phone you open them on."],
          ["Lost phone", "Your Apple or Google account brings the passkey back on your next phone. A spare key works without either."],
        ]}
      />
      {able && n > 0 && (
        <Button variant="ghost" disabled={Boolean(doing)} onClick={() => void saveWithKey()} className="self-start px-0!">
          Use a spare key instead of a passkey
        </Button>
      )}
    </Frame>
  );
}

// ---- signed in ----------------------------------------------------------------------------------------------------

function Status({ store, now }: { store: Store; now: number }) {
  const keep = useKeep();
  const n = real(store);
  const lines = [keep.trouble && TROUBLE_WORDS[keep.trouble], keep.pictures > 0 && !keep.trouble && `${keep.pictures === 1 ? "1 picture is" : `${keep.pictures} pictures are`} still on the way.`, keep.shutting && "Your other devices are being shut out. It carries on by itself."].filter(Boolean);
  return (
    <div role="status" className="flex flex-col gap-2">
      <p className="text-[16.5px] leading-relaxed">
        {people(n)}. {keep.trouble !== "gone" && keep.at !== null && `${keep.trouble || keep.owed ? "Last saved" : "Saved"} ${savedWords(keep.at, now)}.`}
      </p>
      {lines.map((l) => (
        <p key={String(l)} className="max-w-[40em] text-[15px] leading-relaxed text-pretty text-(--soft)">
          {l}
        </p>
      ))}
    </div>
  );
}

function AddDevice() {
  const { doing, trouble, run } = useDoing();
  const [made, setMade] = useState<{ link: string; until: number } | null>(null);
  const [over, setOver] = useState(false);
  useEffect(() => {
    if (!made) return;
    const timer = window.setTimeout(() => setOver(true), made.until - Date.now());
    return () => window.clearTimeout(timer);
  }, [made]);
  const squares = useMemo(() => (made ? qrOf(made.link) : null), [made]);
  const make = () =>
    run("add", async (e) => {
      const secret = await e.newSecret("device");
      setOver(false);
      setMade({ link: linkOf("add", secret), until: Date.now() + 600_000 });
    });
  return (
    <Section title="Another phone or laptop" words="With the same Apple or Google account, open this page there and tap Sign in. For any other, make a link here and open it there.">
      {made && !over ? (
        <div className="flex flex-col gap-5">
          {squares && <Code squares={squares} label="A code that signs in another of your devices" />}
          <PrivateLink link={made.link} />
          <p className="text-[14px] leading-relaxed text-(--soft)">For your own devices only. It works once, until {clockTime(made.until)}.</p>
        </div>
      ) : (
        <Button variant="outline" disabled={Boolean(doing)} onClick={() => void make()} className="self-start max-sm:w-full">
          <Plus aria-hidden /> {doing ? "One moment" : over ? "Make another link" : "Add a phone or laptop"}
        </Button>
      )}
      {over && <p className="text-[14px] text-(--soft)">That link has run out.</p>}
      <Trouble>{trouble}</Trouble>
    </Section>
  );
}

const WAY_WORDS: Record<Way["kind"], string> = { passkey: "Passkey", spare: "Spare key", device: "Link" };
function Ways({ store }: { store: Store }) {
  const { doing, trouble, run } = useDoing();
  const [ways, setWays] = useState<Way[] | null>(null);
  const [spare, setSpare] = useState<string | null>(null);
  const [sure, setSure] = useState<string | null>(null);
  const [able, setAble] = useState(false);
  const load = async (e: Engine) => setWays((await e.ways()).filter((w) => w.kind !== "device"));
  const { trouble: wrong, shutting } = useKeep();
  const up = wrong === null && !shutting; // asked again when the signal is back
  useEffect(() => {
    if (up) void keeper().then(load).catch(() => {});
  }, [up]);
  useEffect(() => void canPasskey().then(setAble), []);
  const drop = (name: string) =>
    run("drop", async (e) => {
      await e.dropWay(name);
      setSure(null);
      await load(e);
    });
  const makeSpare = () =>
    run("spare", async (e) => {
      setSpare(await e.newSecret("spare"));
      await load(e);
    });
  const makeKey = () =>
    run("passkey", async (e) => {
      await e.addWay("passkey", await makePasskey(store.coach));
      await load(e);
    });
  return (
    <Section title="What opens your players" words="Lose the phone, and any one of these opens your players on the next. Without one, nobody can let you in, us included.">
      {ways?.length === 0 && <Trouble>Nothing does yet. Add one now: if you lose this device, your players go with it.</Trouble>}
      {ways && (
        <ul className="flex flex-col">
          {ways.map((w) => (
            <li key={w.name} className="flex min-h-14 items-center justify-between gap-4 border-t py-2 last:border-b">
              <span className="text-[15.5px]">
                {WAY_WORDS[w.kind]} <span className="text-(--soft)">made {day(w.made)}</span>
              </span>
              {ways.length > 1 && (
                <Button variant="ghost" disabled={Boolean(doing)} onBlur={() => setSure(null)} onClick={() => (sure === w.name ? void drop(w.name) : setSure(w.name))} className="px-0!">
                  {sure === w.name ? "Tap again to remove" : "Remove"}
                </Button>
              )}
            </li>
          ))}
        </ul>
      )}
      {spare ? (
        <SpareKey secret={spare} onDone={() => setSpare(null)} />
      ) : (
        <div className="flex flex-col gap-2.5 sm:flex-row">
          <Button variant="outline" disabled={Boolean(doing)} onClick={() => void makeSpare()}>
            <Plus aria-hidden /> {doing === "spare" ? "One moment" : "Spare key"}
          </Button>
          {able && (
            <Button variant="outline" disabled={Boolean(doing)} onClick={() => void makeKey()}>
              <Plus aria-hidden /> {doing === "passkey" ? "One moment" : "Passkey on this device"}
            </Button>
          )}
        </div>
      )}
      <Trouble>{trouble}</Trouble>
    </Section>
  );
}

const dayName = (at: number) => new Date(at).toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "short" });
function Earlier() {
  const { doing, trouble, run } = useDoing();
  const [days, setDays] = useState<number[] | null>(null);
  const [sure, setSure] = useState<number | null>(null);
  const [said, setSaid] = useState("");
  const open = () => run("days", async (e) => setDays(await e.days()));
  const back = (d: number) =>
    run("back", async (e) => {
      const was = real(parseStore(usePlayers.raw()));
      const late = await e.goBack(d);
      const more = real(parseStore(usePlayers.raw())) - was;
      setSure(null);
      setSaid(`${more > 0 ? `${people(more)} came back.` : "Nobody was missing. Any counts that were are back."}${late ? ` ${late === 1 ? "1 swing picture didn't" : `${late} swing pictures didn't`} come. Pick the day again for ${late === 1 ? "it" : "them"}.` : ""}`);
    });
  const clear = () =>
    run("clear", async (e) => {
      await e.forgetDays();
      setDays([]);
      setSaid("The earlier days are gone.");
    });
  return (
    <details onToggle={(ev) => ev.currentTarget.open && !days && void open()}>
      <Summary>Removed somebody by mistake?</Summary>
      <div className="flex flex-col gap-4 pt-3 pb-2">
        <p className="max-w-[40em] text-[15px] leading-relaxed text-pretty text-(--soft)">Pick a day, and anyone or any count missing since then comes back. Nothing you have now is taken away. Earlier days are kept for 14 days, locked like the rest, so a player you&apos;ve removed is gone from there by then too.</p>
        {days?.length === 0 && !said && <p className="text-[15px]">No earlier day is kept yet.</p>}
        {days && days.length > 0 && (
          <>
            <ul className="flex flex-col">
              {days.map((d) => (
                <li key={d} className="flex min-h-14 items-center justify-between gap-4 border-t py-2 last:border-b">
                  <span className="text-[15.5px]">{dayName(d * DAY_MS)}</span>
                  <Button variant="ghost" disabled={Boolean(doing)} onBlur={() => setSure(null)} onClick={() => (sure === d ? void back(d) : setSure(d))} className="px-0!">
                    {sure === d ? "Tap again" : "Bring back"}
                  </Button>
                </li>
              ))}
            </ul>
            <Button variant="ghost" disabled={Boolean(doing)} onBlur={() => setSure(null)} onClick={() => (sure === -1 ? void clear() : setSure(-1))} className="self-start px-0!">
              <Trash2 aria-hidden /> {sure === -1 ? "Tap again to delete the earlier days" : "Delete the earlier days now"}
            </Button>
          </>
        )}
        {said && <p role="status">{said}</p>}
        <Trouble>{trouble}</Trouble>
      </div>
    </details>
  );
}

/** This browser with nobody in it. */
async function clearHere() {
  const ids = parseStore(usePlayers.raw()).plans.map((p) => p.id);
  usePlayers.put(JSON.stringify(EMPTY_STORE));
  await Promise.all([dropPhoto(), dropStills(ids), dropBodies([...ids, LOOSE])]);
}

/** Is this coach paying, by the month or by the year? "No" whenever that can't be known, such as while nothing is sold (site/pay). */
async function pays(): Promise<boolean> {
  try {
    const authorization = await (await keeper()).bearer();
    const got = authorization && (await fetch("/api/pay/plan", { headers: { authorization }, credentials: "omit" }));
    return Boolean(got && got.ok && ((await got.json()) as { state?: string }).state === "active");
  } catch {
    return false;
  }
}

/** For a lost phone, or a link that somebody else has. */
function ShutOut() {
  const { doing, trouble, run } = useDoing();
  const [sure, setSure] = useState<"passkey" | "spare" | null>(null);
  const [able, setAble] = useState(false);
  const [done, setDone] = useState(false);
  useEffect(() => void canPasskey().then(setAble), []);
  const shut = (kind: "passkey" | "spare") =>
    run(kind, async (e) => {
      await e.shutOut(kind, kind === "passkey" ? await askPasskey() : random(32));
      setSure(null);
      setDone(true);
    });
  const button = (kind: "passkey" | "spare", words: string) => (
    <Button variant={kind === "passkey" || !able ? "outline" : "ghost"} disabled={Boolean(doing)} onBlur={() => setSure(null)} onClick={() => (sure === kind ? void shut(kind) : setSure(kind))} className={cn("self-start", kind === "passkey" || !able ? "max-sm:w-full" : "px-0!")}>
      {doing === kind ? "Shutting them out" : sure === kind ? "Tap again to shut them out" : words}
    </Button>
  );
  return (
    <details>
      <Summary>Lost a phone, or a link got out?</Summary>
      <div className="flex flex-col gap-4 pt-3 pb-2">
        <p className="max-w-[40em] text-[15px] leading-relaxed text-pretty text-(--soft)">A phone that&apos;s signed in stays signed in, whatever you remove above. This shuts out every device but this one, and every spare key and link. A lost phone keeps the players it had, and gets nothing new. On your own other devices, sign in again. The earlier days start again from today.</p>
        {able && button("passkey", "Shut out all the others")}
        {button("spare", able ? "Use a new spare key instead" : "Shut out all the others, and make a new spare key")}
        {done && <p role="status">Done. Only this device is signed in now.</p>}
        <Trouble>{trouble}</Trouble>
      </div>
    </details>
  );
}

function Leaving() {
  const { doing, trouble, run } = useDoing();
  const [sure, setSure] = useState<"out" | "all" | null>(null);
  const [paying, setPaying] = useState(false);
  const out = () => run("out", async (e) => {
    await e.leave(clearHere);
    go("");
  });
  const all = () => run("all", (e) => e.erase());
  return (
    <details onToggle={(ev) => ev.currentTarget.open && void pays().then(setPaying)}>
      <Summary>Sign out, or delete it all</Summary>
      <div className="flex flex-col gap-6 pt-3">
        <div className="flex flex-col gap-2">
          <p className="max-w-[40em] text-[15px] leading-relaxed text-pretty text-(--soft)">Signing out takes your players off this device. They stay saved, and on your others.</p>
          <Button variant="outline" disabled={Boolean(doing)} onBlur={() => setSure(null)} onClick={() => (sure === "out" ? void out() : setSure("out"))} className="self-start max-sm:w-full">
            {doing === "out" ? "Saving first" : sure === "out" ? "Tap again to sign out" : "Sign out on this device"}
          </Button>
        </div>
        <div className="flex flex-col gap-2">
          <p className="max-w-[40em] text-[15px] leading-relaxed text-pretty text-(--soft)">Deleting takes everything off our server at once, the earlier days too, for every device. For up to 30 days the company that runs our server could still bring it back, locked as it was. The players on this device stay here.{paying && " Your payment stops too, at the end of the month or year you've paid for."}</p>
          <Button variant="outline" disabled={Boolean(doing)} onBlur={() => setSure(null)} onClick={() => (sure === "all" ? void all() : setSure("all"))} className="self-start max-sm:w-full">
            <Trash2 aria-hidden /> {doing === "all" ? "Deleting" : sure === "all" ? "Tap again to delete it all" : "Delete everything saved"}
          </Button>
        </div>
        <Trouble>{trouble}</Trouble>
      </div>
    </details>
  );
}

function Signed({ store, now }: { store: Store; now: number }) {
  const keep = useKeep();
  const { doing, trouble, run } = useDoing();
  const stuck = keep.trouble === "gone" || keep.trouble === "newer" || keep.trouble === "locked";
  const title = keep.trouble && (!isSaved(keep) || stuck) ? "Not saved yet." : isSaved(keep) ? "All saved." : "Saving.";
  return (
    <Frame label="Your players" title={keep.trouble === "gone" ? "Not saving here." : title}>
      <div className="flex flex-col gap-5">
        <Status store={store} now={now} />
        {keep.trouble === "gone" ? (
          <Button disabled={Boolean(doing)} onClick={() => void run("stop", (e) => e.forget())} className="h-14 self-start px-7! max-sm:w-full">
            Carry on
          </Button>
        ) : keep.trouble === "newer" ? (
          <Button onClick={() => window.location.reload()} className="h-14 self-start px-7! max-sm:w-full">
            Load it again
          </Button>
        ) : (
          keep.trouble && (
            <Button variant="outline" disabled={keep.busy} onClick={() => void run("now", (e) => e.sync())} className="self-start max-sm:w-full">
              {keep.busy ? "Trying" : "Try now"}
            </Button>
          )
        )}
        <Trouble>{trouble}</Trouble>
      </div>
      {keep.at === null && keep.trouble && keep.trouble !== "gone" && (
        <Button variant="ghost" disabled={Boolean(doing)} onClick={() => void run("stop", (e) => e.erase())} className="self-start px-0!">
          Don&apos;t save them after all
        </Button>
      )}
      {keep.trouble !== "gone" && (keep.at !== null || keep.shutting) && (
        <>
          <AddDevice key={String(keep.shutting)} />
          <Ways store={store} />
          <div className="flex flex-col gap-2 border-t pt-4">
            <Earlier key={String(keep.shutting)} />
            <ShutOut />
            <Leaving />
          </div>
        </>
      )}
    </Frame>
  );
}

export function Account({ store, now }: { store: Store; now: number }) {
  const keep = useKeep();
  const [fresh, setFresh] = useState(false);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    // Fetched before anything is tapped: a phone only asks for a passkey straight from a tap.
    void keeper().then((e) => e.sync(), () => setFailed(true));
  }, []);
  if (oldBrowser()) {
    return (
      <Frame label="Your players" title="This browser is too old.">
        <Words>Signing in needs a newer one. Update this phone or laptop, or keep a copy of your players from the players screen.</Words>
      </Frame>
    );
  }
  if (keep.signed === null) return failed ? <Frame label="Your players" title="You're offline."><Words>Open this again when you&apos;re back. Your players are here as they were.</Words></Frame> : null;
  if (!keep.signed) return <SignIn store={store} onNew={() => setFresh(true)} />;
  if (keep.spare) return <Fresh key="spare" spare={keep.spare} onDone={() => void keeper().then((e) => e.kept())} />;
  if (fresh) return <Fresh spare={null} onDone={() => setFresh(false)} />;
  return <Signed store={store} now={now} />;
}

/** Just saved for the first time, and one thing still to do while they are here. `spare` = the key that was just made,
 *  which is shown until they've kept it, on another day too. */
function Fresh({ spare, onDone }: { spare: string | null; onDone: () => void }) {
  const keep = useKeep();
  const { doing, trouble, run } = useDoing();
  const [secret, setSecret] = useState(spare);
  return (
    <Frame label={isSaved(keep) ? "Saved" : "Not saved yet"} title={spare ? "Keep this key." : "Now a spare key."} back={false}>
      <Words>{spare ? "This link is what opens your players on another phone. We can't make you another if you lose it and this phone." : "Your passkey comes back with your Apple or Google account. If you ever lose that too, a spare key is the only other way in, and we can't make you one then."}</Words>
      {secret ? (
        <SpareKey secret={secret} onDone={onDone} />
      ) : (
        <div className="flex flex-col gap-2.5 sm:flex-row">
          <Button disabled={Boolean(doing)} onClick={() => void run("spare", async (e) => setSecret(await e.newSecret("spare")))} className="h-14 px-7!">
            {doing ? "One moment" : "Make a spare key"}
          </Button>
          <Button variant="outline" onClick={onDone} className="h-14 px-7!">
            Not now
          </Button>
        </div>
      )}
      <Trouble>{trouble || (spare && keep.trouble && TROUBLE_WORDS[keep.trouble])}</Trouble>
    </Frame>
  );
}

// ---- a link that signs this device in -------------------------------------------------------------------------------

/** Nothing is asked of the server until they say yes: a link for one device is used up by opening it. */
export function OpenKey({ what, code, store }: { what: "key" | "add"; code: string; store: Store }) {
  const { doing, trouble, setTrouble, run } = useDoing();
  const master = useRef<Bytes | null>(null);
  const secret = readSecret(code);
  const n = real(store);
  useEffect(() => {
    void keeper().catch(() => {});
  }, []);
  if (!secret || oldBrowser()) {
    return (
      <Frame label="Your players" title={secret ? "This browser is too old." : "This link is cut short."}>
        <Words>{secret ? "Signing in needs a newer one. Open the link on another phone or laptop." : "Copy the whole of it, and open it again."}</Words>
      </Frame>
    );
  }
  const join = () =>
    run("join", async (e) => {
      try {
        master.current ??= await e.look(secret);
      } catch (t) {
        if (troubleOf(t) !== "gone") throw t;
        return setTrouble(what === "add" ? "This link has run out, or it has been used. Make another on the device you made it on." : "This key doesn't open anything any more.");
      }
      await e.join(master.current);
      swap(e.status().trouble ? "/account" : "/players");
    });
  return (
    <Frame label={what === "key" ? "Spare key" : "Sign in"} title="Open your players here?" back={false}>
      <Words>
        They&apos;ll be on this device as on your others, and saved as you go.
        {n > 0 && ` The ${n === 1 ? "player" : `${n} players`} already here ${n === 1 ? "joins" : "join"} them.`}
      </Words>
      <p className="max-w-[34em] border-l border-(--line-strong) pl-4 text-[15.5px] leading-relaxed text-pretty">Only carry on if you made this link yourself. If somebody sent it to you, your players would go to them.</p>
      <div className="flex flex-col gap-2.5 sm:flex-row">
        <Button disabled={Boolean(doing)} onClick={() => void join()} className="h-14 px-7!">
          {doing ? "Opening" : "I made it, open them"}
        </Button>
        <LinkButton variant="outline" href="#" onClick={(ev) => (ev.preventDefault(), swap(""))} className="h-14 px-7!">
          Leave it
        </LinkButton>
      </div>
      <Trouble>{trouble}</Trouble>
    </Frame>
  );
}
