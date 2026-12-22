// What people do with Regroove, start to finish, each on their own phone. A journey reads the page the way a person
// does, by its words, so a change to the words here means a change to the words there.

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { DAY } from "./phone.mjs";

const OLD = JSON.parse(await readFile(new URL("old-links.json", import.meta.url), "utf8"));
const saved = Object.fromEntries(Object.entries(OLD.saved).map(([k, v]) => [k, typeof v === "string" ? JSON.parse(v) : v]));
const PLANS = "ghost.coach.plans.v1";
const MINE = "ghost.coach.mine.v1";
const START = Date.UTC(2026, 11, 28, 10);
/** A round navy badge with nothing behind it. */
const BADGE = "iVBORw0KGgoAAAANSUhEUgAAADAAAAAwCAYAAABXAvmHAAAA3ElEQVR42u2Z0RWDMAhFkzdAJ+hEHbgTdYIuoL89PdqAQXlQ+I5wbyCeo2mtwje6ZbLb/bFI1r1fz04jIIU+S6Z7gVuJdG/wWREwwR+pASb4I7XABq+tCUZ4TW2wwksZwAwvYQE7/IgJLXggwu7/YsvVAebd32PMdwbCCkQYny3WGqESKIESKIESyCFg+bvv7PhkrRGiEogwRt+M+UaIuQtbbDkPMWMX9pigfYAJfjhCDBIjBswm8IQXH2IPCWlNWCe8El79Gr1CQlvj/65ZrUXcLrpnZCJ9e1SMYgVGomxSNR+08QAAAABJRU5ErkJggg==";

const counts = (store, name) => store.plans.find((p) => p.player === name)?.counts.map((c) => `${c.hit}/${c.of}`);

/** The coach's page, a player on it, and the link that player gets. */
async function setUp(coach, { name = "Maya", cue = "Racket up early", remote = false } = {}) {
  await coach.open("#/new");
  await coach.fill("First name", name);
  await coach.btn(remote ? "On video" : "With you").click();
  if (!remote) await coach.fill(/^What you.ll say to them/, cue);
  const own = coach.page.getByLabel(/^Your name, as they know you/);
  if (await own.isVisible()) await own.fill("Coach Sam"); // asked once: after that it's folded away, filled in
  await coach.look();
  await coach.btn(`Save ${name}`).click();
  await coach.heading(name);
  await coach.look();
}

/** A team, made by its captain, and the link for the chat. */
async function team(captain) {
  await captain.open("#/new-team");
  await captain.fill("Name", "Imperial seconds");
  await captain.fill(/^Your name, as they know you/, "Sam");
  await captain.look();
  await captain.btn("Get the team link").click();
  await captain.says("One link for all of them");
  await captain.look();
  const link = (await captain.page.locator('p span:has-text("#team=")').first().innerText()).trim();
  assert.match(link, /#team=/);
  return link;
}

async function join(player, link, name, hand = "right-handed") {
  await player.open(link);
  await player.fill("Your first name", name);
  await player.btn(hand).click();
  await player.look();
  await player.btn("Start").click();
  await player.btn("Count 40 balls").waitFor();
  await player.look();
}

export const JOURNEYS = {
  /** The coach page's whole promise: a count, a fix, a second count, and the number to show for it. */
  async coach({ phone, small }) {
    const coach = await phone("coach", { at: START, small });
    const cue = "Keep the racket head up until late"; // the start of one of the listed cues, which have other drills
    await setUp(coach, { cue: `${cue}.` });
    await coach.link("Start counting").click();
    await coach.tap(3, 1);
    await coach.btn(/^Undo/).click();
    await coach.tap(1, 0);
    await coach.look();
    await coach.btn(/^Close/).click();
    await coach.page.reload(); // the phone went to sleep in a pocket
    await coach.link(/^Carry on, 3 of 40/).click();
    await coach.tap(37, 13);
    await coach.says("COUNTED BY HAND");
    await coach.says("14 of 40 in");
    await coach.look();
    await coach.btn(/^Close/).click();
    await coach.heading("Maya");
    const link = await coach.sendLink("Message Maya");
    assert.match(link, /\/plan\/#plan=/); // its own address, so a chat shows a preview for a player and not for a coach

    const maya = await phone("player", { at: START + DAY, small });
    await maya.open(link);
    await maya.says(cue);
    await maya.says("A bigger box"); // 14 of 40 starts them on the easier step
    await maya.btn("Count 20 balls").click();
    await maya.tap(20, 9);
    await maya.says("9 of 20 in");
    await maya.says("Counted on a bigger box."); // never mistaken for a count at the coach's own target
    await maya.look();
    const sent = await maya.sendLink(/^Send it to/);
    assert.match(sent, /\/count\/#counts=/);
    await maya.btn(/^Close/).click();
    await maya.btn("Send my count").waitFor(); // still there for a phone that closed the count too soon
    await maya.look();

    await coach.later(2);
    await coach.open(sent);
    await coach.says("1 NEW COUNT");
    assert.deepEqual(counts(await coach.kept(PLANS), "Maya"), ["14/40", "9/20"]);
    await coach.open(sent); // tapped twice, counted once
    assert.deepEqual(counts(await coach.kept(PLANS), "Maya"), ["14/40", "9/20"]);

    await coach.page.getByText("Try another drill for this fix").click();
    await coach.btn(/^Use this drill/).first().click();
    await coach.look();
    const drill = (await coach.kept(PLANS)).plans.find((p) => p.player === "Maya").drill;
    await maya.open(await coach.sendLink("Send it to Maya"));
    await maya.says(drill);

    await coach.later(13);
    await coach.open("#/players");
    await coach.link(/Maya/).click();
    await coach.heading("Time to count again.");
    await coach.link("Count 40 now").click();
    await coach.tap(40, 29);
    await coach.says("29 of 40 in");
    await coach.btn(/^Close/).click();
    await coach.link("Write the lesson report").click();
    await coach.says(/What Maya gets · \d pages?/);
    await coach.look();
    await coach.link("Maya").click();
    await coach.link("A picture to post").click();
    await coach.says("29 of 40 in");
    await coach.look();
    const result = await coach.sendLink("Send it");
    assert.match(result, /\/result\/#result=/);

    await setUp(coach, { name: "Omar" }); // a second player asks for less, and the list sorts them apart
    assert.equal((await coach.kept(PLANS)).plans.find((p) => p.player === "Omar").coach, "Coach Sam");
    await coach.open("#/players");
    for (const words of ["Still to start", "On track"]) await coach.says(words);

    const friend = await phone("friend", { at: START + 16 * DAY, small });
    await friend.open(result);
    for (const words of ["Maya", "14 of 40 in", "29 of 40 in", cue, "COUNTED BY HAND"]) await friend.says(words);
    assert.equal(await friend.kept(PLANS), null, "a friend's phone kept somebody else's player");
  },

  /** Answering a second player on the same shot: what the coach said to the first is there to tap, and still theirs to change. */
  async "own words"({ phone, small }) {
    const coach = await phone("coach", { at: START, small });
    await setUp(coach, { name: "Maya", cue: "Racket up early" });
    await setUp(coach, { name: "Josh", cue: "Get low, Josh" });
    await setUp(coach, { name: "Priya", remote: true });
    const { id } = (await coach.kept(PLANS)).plans.find((p) => p.player === "Priya");
    await coach.open(`#/p/${id}/reply`);
    await coach.page.locator("input[type=file]").first().setInputFiles(fileURLToPath(new URL("../../public/coach/example-swing.jpg", import.meta.url)));
    await coach.btn("Draw on this").click();
    await coach.says("You've said before");
    assert.equal(await coach.page.getByText("Get low, Josh").count(), 0, "words with Josh's name in them were offered for Priya");
    await coach.btn("Racket up early").click();
    await coach.look();
    await coach.fill(/^What you.ll say to them/, "Racket up earlier still");
    await coach.btn("Make the reply").click();
    await coach.heading("Send it back.");
    await coach.look();
    const now = await coach.kept(PLANS);
    assert.deepEqual(now.plans.map((p) => `${p.player}: ${p.cue}`).sort(), ["Josh: Get low, Josh", "Maya: Racket up early", "Priya: Racket up earlier still"]);
  },

  /** From anywhere: the name goes to the front page, the menu goes everywhere else, and neither loses what's half done. */
  async "the way back"({ phone, small }) {
    const front = async (p) => {
      await p.page.evaluate(() => window.scrollTo(0, document.body.scrollHeight)); // in reach from the foot of a long page too
      await p.look();
      await p.link("Regroove, front page").click();
      await p.heading("Is your practice working?");
      assert.equal(await p.page.evaluate(() => window.scrollY), 0, `${p.who}: the front page opened part way down`);
    };
    const menu = async (p, name) => {
      await p.btn("Menu").click();
      await p.look();
      await p.page.getByRole("dialog").getByRole("link", { name }).first().click();
      await p.page.getByRole("dialog").waitFor({ state: "detached" });
    };
    const coach = await phone("coach", { at: OLD.now, saved, small });
    await coach.open("#/players");
    const player = await coach.page.getByRole("link", { name: /Maya/ }).first().getAttribute("href");
    const team = await coach.page.getByRole("link", { name: /Imperial seconds/ }).first().getAttribute("href");
    for (const to of ["#/players", "#/my-shot", "#/ghosting", "#/live", "#/shots", "#/filming", "#/app", player, `${player}/reply`, `${player}/report`, `${player}/result`, `${player}/swing`, `${player}/edit`, team, "#/record", "#/new", "#/new-team", "#/film", "#/swing", "coach/", "play/", "team/", "#/about"]) {
      await coach.open(to);
      await front(coach);
    }
    await coach.link(/^Your players/).click(); // and from there a coach is one tap from their list
    await coach.says("Imperial seconds");
    await coach.open("#/new");
    await coach.fill("First name", "Omar");
    await coach.btn("Menu").click();
    await coach.btn("Close the menu").click();
    assert.equal(await coach.page.getByLabel("First name", { exact: true }).first().inputValue(), "Omar", "the menu lost a form half filled in");
    await menu(coach, "Your players");
    await coach.says("Imperial seconds");
    await menu(coach, "Your players"); // already there: it closes
    await menu(coach, "Compare two swings");
    await coach.link("Players").click();
    await menu(coach, "For teams");
    await coach.heading(/./);
    await front(coach);

    // A player who has only opened their link, and kept nothing yet, can still get back to it, with the count in it.
    const p = await phone("player", { at: OLD.now, small });
    await p.open(OLD.links.plan);
    await front(p);
    await p.page.getByRole("region", { name: "Pick up where you left off" }).getByRole("link").first().click();
    await p.says("Racket up early");
    await menu(p, "Count a video");
    await p.btn("Back").click();
    await p.heading("Is your practice working?");
    await menu(p, /From /);
    await p.says("Racket up early");
    assert.equal(await p.kept(MINE), null, "looking round kept something on the player's phone");
  },

  /** Links already in people's chats, and players already on their phones, from the version that was live on 22 Dec. */
  async "old links"({ phone, small }) {
    const who = (name, saved = {}) => phone(name, { at: OLD.now, saved, small });
    const [any, coach, player] = await Promise.all([who("stranger"), who("coach", saved), who("player", { [MINE]: saved[MINE] })]);
    await any.open(OLD.links.plan);
    for (const words of ["Racket up early", "Ten slow swings first."]) await any.says(words);
    await any.open(OLD.links.words);
    for (const words of ["Reach up", "José"]) await any.says(words);
    await any.open(OLD.links.film);
    await any.says(/Film 10|film 10/);
    await any.open(OLD.links.counts);
    await any.says(/29/);
    await any.open(OLD.links.result);
    for (const words of ["Maya", "14 of 40 in", "29 of 40 in"]) await any.says(words);
    await any.open(OLD.links.team);
    await any.says("Imperial seconds");
    await any.open(OLD.links.teamCount);
    await any.says(/Beth/);
    await any.open(OLD.links.plan.slice(0, 80));
    await any.heading("This link is cut short.");

    await coach.open("#/players");
    for (const words of ["Maya", "José", "Imperial seconds"]) await coach.says(words);
    await coach.link(/José/).click();
    await coach.link(/^Carry on, 5 of 40/).click();
    await coach.tap(35, 20);
    await coach.says("23 of 40 in");
    const now = await coach.kept(PLANS);
    assert.deepEqual(counts(now, "Maya"), ["14/40", "9/20", "29/40"]);
    assert.deepEqual(counts(now, "José"), ["23/40"]);
    await coach.open("#/team/oldteam1");
    await coach.says(/Beth/);

    // The player's own phone still has the count they never sent.
    await player.open(OLD.links.words);
    await player.says("Reach up");
    assert.match(await player.text(), /17/);
  },

  /** A copy of the coach's players, saved to a file and brought back on a new phone. */
  async "a copy"({ phone, small }) {
    const coach = await phone("coach", { at: OLD.now, saved: saved, small });
    await coach.open("#/players");
    const fresh = await phone("new phone", { at: OLD.now, small });
    await fresh.open("#/players");
    const [chooser] = await Promise.all([fresh.page.waitForEvent("filechooser"), fresh.btn("Bring back a copy").click()]);
    await chooser.setFiles({ name: "players.json", mimeType: "application/json", buffer: Buffer.from(OLD.copy) });
    await fresh.says("José"); // not Maya: a new phone's list starts with a made-up one
    assert.deepEqual(counts(await fresh.kept(PLANS), "Maya"), counts(saved[PLANS], "Maya"));
    await fresh.open("#/players");
    await fresh.says("José");
  },

  /** What the coach says about themselves: a way to reach them on the player's page, a count straight to their chat, and
   *  still theirs after they change their name. */
  async "the coach's details"({ phone, small }) {
    const coach = await phone("coach", { at: START, small });
    await setUp(coach);
    await coach.open("#/players");
    await coach.link("Your details").click();
    await coach.fill(/^A line/, "Head coach, your club");
    await coach.fill("WhatsApp number", "07700 900123");
    await coach.fill("Booking page", "javascript:alert(1)");
    await coach.btn("Save").click();
    await coach.says(/Start with \+ and your country code/);
    await coach.fill("WhatsApp number", "+44 7700 900123");
    await coach.btn("Save").click();
    await coach.says(/isn't a web page/);
    await coach.fill("Booking page", "www.yourclub.co.uk/lessons");
    await coach.page.locator("input[type=file]").setInputFiles({ name: "badge.png", mimeType: "image/png", buffer: Buffer.from(BADGE, "base64") });
    await coach.page.getByAltText("Your photo or badge").waitFor();
    await coach.look();
    await coach.btn("Save").click();
    await coach.link("Your details").waitFor();
    await coach.link(/Maya/).click();
    await coach.link("Start counting").click();
    await coach.tap(40, 14);
    const link = await coach.sendLink(/^Send Maya the plan/);

    const maya = await phone("player", { at: START + DAY, small });
    await maya.open(link);
    await maya.says("www.yourclub.co.uk/lessons");
    await maya.says("WhatsApp +447700900123");
    assert.doesNotMatch(await maya.text(), /Head coach/, "a link carried a club, which anybody could change");
    const goes = async (name) => (await maya.link(name).getAttribute("href")) ?? "";
    assert.equal(await goes(/^Message Coach Sam/), "https://wa.me/447700900123");
    assert.equal(await goes(/^Book a lesson/), "https://www.yourclub.co.uk/lessons");
    await maya.btn("Count 20 balls").click();
    await maya.tap(20, 9);
    const chat = new URL(await goes(/^Send it to Coach Sam/));
    assert.equal(chat.origin + chat.pathname, "https://wa.me/447700900123");
    await maya.says("Opens a WhatsApp chat with +447700900123.");
    await maya.look();

    await coach.open("#/details");
    await coach.fill(/^Your name/, "Sam Carter");
    await coach.says("The links they have still work.");
    await coach.btn("Save").click();
    await coach.link("Your details").waitFor();
    await coach.open(/https?:\/\/\S+$/.exec(chat.searchParams.get("text"))[0]);
    await coach.says("1 NEW COUNT");
    const kept = await coach.kept(PLANS);
    assert.deepEqual([counts(kept, "Maya"), kept.plans[0].coach, kept.was], [["14/40", "9/20"], "Sam Carter", ["Coach Sam"]]);
    await maya.open(await coach.sendLink("Message Maya"));
    await maya.says("Maya, from Sam Carter");

    await coach.open("#/details");
    await coach.btn("Remove my details").click();
    await coach.btn("Tap again to remove").click();
    await coach.link("Your details").waitFor();
    const left = await coach.page.evaluate(() => JSON.stringify({ ...localStorage }));
    assert.doesNotMatch(left, /Sam|7700|yourclub|Head coach/, "something of the coach's is still on the phone");
    await coach.open("#/details");
    assert.equal(await coach.page.getByAltText("Your photo or badge").count(), 0, "the badge is still on the phone");
  },

  /** One link for a whole team: two players, the friend who only looks, and the captain who gets both counts. */
  async team({ phone, small }) {
    const sam = await phone("captain", { at: START, small });
    const link = await team(sam);
    const [beth, dan] = await Promise.all([phone("Beth", { at: START, small: true }), phone("Dan", { at: START, small })]);
    await join(beth, link, "Beth");
    await beth.btn("Count 40 balls").click();
    await beth.tap(12, 5);
    await beth.btn(/^Close/).click();
    await beth.page.reload();
    await beth.btn("Carry on, 12 of 40").click();
    await beth.tap(28, 13);
    await beth.says("COUNTED BY HAND");
    const first = await beth.sendLink(/^Send it to/);

    await dan.open(first); // it went to the team's chat, where everybody taps it
    await dan.says("Your turn?");
    await dan.says(/18/);
    assert.equal(await dan.kept(PLANS), null, "a team mate's phone kept somebody else's count");
    await dan.link("Count yours").click();
    await dan.fill("Your first name", "Dan");
    await dan.btn("left-handed").click();
    await dan.btn("Start").click();
    await dan.btn("Count 40 balls").click();
    await dan.tap(40, 22);
    const second = await dan.sendLink(/^Send it to/);

    await beth.open(first);
    await beth.says("This one is yours.");

    await sam.open(first);
    await sam.says("1 player has counted.");
    await sam.open(second);
    await sam.says("2 players have counted.");
    await sam.look();
    await sam.open(first);
    await sam.says("2 players have counted.");
    const kept = await sam.kept(PLANS);
    assert.deepEqual([counts(kept, "Beth"), counts(kept, "Dan")], [["18/40"], ["22/40"]]);

    await beth.later(15);
    await beth.open(link);
    await beth.btn("Carry on as Beth").click();
    await beth.heading("Count 40 again.");
  },

  /** A team counting together: three ways to get a count in, the reminder that brings the list back, and the re-test. */
  async "a session"({ phone, small }) {
    const sam = await phone("captain", { at: START, small });
    const link = await team(sam);
    const typeIn = async (name, hit) => {
      await sam.btn(`Type it in: ${name}`).click();
      await sam.fill("In", String(hit));
      await sam.btn("Save").click();
      await sam.page.getByRole("button", { name: `Type it in: ${name}` }).first().waitFor({ state: "detached" });
    };
    const courts = async (n) => {
      await sam.btn(`${n}`).click();
      await sam.look();
      await sam.btn("Start").click();
    };
    await sam.link("Run a session").click();
    await sam.heading("Who's here?");
    await sam.fill("Their first names", "Beth, Cam and Dee");
    await sam.btn("Add 3 names").click();
    await sam.says("All 3 here.");
    await courts(1);
    await sam.heading("0 of 3 counted.");
    await sam.look();

    await typeIn("Beth", 14);
    await sam.heading("1 of 3 counted.");
    await sam.link("Count here: Cam").click();
    await sam.tap(40, 21);
    await sam.says("Dee hits");
    await sam.btn("Back to the courts").click();
    await sam.heading("2 of 3 counted.");

    // Dee joins as Dee on her own phone, and that is the Dee the captain typed.
    const dee = await phone("Dee", { at: START, small: true });
    await sam.link("Own phone: Dee").click();
    await sam.heading("Dee, on their own phone.");
    await sam.look();
    await join(dee, link, "Dee");
    await dee.btn("Count 40 balls").click();
    await dee.tap(40, 9);
    await dee.says("Let them scan this.");
    await dee.look();
    const sent = await dee.sendLink(/^Send it to/);
    await sam.open(sent);
    await sam.heading("All 3 counted.");
    await sam.look();
    await sam.link("Finish").click();
    await sam.says("44 of 120");
    await sam.look();
    const { text } = await sam.send("Send it to the team");
    assert.doesNotMatch(text.replace(/https?:\S+/g, ""), /Beth|Cam|Dee|\b(14|21|9)\b/, "a player's own count in the team's message");

    // An iPhone forgets a page after a week, so the captain's calendar has the list in it.
    const file = sam.page.waitForEvent("download");
    await sam.page.evaluate(() => Object.defineProperty(navigator, "userAgent", { value: "a laptop" })); // where it's saved as a file
    await sam.btn("Put it in my calendar").click();
    const event = (await readFile(await (await file).path(), "utf8")).replace(/\r?\n /g, "").replace(/\\([,;])/g, "$1");
    assert.doesNotMatch(event, /Beth|Cam|Dee/);
    const list = /https?:\/\/\S+#list=[\w-]+/.exec(event)?.[0];
    assert.ok(list, "no list in the reminder");
    const fresh = await phone("captain's phone, cleared", { at: START + 14 * DAY, small });
    await fresh.open(list);
    await fresh.says("This phone has forgotten your team.");
    await fresh.look();
    await fresh.btn("Bring all 3 back").click();
    await fresh.says("3 players have counted.");
    await fresh.link("Run a session").click();
    await fresh.says("All 3 here.");
    await fresh.btn("Start").click();
    await fresh.says("Re-test, 40 balls.");
    await fresh.look();
    const kept = await fresh.kept(PLANS);
    assert.deepEqual(["Beth", "Cam", "Dee"].map((name) => counts(kept, name)), [["14/40"], ["21/40"], ["9/40"]]);
  },

  /** A player with no coach: their own shot, the link that brings it back on a new phone, and a coach who takes them on. */
  async "own shot"({ phone, small }) {
    const maya = await phone("player", { at: START, small });
    await maya.open("play/");
    await maya.link("Pick my shot").click();
    await maya.heading("Pick one shot.");
    await maya.btn("tennis").click();
    await maya.btn("first serve").click();
    await maya.look();
    await maya.btn("Start").click();
    await maya.btn("Count 40 balls").click();
    await maya.tap(40, 14);
    await maya.btn("Done").click();
    await maya.look();
    const own = await maya.sendLink("Send it to myself");
    await maya.page.getByText("Ask a coach what to fix").click();
    await maya.fill("Your first name", "Maya");
    const ask = await maya.sendLink("Send it to a coach");

    const [fresh, coach] = await Promise.all([phone("new phone", { at: START + 15 * DAY, small }), phone("coach", { at: START + DAY, small })]);
    await fresh.open(own);
    await fresh.heading("Count 40 again.");
    await fresh.btn("Count 40 balls").click();
    await fresh.tap(40, 25);
    await fresh.says("A clear jump.");
    await fresh.btn("Done").click();
    await fresh.says("25 of 40 in");
    await fresh.look();

    await coach.open(ask);
    await coach.btn("Yes, add Maya").click();
    await coach.heading("Maya");
    await coach.look();
    assert.deepEqual(counts(await coach.kept(PLANS), "Maya"), ["14/40"]);

    await coach.link("Just write it").click();
    await coach.heading("Maya's fix."); // not a form about a first count that has already come
    await coach.fill(/^What you.ll say to them/, "Throw it higher.");
    await coach.fill(/^Your name, as they know you/, "Coach Sam");
    await coach.btn("Save Maya").click();
    await maya.open(await coach.sendLink("Message Maya"));
    await maya.says("Throw it higher.");
    await maya.open("#/about"); // read once and closed, then back by the front page, and by the link from before the answer
    await maya.link(/first serve/i).first().click();
    await maya.says("Throw it higher.");
    await maya.open(own);
    await maya.says("Throw it higher.");
    await maya.btn("Count 20 balls").click();
    await maya.tap(20, 11);
    await maya.says(/^Maya: 11 of 20 in/); // still for the coach
  },

  /** A phone two people share, and one of them taking their name off it. */
  async "a shared phone"({ phone }) {
    const sam = await phone("captain", { at: START });
    const link = await team(sam);
    const both = await phone("shared", { at: START, small: true });
    await join(both, link, "Beth");
    await both.btn("Count 40 balls").click();
    await both.tap(40, 11);
    await both.says("COUNTED BY HAND");
    await both.open(link);
    await both.btn("Someone else on this phone").click();
    await both.fill("Your first name", "Dan");
    await both.btn("left-handed").click();
    await both.btn("Start").click();
    await both.btn("Count 40 balls").waitFor();
    await both.open(link);
    await both.btn("Remove a name from this phone").click();
    await both.look();
    await both.btn("Remove Beth").click();
    await both.says("Beth is off this phone");
    const everything = await both.page.evaluate(() => JSON.stringify({ ...localStorage }));
    assert.ok(!/Beth/.test(everything), "the phone still has Beth's name on it");
    assert.match(everything, /Dan/);
  },

  /** A player who films it: three hits found by their sound, marked, and sent to the coach as a count. Then the same
   *  video with no listening at all. */
  async film({ phone, clips, small }) {
    const { film } = await clips;
    const p = await phone("player", { at: OLD.now, small });
    await p.open("#/film");
    await p.open(OLD.links.film);
    await p.btn("Count from video").click();
    await p.look();
    await p.btn(/filmed it/).click();
    await p.page.locator("input[type=file]").first().setInputFiles(film);
    await p.btn("Go through 3 hits").click({ timeout: 45_000 });
    await p.look();
    for (const [n, mark] of ["In", "Out", "In"].entries()) {
      await p.says(`Ball ${n + 1} of 3`);
      await p.page.getByRole("dialog").getByRole("button", { name: mark, exact: true }).click();
    }
    await p.says("2 of 3 in");
    await p.look();
    await p.btn("Use 2 of 3 as my count").click();
    await p.look();
    assert.deepEqual(counts(await p.kept(MINE), "Ben"), ["2/3"]);

    // The same video in a hall too loud to listen in: marked as it plays, and put right by going back.
    await p.open("#/film");
    await p.btn(/filmed it/).click();
    await p.page.locator("input[type=file]").first().setInputFiles(film);
    await p.btn("Mark as it plays").click({ timeout: 45_000 });
    const here = p.page.getByRole("dialog");
    const tap = async (at, mark) => {
      await here.getByRole("slider").fill(String(at));
      await here.getByRole("button", { name: mark, exact: true }).click();
    };
    await here.getByRole("slider").fill("0"); // it carries on after the last ball, where a slow machine plays to the end before the next tap
    await here.getByRole("button", { name: "Play", exact: true }).click();
    await here.getByRole("button", { name: "Pause", exact: true }).click();
    await tap(3, "In");
    await tap(7, "Out");
    await tap(11, "In");
    await tap(7.3, "In");
    await p.look();
    await here.getByText("3 in").first().waitFor();
    await here.getByRole("button", { name: "Undo the last one" }).click();
    await here.getByRole("button", { name: "See the count" }).click();
    await p.says("2 of 2 in");
    await p.look();
  },

  /** The body check finds the swing in a video and draws the body on a picture that isn't black. */
  async "body check"({ phone, clips, small }) {
    const { body } = await clips;
    const p = await phone("coach", { small });
    await p.open("#/swing");
    await p.page.locator("input[type=file]").first().setInputFiles(body);
    const drawn = p.page.getByRole("img", { name: /^The before swing at the hit/ });
    await drawn.or(p.page.getByRole("alert")).first().waitFor({ timeout: 150_000 });
    assert.equal(await drawn.count(), 1, `the body check said: ${(await p.page.getByRole("alert").allInnerTexts()).join(" ")}`);
    const light = await drawn.evaluate(async (img) => {
      await img.decode();
      const c = Object.assign(document.createElement("canvas"), { width: 32, height: 32 });
      const g = c.getContext("2d");
      g.drawImage(img, 0, 0, 32, 32);
      const d = g.getImageData(0, 0, 32, 32).data;
      let sum = 0;
      for (let i = 0; i < d.length; i += 4) sum += d[i] + d[i + 1] + d[i + 2];
      return sum / (32 * 32 * 3);
    });
    assert.ok(light > 25, `the picture of the swing is black (${light.toFixed(1)} of 255)`);
    await p.says(/^1 swing$/);
    await p.look();
  },

  /** A coach sets a movement drill, and the player's phone calls it: every call out loud, a pause, a stop, and the message back. */
  async ghosting({ phone, small }) {
    const coach = await phone("coach", { small });
    await coach.open("#/ghosting");
    await coach.heading("Movement, called out loud.");
    await coach.btn(/^Four corners/).click();
    await coach.btn("front left").click(); // and out again
    await coach.btn("Sets: less").click();
    await coach.btn("Sets: less").click();
    await coach.fill(/^Your name, as they know you/, "Coach Sam");
    await coach.look();
    const link = await coach.sendLink("Send the drill");
    assert.match(link, /#drill=/);

    const maya = await phone("player", { small });
    // A phone with a voice of its own, that writes down what it says. Time is wound on by hand.
    await maya.context.addInitScript(() => {
      window.__said = [];
      const voices = [{ name: "Own", lang: "en-GB", localService: true }];
      const speech = { getVoices: () => voices, cancel() {}, speak: (u) => u.text.trim() && window.__said.push(u.text) };
      Object.defineProperty(window, "speechSynthesis", { value: speech, configurable: true });
      Object.defineProperty(window, "SpeechSynthesisUtterance", { value: class { constructor(text) { this.text = text; } }, configurable: true });
    });
    await maya.context.clock.install();
    const wait = (s) => maya.context.clock.runFor(s * 1000);
    const said = () => maya.page.evaluate(() => window.__said);
    await maya.open(link);
    await maya.heading("Four corners");
    for (const words of ["From Coach Sam", "Stay balanced all the way.", "Before you start", /chest pain/]) await maya.says(words);
    await maya.btn(/warmed up/).click();
    await maya.says("Get ready");
    await wait(10.5);
    await maya.look();
    await wait(14);
    const three = (await said()).filter((w) => /^(front|back) /.test(w));
    assert.equal(three.length, 3, (await said()).join(" | "));
    assert.ok(!three.some((w) => w.startsWith("front left")), "it called a position the coach took out");
    await maya.btn("Pause").click();
    await wait(30);
    await maya.look();
    assert.equal((await said()).at(-1), "Paused.");
    await maya.btn("Carry on").click();
    await wait(5 + 14.5); // counted back in, then the two calls that were left
    await maya.says("Got there and back each time?");
    await maya.btn("All").click();
    await maya.btn("Slower").click();
    await maya.says("Next set: a call every 7.5 s");
    await maya.look();
    await wait(45 + 8);
    await maya.btn("Stop").click();
    await maya.heading("Stopped.");
    await maya.says(/^7 calls in 2 sets/);
    await maya.says("CALLED BY THE PHONE. IT DIDN'T WATCH");
    await maya.btn("Hard").click();
    await maya.look();
    const { text } = await maya.send("Send it");
    assert.match(text, /^Four corners: stopped after 7 calls, in set 2 of 2, a call every 7 to 7\.5 s\. Got to all of them in 1 set\. It felt: hard\. http/);
    await wait(1);
    assert.equal((await said()).at(-1), "Stopped.");
    const quiet = (await said()).length;
    await wait(30);
    assert.equal((await said()).length, quiet, "it went on calling after Stop");
    assert.equal((await maya.kept("ghost.ghosting.v1")).done.length, 1);

    await coach.open(link.slice(0, 60));
    await coach.heading("This link is cut short.");
  },

  /** Every page a visitor can reach, at the size of the smallest phone and of this one. */
  async pages({ phone, base }) {
    const [p, tiny] = await Promise.all([phone("visitor"), phone("small phone", { small: true })]);
    for (const v of [p, tiny]) {
      for (const to of ["", "#/new", "#/new-team", "#/film", "#/filming", "#/swing", "#/shots", "#/ghosting", "#/live", "#live=WzEsMSwxLDAsIkxlYW4gb3ZlciBhIGxpdHRsZSBtb3JlLiIsIlNhbSJd", "#/players", "#/record", "#/no-such-page"]) await v.open(to);
    }
    // The made-up player always says so.
    await p.open("");
    const inside = await p.page.evaluate(() => [...new Set([...document.querySelectorAll("a[href]")].map((a) => a.href.replace(/#.*/, "")).filter((h) => h.startsWith(location.origin)))]);
    for (const to of inside) {
      const r = await p.context.request.get(to);
      assert.equal(r.status(), 200, `the front page links to ${to}, which answers ${r.status()}`);
      if (to !== base) await p.open(to);
    }
  },

  /** What the address itself answers: pages that say what they may load, and scripts that are really there. */
  async address({ phone, base }) {
    const p = await phone("visitor");
    const ask = (to) => p.context.request.get(new URL(to, base).href);
    const front = await ask("");
    assert.equal(front.status(), 200);
    const html = await front.text();
    const policy = front.headers()["content-security-policy"] ?? /http-equiv="Content-Security-Policy" content="([^"]+)"/i.exec(html)?.[1] ?? "";
    assert.match(policy, /default-src 'none'/, "the front page doesn't say what it may load");
    assert.doesNotMatch(policy, /https?:/, "the front page may load from another site");
    const parts = [...html.matchAll(/(?:src|href)="([^"#]+\.(?:js|css))"/g)].map((m) => m[1]);
    assert.ok(parts.length > 1, "the front page has no script");
    for (const part of parts) {
      const r = await ask(part);
      assert.equal(r.status(), 200, `${part} answers ${r.status()}`);
      assert.match(r.headers()["content-type"], part.endsWith("css") ? /css/ : /javascript/, `${part} is sent as ${r.headers()["content-type"]}`);
    }
    // An old tab asks for a part that has gone. It has to hear "gone", and nobody may remember that answer for a year.
    const gone = await ask("part-NOSUCH00.js");
    assert.equal(gone.status(), 404);
    assert.doesNotMatch(gone.headers()["cache-control"] ?? "", /immutable/);
    console.log(`     the build at this address: ${parts.find((x) => /coach-/.test(x)) ?? parts[0]}`);
  },
};
