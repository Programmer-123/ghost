# /coach

One fix for one player, counted before and after. This is the page a coach is shown.

1. **At the end of a lesson** the coach picks a shot, says what counts as In, writes one cue, and counts the first 40 balls. **Or from anywhere:** the player gets a link that asks them to film 10 swings and count 40, and the coach answers the video.
2. **Between lessons** the player opens the coach's link, counts 20 balls twice a week, and sends the number back.
3. **Two weeks later** they count the same 40 again. The result page and picture show the first count beside the re-test. The same gap again gives a second check, to see if it stuck.

**A whole team at once:** a captain or a coach names the team, picks the shot everyone counts, and gets one link, a code to scan and a picture for a noticeboard. Anyone who opens it types a first name and has their own page. Their counts come back in links, and the team's page lists who has counted and, from three re-tests, whether the team moved. The captain says what they want back: just the count (what a new team starts on), one fix for everyone, or a video from each player to answer. Only the last one asks anybody to film for the coach.

**Getting around:** the name at the top goes to the front page (`#/about`) from everywhere, on anyone's phone, and Menu beside it opens everything else over the screen, so nothing half done is lost (`menu.tsx`). A new part of the site that people open by itself gets a line there, and a screen that belongs to another starts with `Back`. The site journeys fail if any screen they look at has no way out.

**Filming instead of tapping:** wherever a player counts, they can film the balls and mark them afterwards, on one phone or several, with or without an Apple Watch. That part lives in [`../film`](../film/README.md) and also opens on its own at `#/film`.

**Answering a video:** the coach opens the clip the player sent on WhatsApp, stops on a frame, draws on it in orange (what they did) and cyan (do this), adds one cue, and sends back a picture and the plan. The clean frame becomes the "before" swing on the result picture, and a frame from the re-test the "after".

**The lesson report:** what a coach sends after a lesson, as a PDF made on their phone, ready for WhatsApp. It opens with the one cue and the coach's own words, then the swing before and after from [`../swing`](../swing/README.md), the count, what to practise and the next dates. The coach picks what goes in and sees every page before it goes. Each lesson's words are kept with the player, on the coach's phone only.

**The coach's own details:** on **Your details** a coach gives the name players know them by, a line such as "Head coach, your club", a photo or the club's badge, a WhatsApp number and a booking page. All of it is optional. Reports, reply pictures and result pictures then open or close with the photo, name and line, and "Made with Regroove" goes small. A player gets a button to message them and one to book, on their page and at the end of the PDF, and their count goes straight to the coach's chat.

**Your results:** every fix that has been counted again goes into one total, up or down, with how many were never re-tested. From three re-tests there is a picture to post, with no names on it. It says how many rose by more than luck usually gives, and never why.

Squash shots draw the target on a court (`../ghost/target/court-view.tsx`). Tennis, golf and any other sport use the coach's own words, such as "Within 10 yards of the flag".

## What it says, and doesn't

- Every count is **COUNTED BY HAND** and labelled so. The only number from a camera is the body check's, on a lesson report, labelled **MEASURED FROM VIDEO** and new.
- A report shows a swing as changed only when `compare` in `../swing` says the gap is bigger than the player's own swings vary, and never on one swing each. It goes out with no number until the coach picks one, because the body check has been tried on so few players. One video alone never has a number. When nothing changed it shows the two swings, and with a number it says a change in the swing doesn't prove why the count moved.
- "A clear jump" is a two-sided Fisher test at 5% (`verdict` in `plan.ts`), and only runs on two counts at the same target. It says the count moved. It doesn't say the fix moved it: for that, **Compare with another shot** counts a shot the coach isn't teaching at both ends.
- What a coach draws on a frame is the coach's own opinion. The page measures nothing in the video and says nothing about it.
- The five sample players are made up. They are tagged MOCK wherever they show, including on a shared result or reply and its picture. The example swing (`public/coach/example-swing.jpg`, and `reply-example.jpg` made from it with this page) is aryan, shown with their OK.

## Practice that changes

Between lessons a player's practice counts can move them along five steps (`practice.ts`): an easier target or ball, the coach's target, a new spot each ball, another shot in between, a harder target. The first count and the re-tests are always the coach's target with the same feed, so they always compare. A practice count from any other step is named wherever it shows by itself (the message, the link, the finished count, the list) and left off the chart.

- **The rule.** The first count picks the start: 35% or less starts easier, 70% or more starts one step on. After that a move takes 30 balls or more from at least two days, at 70% or more, or 35% or less. One full count with two or fewer in, or two or fewer out, moves by itself.
- **Back to the coach** ("Your call"): too hard at the easiest step, everything in at the hardest, four counts with no move, or two moves back.
- **The coach overrules all of it:** pick a step, keep them on it, say it in their own words, or turn it off. A new cue starts the counting again.
- **Other drills.** Under the step, the coach can swap the drill for another one for the same fix; the list is open when the player is back with them. Squash and tennis only (`drills.ts`, `drills/`), and only when their cue or drill is from the list: a coach's own words get no guesses. Claude read the drills out of what coaches say, no person has checked them, and the page says so. A player only sees one their coach picked. Swapping while it's the coach's call starts that step's counting again.
- **Old links** have no `practice` in them and work as they did: 20 balls, twice a week.

**How often luck moves someone.** A made-up player whose true share never changes, on the coach's target, with four counts of 20 on four days (`SHOW=1` on `practice.test.ts` prints it). The second figure has good and bad days of about 10 points; nobody has measured the real spread.

| True share | Moved harder | Moved easier |
|---|---|---|
| 20% | 0%, 0% | 100%, 100% |
| 35% | 0%, 0% | 85%, 82% |
| 50% | 2%, 8% | 11%, 22% |
| 60% | 28%, 39% | 0%, 3% |
| 70% | 85%, 83% | 0%, 0% |
| 80% | 100%, 100% | 0%, 0% |

A wrong move costs little, because the next two counts can undo it.

**What the evidence says, and doesn't.** Read on 22 December 2026, partly from abstracts and summaries.

- *Match the difficulty to the player.* A sensible theory with mixed tests. "There is no simple percentage of how often individual learners need to succeed" ([Hodges and Lohse 2021](https://msl.kin.educ.ubc.ca/sites/default/files/publication-files/PrePrint_ChallengeFrameworkforCOACHING_dEC2021_JSS.pdf)). So **70% and 35% are ours, not from a study.** A [2025 review](https://eprints.leedsbeckett.ac.uk/id/eprint/12281/1/ChallengeAcceptedASystematicScopingReviewOfTheapplicationsOfTheChallengePointFrameworkPV-JONES.pdf) describes one experiment where taking the easy targets out didn't help, which is why each practice starts with easy balls.
- *Mix it up.* Clear in laboratories, small and uncertain in real settings: 0.23, range -0.16 to 0.62, for [what is kept](https://pmc.ncbi.nlm.nih.gov/articles/PMC11237090/), and about 0.35, not clearly above zero, for [carrying it over to something new](https://pmc.ncbi.nlm.nih.gov/articles/PMC11349744). So variety comes only after the coach's target is going well, and a coach can skip it.
- *Spread it out.* Two days rather than one is mostly for the rule above. Spacing helps simple movements, but the gain was small for gaps over a day ([Donovan and Radosevich 1999](https://www.gwern.net/docs/spaced-repetition/1999-donovan.pdf)).
- *Let the player choose.* The benefit nearly disappears once unpublished studies are allowed for ([McKay and others 2022](https://experts.mcmaster.ca/display/publication2446562)), so nothing is built on it.

The order of the steps, the 60 balls, starting past the target after a strong first count, and the wording are ours too. No player has tried this. Don't say it works until a trial of changing against unchanging practice shows it.

## How it works with no server

A plan and its counts travel inside the link, after the `#`, which a browser never sends to the site (`encode` and `decode` in `plan.ts`). The coach's players are kept in their own browser and the player's plan in theirs. So a cleared browser or a new phone loses them, and two devices don't sync. Safari also clears a page nobody has tapped for seven days ([its rules](https://webkit.org/tracking-prevention/)). Two things bring players back: the last link a player sent holds that player whole, and **Keep a copy** on the players screen saves everyone, with their swing pictures, their body checks and the coach's own details and photo, as one file. The players screen says so when six days' work is in this browser alone. There is no login, no cookie and no tracking.

A team works the same way, so it has the same limits. A player is on the captain's list once the captain has opened the link that player sent, on the phone or laptop that holds the team. Anyone else who opens it, in the team's chat say, sees the count and is asked if they are the captain before anything is added (`keepsFor` in `plan.ts`). A player whose phone was cleared can open the last link they sent and tap **I'm Beth. Open my page**, which carries on from its counts; if they join again by name instead, they are a new entry. Anyone can take themselves off a phone, from their own page or from the team's link (`dropPlayer`): their name, every count and any set half done go, and so do the balls marked in videos, which carry nobody's name. A long team name and a long cue make a denser code to scan; the site has its own small code maker (`qr.ts`), so nothing about a team goes to another website.

The coach's line, number and booking page are kept once, in the coach's store (`by`), and put on a plan or a team only as it is shown or sent (`signed` in `plan.ts`). **Anyone can change what a link says**, so one never carries the line, which names a club, or the photo: those are only on the PDFs and pictures the coach makes. The number and the booking page are the last thing in a plan, team or count link, `[number or 0, address without https://]`, and nothing at all when there are none, so a coach who gives none sends the links they always did. A result link has neither, because it can be posted anywhere. Both are checked again as they come out of a link (`phoneFrom`, `bookFrom` in `details.ts`), and the button shows the number or the address it goes to. Nothing on the page says we have checked whose they are. Once a player's phone has a number or a page, a link with a different one doesn't replace it (`otherWays`): the page shows the new one, says to check with the coach, and changes it only when the player taps. The photo is made into a 480-pixel square on the phone, or up to three times as wide for a badge that is a name in a line, and kept beside the swing pictures. A team's code to scan leaves out the booking page, then the number, when they would make it too fine to read.

**When a coach changes their name** there, every player and team they have gets the new one with their next link. The names before it are remembered (`was`, the last eight), so a count from a link that still says "Sam" goes in by itself on Sam Carter's phone. A player here in a name the coach has never used could be another coach's: they keep that name and never get this coach's number, until the coach ticks that it's them too.

A player's video is sent in the coach's own chat with them, never through this page. The page plays it from the coach's phone, copies the one frame they pick, and keeps that frame in the phone's own storage (IndexedDB) until the player is removed. The site's security policy blocks it from sending anything anywhere.

| File | Job |
|---|---|
| `brand.ts` | The name people see, Regroove. "Ghost" stays in the code, in stored keys and in links, which must keep opening |
| `plan.ts` | What a plan is, the links, the verdict, who needs the coach today |
| `words.ts` | Every sentence and message |
| `practice.ts`, `practice-words.ts`, `practice-view.tsx` | Practice between lessons: which step, what it says, and both phones' view of it |
| `fixes.ts`, `sample.ts` | Starting cues for squash, and the made-up players |
| `cues.ts`, `cues/`, `faults.tsx` | The list behind "What do you see?": pick a fault, get the cue and how to practise it. Squash, tennis, golf, badminton and cricket. Each sport is its own file, loaded when a coach opens the form. `cues/make.mjs` checks and writes them; run it on a folder of new cards |
| `details.ts`, `details-page.tsx`, `by.tsx` | What a coach says about themselves: checking a number and an address, the screen for it, and how it shows to a player |
| `photo.ts` | Making the picture a coach picks into a small one, and what goes behind a badge with nothing behind it |
| `said.ts`, `said-before.tsx` | "You've said before" in a reply: this coach's own cues for the same shot, the one said to most players first. Read from the players already on the phone, so nothing more is kept; words with a player's name in them are left out |
| `drills.ts`, `drills/` | Other drills for a card's fix. `drills/make.mjs` checks and writes them: run it again whenever the library is made again, and after new cards |
| `home.tsx`, `plan-form.tsx`, `player.tsx` | The coach's side. The form shows what changes from player to player and folds the rest, with its answer said in a line. `home.tsx` is the page to send a coach; the plain address opens on [`app/front`](../front/README.md) until this phone has players |
| `team-form.tsx`, `team.tsx` | Setting a team up, and the captain's page for it |
| `players.tsx` | Who needs the coach first, then who has still to start, then who is on track. Finished players fold away, and past eight there is a box to find one |
| `join.tsx` | What a player sees from the team's link |
| `count-link.tsx` | A player's count, opened by somebody it wasn't sent to |
| `shot-fields.tsx` | Which shot and what counts as In, for a player or a team |
| `qr.ts`, `poster.ts` | The code to scan, and the picture for a noticeboard |
| `player-link.tsx`, `count.tsx` | The player's side, and the counter both use |
| `reply.tsx`, `stage.tsx`, `fix-fields.tsx` | Answering a video: find the frame, draw on it, say the one thing |
| `frame.ts` | The sums behind zooming, dragging, stepping and drawing |
| `stills.ts`, `use-stills.ts` | The frames kept on the coach's phone, and their own photo |
| `copy.ts`, `keep-copy.tsx` | Saving every player as one file, bringing one back, and saying when a new one is due |
| `report.ts` | What a lesson report may say: which change is real, whose words, which dates. No drawing, so it is all tested |
| `report-page.tsx` | The coach's screen for it: the note, what goes in, who can see their picture, and every page as they'll get it |
| `report-picture.ts`, `report-body.ts`, `report-type.ts`, `pdf.ts` | The pages themselves: the layout, the drawn body and its angle, the type, and the PDF |
| `result.tsx`, `picture.ts` | The before and after, and the pictures a coach sends |
| `record.ts`, `record-page.tsx`, `record-picture.ts` | Every re-test added up, as a page and a picture to post |
| `not-kept.tsx` | The line that says this browser isn't saving (blocked, private or full), with the way to save a copy. `../ghost/saving.ts` holds what was refused. |

## Running it

`npm run dev`, then http://localhost:3000/coach.

`npm run build:coach` packs the same page as a plain website in `out/coach/`, for any static host. That is the page coaches and players get, and `coach.css` is its whole stylesheet. `/coach` in the web app draws the same screens with the app's `ghost.css`, so change the look in both, and check it in `out/coach/`. Buttons and fields come from `components/ghost/controls.tsx`. `.github/workflows/coach-site.yml` puts it on GitHub Pages after each merge that changes it. GitHub doesn't allow a business to run on Pages, so it needs its own address before anyone pays. `npm run build:coach -- --single` puts everything in one file, `out/coach.html`, to look at: it says on the page that it is a preview, because links made in it have no address to open. Only `page.tsx` may import `next/*`; the script stops if anything else does. The film counter is a file of its own that the page fetches when it's opened, so the first visit stays small.

`node scripts/coach-art.mjs` makes the pictures links show in a chat, one for each address in `app/front/pages.ts`, the tab icon and the Home Screen icon. Run it again if the name or their words change.

Tests, from the repo root:

```
JITI_JSX=1 JITI_ALIAS='{"@/":"'$PWD'/"}' node --import jiti/register --test app/coach/*.test.ts
```
