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

**Your results:** every fix that has been counted again goes into one total, up or down, with how many were never re-tested. From three re-tests there is a picture to post, with no names on it. It says how many rose by more than luck usually gives, and never why.

Squash shots draw the target on a court (`../ghost/target/court-view.tsx`). Tennis, golf and any other sport use the coach's own words, such as "Within 10 yards of the flag".

## What it says, and doesn't

- Every count is **COUNTED BY HAND** and labelled so. The only number from a camera is the body check's, on a lesson report, labelled **MEASURED FROM VIDEO** and new.
- A report shows a swing as changed only when `compare` in `../swing` says the gap is bigger than the player's own swings vary, and never on one swing each. It goes out with no number until the coach picks one, because the body check has been tried on so few players. One video alone never has a number. When nothing changed it shows the two swings, and with a number it says a change in the swing doesn't prove why the count moved.
- "A clear jump" is a two-sided Fisher test at 5% (`verdict` in `plan.ts`), stricter once sets have been added to a re-test ([below](#settling-a-close-one)), and only runs on two counts at the same target. It says the count moved. It doesn't say the fix moved it: for that, **Compare with another shot** counts a shot the coach isn't teaching at both ends.
- What a coach draws on a frame is the coach's own opinion. The page measures nothing in the video and says nothing about it.
- The five sample players are made up. They are tagged MOCK wherever they show, including on a shared result or reply and its picture. The example swing (`public/coach/example-swing.jpg`, and `reply-example.jpg` made from it with this page) is aryan, shown with their OK.

## Practice that changes

Between lessons a player's practice counts can move them along five steps (`practice.ts`): an easier target or ball, the coach's target, a new spot each ball, another shot in between, a harder target. The first count and the re-tests are always the coach's target with the same feed, so they always compare. A practice count from any other step is named wherever it shows by itself (the message, the link, the finished count, the list) and left off the chart.

- **The rule.** The first count picks the start: 35% or less starts easier, 70% or more starts one step on. After that a move takes 30 balls or more from at least two days, at 70% or more, or 35% or less. One full count with two or fewer in, or two or fewer out, moves by itself.
- **Back to the coach** ("Your call"): too hard at the easiest step, everything in at the hardest, four counts with no move, or two moves back.
- **The coach overrules all of it:** pick a step, keep them on it, say it in their own words, or turn it off. A new cue starts the counting again.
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

## Settling a close one

A re-test of 40 against a first count of 40 only spots a big jump. So when it is too close to call, up to two more sets of 40 can be added, each on another day, and the whole of it judged again (`settle.ts`). The coach sees what one more set, or two, would probably do **if the player keeps hitting at the rate of the re-test**, or is told that more balls won't settle it.

- **It is a plan, not a second chance.** The set-up form, the coach's page when a re-test is due and the player's own page all say before the count that up to two more sets may follow. Every offer says the total then has to clear a higher bar, to pay for the extra look.
- **The bar.** Fisher's exact test, two-sided, on every ball at each end. A re-test by itself is judged as it always was.

| First count | Re-test of 40 | 80 in all | 120 in all | From half in, up means | Worst wrong-call rate, all looks |
|---|---|---|---|---|---|
| 40 | 0.05 | 0.03 | 0.03 | 30/40, 57/80, 85/120 | 4.9% |
| 80 | 0.05 | 0.015 | 0.015 | 29/40, 57/80, 82/120 | 4.9% |
| 120 | 0.05 | 0.008 | 0.008 | 28/40, 56/80, 82/120 | 4.8% |

- **What the 5% means.** For a player who hasn't changed, the chance of being called up or down at any of the three looks, whatever their true share. It was 3.3% for one look at 40 and 40, so the extra looks do spend some of it. A first count of 120 comes from a next fix that starts at a re-test with two sets added.
- **Only full sets, and only those three sizes.** Shorter sets can take the worst case over 5% (5.9% for 38, then 30 and two 40s), so the page only adds a full 40 to full 40s.
- **Two sets for the first count** is the coach's choice in "Practice and dates", made before the first ball. Deciding after seeing the first set would take the worst case to 6.8%. The second set goes on another day, before the fix starts.
- **Practice counts never go in.** They are another step, or another number of balls, and nobody chose their days.
- **Extra sets fit before the next check.** Once the second check is due, none can be added to the re-test. The second check may have sets of its own, for as long again after it.
- **The 5% is for one check.** The re-test and the second check share a first count, and the chance that luck gets a call at one or the other is 8.4% at worst with a first count of 40, and 9.1% with 80. It was 6.1% before sets could be added.

How often a real gain is called, and the jump that is called 8 times in 10:

| First count, then re-test | +10 points | +15 | +20 | +25 | Called 8 in 10 |
|---|---|---|---|---|---|
| 40, then 40 (before this) | 11% | 21% | 37% | 56% | 29 to 33 points |
| 40, then up to 80 | 14% | 29% | 50% | 71% | 25 to 29 |
| **40, then up to 120** | 17% | 34% | 56% | 78% | 24 to 27 |
| 80, then 40 | 14% | 29% | 51% | 73% | 25 to 28 |
| 80, then up to 80 | 16% | 35% | 60% | 83% | 23 to 25 |
| **80, then up to 120** | 21% | 44% | 71% | 91% | 21 to 23 |

The gains start from half in; the last column covers players who start anywhere from 20% to 60%. After a first count of 40, no number of balls at the re-test gets that below 20 to 23 points, because the first count's own luck stays in. After 80 it is 14 to 16. That is why the first count can have two sets. Gains of 10 points stay mostly out of reach either way, and the page says so by saying "too close to call".

**How good the advice is.** "Would probably settle it" means more likely than not at the rate they just hit. That rate is itself partly luck. After a first count of 40, over players with true gains from 0 to 30 points in equal numbers, 53% of those told so were then settled: 16% of the ones who hadn't changed, 60% at 20 points, 80% at 30. The other 47% end at "too close to call", which is a true answer.

**What days do to it.** The 5% is for luck with the balls alone. If a player also has good and bad days, wrong calls go up, and extra sets don't cure it. For a player at half in whose share moves from day to day by this much (one standard deviation), every set on its own day:

| | No change by day | 3 points | 6 points | 10 points |
|---|---|---|---|---|
| 40, then 40 (before this) | 3.3% | 4.6% | 8.9% | 18.7% |
| 40, then up to 120 | 4.9% | 6.8% | 13.1% | 27.0% |
| 80, then up to 120 | 4.2% | 6.0% | 11.9% | 25.7% |
| 80, then up to 120, each end on one day | 4.2% | 7.1% | 16.1% | 32.1% |

Nobody has measured how much a real player's days differ. Until somebody does, don't say "5%" to a coach. Sets on different days help when both ends have more than one, so the page never offers two on one day. A comparison shot helps with a good day, because it has the same day.

**How it was worked out.** Every way the balls can fall is added up, with no made-up runs (`settle-odds.ts`). `settle.test.ts` checks the 5% at true shares 0.2 points apart (4 points apart for a first count of 120, which takes longest), that the levels can't be used for other sizes, and the figures the page shows. This prints every number above in about two minutes, all three first counts at 0.1 points apart:

```
node --import jiti/register scripts/settle-table.mts
```

**In links and on the phone.** An added set is a `Count` with `add: true`. In a link its letter is `F` or `R` where a first count or re-test has `f` or `r`, and two sets planned is a row `[0,"2"]` in the counts. A plan without them makes the same link as before. A page from before this drops those rows, so it shows the first set and the re-test by themselves, and never takes an added set for the second check.

## How it works with no server

A plan and its counts travel inside the link, after the `#`, which a browser never sends to the site (`encode` and `decode` in `plan.ts`). The coach's players are kept in their own browser and the player's plan in theirs. So a cleared browser or a new phone loses them, and two devices don't sync. Safari also clears a page nobody has tapped for seven days ([its rules](https://webkit.org/tracking-prevention/)). Two things bring players back: the last link a player sent holds that player whole, and **Keep a copy** on the players screen saves everyone, with their swing pictures and body checks, as one file. The players screen says so when six days' work is in this browser alone. There is no login, no cookie and no tracking.

A team works the same way, so it has the same limits. A player is on the captain's list once the captain has opened the link that player sent, on the phone or laptop that holds the team. Anyone else who opens it, in the team's chat say, sees the count and is asked if they are the captain before anything is added (`keepsFor` in `plan.ts`). A player whose phone was cleared can open the last link they sent and tap **I'm Beth. Open my page**, which carries on from its counts; if they join again by name instead, they are a new entry. Anyone can take themselves off a phone, from their own page or from the team's link (`dropPlayer`): their name, every count and any set half done go, and so do the balls marked in videos, which carry nobody's name. A long team name and a long cue make a denser code to scan; the site has its own small code maker (`qr.ts`), so nothing about a team goes to another website.

A player's video is sent in the coach's own chat with them, never through this page. The page plays it from the coach's phone, copies the one frame they pick, and keeps that frame in the phone's own storage (IndexedDB) until the player is removed. The site's security policy blocks it from sending anything anywhere.

| File | Job |
|---|---|
| `brand.ts` | The name people see, Regroove. "Ghost" stays in the code, in stored keys and in links, which must keep opening |
| `plan.ts` | What a plan is, the links, the verdict, who needs the coach today |
| `words.ts` | Every sentence and message |
| `settle.ts`, `settle-odds.ts`, `sets.tsx` | Too close to call: how many more sets would probably settle it, the sums that check the levels, and what the form and the pages say about sets |
| `practice.ts`, `practice-words.ts`, `practice-view.tsx` | Practice between lessons: which step, what it says, and both phones' view of it |
| `fixes.ts`, `sample.ts` | Starting cues for squash, and the made-up players |
| `cues.ts`, `cues/`, `faults.tsx` | The list behind "What do you see?": pick a fault, get the cue and how to practise it. Squash, tennis, golf, badminton and cricket. Each sport is its own file, loaded when a coach opens the form. `cues/make.mjs` checks and writes them; run it on a folder of new cards |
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
| `stills.ts`, `use-stills.ts` | The frames kept on the coach's phone |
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
