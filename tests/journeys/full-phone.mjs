// A coach's phone with 25 made-up players on it, across squash, tennis and golf, in every state "This week" can find
// one in. Nobody here is real: each is marked as a sample, so every screen they're on says MOCK. week.test.ts sorts
// them, and the week journey messages every one of them.

const DAY = 86_400_000;
const court = (stroke, shot, size = "standard") => ({ on: "court", stroke, shot, size });
const words = (shot, target) => ({ on: "words", shot, target });
const CUE = { squash: "Racket up early.", tennis: "Toss it further in front.", golf: "Finish with your weight on your front foot." };

/** Who, what they work on, and each count as [days ago, kind, in, out of, practice step]. `want` is why they're in the list, or null
 *  for a player who's on track, and `told` is when they were last messaged and what about. */
export const FULL = [
  { name: "Alex", aim: court("forehand", "straight-drive"), remote: true, cue: "", want: "fix", counts: [[1, "first", 13, 40]] },
  { name: "Tom", aim: words("7-iron", "Finishes on the green"), sport: "golf", practice: true, want: "look", counts: [[10, "first", 9, 40], [8, "practice", 11, 20, 0], [6, "practice", 10, 20, 0], [4, "practice", 11, 20, 0], [1, "practice", 10, 20, 0]] },
  { name: "Priya", aim: court("backhand", "drop"), want: "retest", counts: [[14, "first", 11, 40], [6, "practice", 9, 20]] }, // due today
  { name: "Maximilian-Alexander", aim: words("second serve", "In the outer half of the service box"), sport: "tennis", want: "retest", counts: [[23, "first", 18, 40], [12, "practice", 9, 20]] }, // overdue, and a long name
  { name: "李小龍", aim: words("backhand down the line", "Past the service line, inside the tramline"), sport: "tennis", remote: true, want: "retest", counts: [[17, "first", 15, 40], [4, "practice", 11, 20]] },
  { name: "Ruth", aim: court("forehand", "volley-drive"), want: "retest", counts: [[29, "first", 12, 40], [15, "retest", 26, 40]] }, // the second check
  { name: "Maya", aim: court("forehand", "straight-drive"), want: "result", counts: [[15, "first", 14, 40], [12, "practice", 8, 20], [5, "practice", 12, 20], [1, "retest", 25, 40]] }, // up
  { name: "Josh", aim: words("first serve", "In the outer half of the service box"), sport: "tennis", want: "result", counts: [[16, "first", 18, 40], [6, "practice", 9, 20], [2, "retest", 20, 40]] }, // unclear
  { name: "Ísól", aim: words("driver", "Lands on the fairway"), sport: "golf", want: "result", counts: [[15, "first", 27, 40], [8, "practice", 12, 20], [0, "retest", 16, 40]] }, // down
  { name: "Ben", aim: court("backhand", "straight-drive"), want: "soon", counts: [[11, "first", 16, 40], [2, "practice", 9, 20]] },
  { name: "Lena", aim: words("wedge from 60 yards", "Within 10 yards of the flag"), sport: "golf", remote: true, want: "quiet", counts: [[9, "first", 10, 40]] }, // quiet for 9 days
  { name: "Κωνσταντίνος", aim: court("backhand", "boast"), want: "quiet", gap: 4, counts: [[20, "first", 12, 40], [18, "practice", 7, 20]] },
  { name: "Omar", aim: words("putt from 6 feet", "In the hole"), sport: "golf", want: "retest", counts: [[44, "first", 21, 40], [30, "practice", 12, 20]] }, // nothing for 30 days, so the re-test is well over
  { name: "", aim: words("backhand slice", "Lands short, in the backhand half"), sport: "tennis", want: "quiet", gap: 4, counts: [[12, "first", 14, 40]] }, // no name
  { name: "Kit", aim: court("forehand", "drop"), want: "start", made: 6, counts: [] }, // no first count yet
  { name: "Ana", aim: words("forehand cross-court", "Past the service line"), sport: "tennis", remote: true, want: "start", made: 4, counts: [] },
  { name: "Will", aim: words("5-iron", "Finishes on the green"), sport: "golf", want: null, made: 1, counts: [] }, // set up yesterday
  { name: "Grace", aim: court("backhand", "straight-drive"), want: null, counts: [[5, "first", 13, 40], [3, "practice", 8, 20], [1, "practice", 14, 20]] }, // best yet
  { name: "ليلى", aim: words("first serve", "In the outer half of the service box"), sport: "tennis", want: null, counts: [[6, "first", 17, 40], [3, "practice", 10, 20]] },
  { name: "Hugo", aim: words("9-iron", "Within 15 yards of the flag"), sport: "golf", want: null, counts: [[4, "first", 12, 40], [2, "practice", 6, 20], [0, "practice", 5, 20]] },
  { name: "Zoë", aim: court("forehand", "drop"), want: null, gap: 4, counts: [[18, "first", 9, 40], [11, "practice", 7, 20], [3, "practice", 9, 20]] }, // quiet for 3 days, which is nothing
  { name: "Sam", aim: words("overhead", "In the open court"), sport: "tennis", want: null, gap: 4, counts: [[20, "first", 15, 40], [7, "practice", 11, 20]] },
  { name: "Nadia", aim: court("backhand", "volley-drop"), want: "result", counts: [[19, "first", 11, 40], [10, "practice", 9, 20], [4, "retest", 24, 40]], told: { at: 3, about: "result" } }, // told already
  { name: "Freddie", aim: words("bunker shot", "Out, and on the green"), sport: "golf", want: "next", counts: [[40, "first", 10, 40], [26, "retest", 21, 40], [9, "retest", 24, 40]] },
  { name: "Isla", aim: words("backhand", "Past the service line"), sport: "tennis", want: "quiet", gap: 4, counts: [[19, "first", 16, 40], [10, "practice", 10, 20]], told: { at: 2, about: "quiet" } }, // messaged two days ago
];

/** What's kept on the coach's phone at `now`, as the page keeps it. */
export function fullPhone(now, { sample = true, only = FULL.length, coach = "Sam" } = {}) {
  const at = (daysAgo, i = 0) => Math.floor((now - daysAgo * DAY) / 60_000 - i) * 60_000;
  const plans = FULL.slice(0, only).map(({ name, aim, sport = "squash", cue = CUE[sport], remote, made, counts, gap = 2, practice, told }, n) => ({
    id: `full${String(n).padStart(4, "0")}`, made: at(made ?? counts[0][0], 9), coach, player: name, hand: "right", aim, fix: null, cue, drill: "", gap, other: "",
    counts: counts.map(([ago, kind, hit, of, step], i) => ({ at: at(ago, counts.length - i), kind, hit, of, ...(step === undefined ? {} : { step }) })),
    ...(remote ? { remote } : {}), ...(practice ? { practice: { at: at(counts[0][0], 9), step: null } } : {}),
    ...(told ? { told: { at: at(told.at), about: told.about } } : {}), ...(sample ? { sample } : {}),
  }));
  return { "ghost.coach.plans.v1": { coach, plans, open: null } };
}
