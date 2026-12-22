// The fixes a coach can pick on the coach page: a title, a cue and a drill to start from, all theirs to reword. The
// words are Ghost's coaching text (services/report/build.py FIX_TEXT and DRILLS), not measured. Links leave a listed
// cue or drill out, so changing one here changes it on links already sent. No React, so plan.test.ts can run it.

export const FIX_IDS = ["turn_shoulders_more", "turn_shoulders_less", "contact_forward", "contact_back", "straighten_elbow", "bend_elbow", "close_stance", "firm_wrist", "hold_wrist_cock"] as const;
export type FixId = (typeof FIX_IDS)[number];

export type Fix = { id: FixId; title: string; cue: string; drill: string };

export const FIXES: readonly Fix[] = [
  { id: "turn_shoulders_more", title: "Turn the shoulders further", cue: "Show your back to the front wall before you swing.",
    drill: "Drop-feed from the back of the service box. Turn until your back faces the front wall on every ball." },
  { id: "turn_shoulders_less", title: "Turn the shoulders less", cue: "Stay side-on through the ball. Don't spin open.",
    drill: "Drop-feed from the back of the service box. Stay side-on until the ball has gone." },
  { id: "contact_forward", title: "Meet the ball further in front", cue: "Hit the ball level with your front foot.",
    drill: "Drop the ball level with your front foot and hit it there every time." },
  { id: "contact_back", title: "Let the ball come back further", cue: "Wait for the ball. Let it come to you.",
    drill: "Drop the ball beside your back foot and let it come to you every time." },
  { id: "straighten_elbow", title: "Reach with a straighter arm", cue: "Let the arm extend through the ball.",
    drill: "Drop-feed a little further from your body, so you have to reach with a long arm." },
  { id: "bend_elbow", title: "Keep a softer elbow", cue: "Soft elbow at contact.",
    drill: "Feed yourself off the side wall and keep a soft elbow at contact on every ball." },
  { id: "close_stance", title: "Close the stance", cue: "Step across so your feet point at the side wall.",
    drill: "Put a racket on the floor along the side wall and step across towards it on every ball." },
  { id: "firm_wrist", title: "Keep a firmer wrist", cue: "Hold the racket face steady through the ball.",
    drill: "Drop-feed and hit slower drives, holding the racket face still through the ball." },
  { id: "hold_wrist_cock", title: "Keep the racket head up", cue: "Keep the racket head up until late.",
    drill: "Shadow the swing with the racket head up first, then hit, keeping it up until late." },
] as const;

export const fixOf = (id: FixId | null | undefined): Fix | undefined => FIXES.find((f) => f.id === id);
