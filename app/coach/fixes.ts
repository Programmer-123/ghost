// The fixes a coach can pick on the coach page: a title, a cue and a drill to start from, all theirs to reword. They
// began as Ghost's coaching text (services/report/build.py FIX_TEXT and DRILLS), which is for a forehand drive. A coach
// picks these for any shot on either side, so each has to be true of a volley, a drop and a backhand too. None is
// measured. Links leave a listed cue or drill out, so changing one here changes it on links already sent. No React, so
// plan.test.ts can run it.

export const FIX_IDS = ["turn_shoulders_more", "turn_shoulders_less", "contact_forward", "contact_back", "straighten_elbow", "bend_elbow", "close_stance", "firm_wrist", "hold_wrist_cock"] as const;
export type FixId = (typeof FIX_IDS)[number];

export type Fix = { id: FixId; title: string; cue: string; drill: string };

export const FIXES: readonly Fix[] = [
  { id: "turn_shoulders_more", title: "Turn the shoulders further", cue: "Turn your shoulders to the side wall early.",
    drill: "Hit slow feeds. Get your shoulders round to the side wall before the ball reaches you, every time." },
  { id: "turn_shoulders_less", title: "Stay side-on for longer", cue: "Stay side-on through the ball. Don't spin open.",
    drill: "Hit slow feeds. Hold your finish side-on until the ball reaches the front wall." },
  { id: "contact_forward", title: "Meet the ball further in front", cue: "Hit the ball level with your front foot.",
    drill: "Hit slow feeds. Meet every ball level with your front foot, and hold the finish to check." },
  { id: "contact_back", title: "Let the ball come back further", cue: "Wait for the ball. Let it come to you.",
    drill: "Hit slow feeds. Wait until the ball is level with your front foot, then hit." },
  { id: "straighten_elbow", title: "Reach with a straighter arm", cue: "Let the arm extend through the ball.",
    drill: "Hit slow feeds a little further from your body, so you have to reach with a long arm." },
  { id: "bend_elbow", title: "Keep a softer elbow", cue: "Soft elbow at contact.",
    drill: "Hit slow feeds a little closer to your body, with a soft elbow at contact on every ball." },
  { id: "close_stance", title: "Close the stance", cue: "Step across so your feet point at the side wall.",
    drill: "Put a strip of tape on the floor where your front foot should land, and step across onto it on every ball." },
  { id: "firm_wrist", title: "Keep a firmer wrist", cue: "Hold the racket face steady through the ball.",
    drill: "Hit slow feeds at half pace, holding the racket face still through the ball." },
  { id: "hold_wrist_cock", title: "Keep the racket head up", cue: "Keep the racket head up until late.",
    drill: "Shadow the swing with the racket head up first, then hit, keeping it up until late." },
] as const;

export const fixOf = (id: FixId | null | undefined): Fix | undefined => FIXES.find((f) => f.id === id);
