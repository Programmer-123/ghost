# Coach before-and-after clips: the ask and the consent form

**DRAFT. Not sent.** aryan sends it himself, starting with his tennis pro contact. Nothing
here has been checked by a lawyer: read the startup consent and privacy kit
(docs/frontier/TEACHLOOP.md, "Consent and ethics") before the first clip arrives.

## Why this is the gold mine

Open datasets show what experts do differently from beginners. They can't show which change
a coach actually asked for, or whether it worked. A coach's own lesson clips can: every pair
is one real tweak, chosen by a professional, on a real recreational player, with a before and
an after. Ten coaches with twenty pairs each is a dataset nobody has.

## The message (for aryan to send)

> Subject: Could your lesson clips help build a fairer swing coach?
>
> Hi [name],
>
> I'm building Ghost, a phone-based coach that films a stroke, measures it, and shows the
> player one fix as a "ghost" of themselves making it. The thing I most want it to learn is
> the change a real coach would make, not a textbook ideal.
>
> Would you share a few before-and-after clips from your own lessons? For each one I'd need:
> the clip before the change, the clip after, and one line on what you asked the player to do
> and how it went. Phone video is perfect. Twenty pairs would already be a big help, and five
> is a great start.
>
> What I promise:
> - Only clips where the player (or a parent, for anyone under 18) has signed the attached form.
> - Ghost keeps skeletons and numbers. The video is deleted once the skeleton is made, unless
>   you and the player tick the box to keep it.
> - No names. Each player gets a code.
> - You're credited as a contributing coach if you want, and you get Ghost's analysis of every
>   pair you send, free.
> - You can withdraw any clip at any time by emailing me.
>
> If it's useful, I can show you what Ghost makes of one of your pairs before you decide on
> the rest.
>
> Thanks,
> aryan

## What each pair needs (the coach-tweak-v1 record)

One small JSON file per pair, checked by `python -m strokebank.coachtweak check <file>`:

```json
{
  "schema": "coach-tweak-v1",
  "coach": "C01",
  "player": "P12",
  "sport": "tennis",
  "stroke": "forehand",
  "player_level": "recreational",
  "before_clip": "C01-P12-0001-before.mov",
  "after_clip": "C01-P12-0001-after.mov",
  "tweak": "Turn your shoulders earlier, before the ball bounces",
  "cue": "Show me your back",
  "minutes_between": 10,
  "coach_verdict": "better",
  "measured_result": "",
  "player_under_18": false,
  "coach_tiers": ["improve_ghost", "research"],
  "player_tiers": ["improve_ghost", "research"]
}
```

- `coach` and `player` are codes. Names never go in the record or the file names.
- `tweak` is in the coach's own words; `cue` is what was said to the player, if different.
- `coach_verdict` is one of better, same, worse, mixed. `measured_result` is free text for a
  ball result if one was measured (e.g. "6/10 deep, was 3/10"), else empty.
- `coach_tiers` are the boxes ticked in Part A, `player_tiers` those in Part B, with the same
  names as Ghost's ghost-consent-v1 record (services/report/consent.py). A pair is usable at
  all only if both include `improve_ghost` or `research`.

## Consent form (one per player, plus one per coach)

### Part A: the coach (once)

I, the coach, confirm that:

1. I filmed these clips during my own lessons, and I own them or have the right to share them.
2. Every player in a clip I send has signed Part B (a parent or guardian for anyone under 18).
3. I give Ghost a free, non-exclusive licence to make skeletons and numbers from my clips, and
   to use them as I tick below:
   - [ ] to improve Ghost's coaching (`improve_ghost`)
   - [ ] for research, and to publish results that don't identify anyone (`research`)
   - [ ] for commercial use, including licensing anonymised data to other companies (`commercial`)
4. I can withdraw any clip, or all of them, by email. Ghost then deletes the clip, its skeleton
   and its numbers within 30 days, except results already published in anonymised form.
5. Credit me as a contributing coach: [ ] yes, as ________ [ ] no

Signed ________  Date ________

### Part B: the player (once per player)

My coach would like to share video of my strokes with Ghost.

- What is kept: a stick-figure skeleton and numbers about my stroke. The video itself is
  deleted after the skeleton is made unless I tick "keep the video".
- Who sees it: Ghost's team. Never with my name.
- How long: until I ask for it to be deleted, and no more than 5 years.
- My rights: I can see what is held about me, have it corrected or deleted, or withdraw at any
  time, by emailing [contact]. Withdrawing doesn't affect my lessons.

I agree to (tick each one you agree to):
- [ ] skeletons and numbers from my clips used to improve Ghost (`improve_ghost`)
- [ ] used for research, and anonymised results published (`research`)
- [ ] used commercially, including licensing anonymised data to other companies (`commercial`)
- [ ] keep the video as well as the skeleton (`keep_data`)

Player signature ________  Date ________
If the player is under 18: parent or guardian ________  Date ________

### Notes for aryan (not part of the form)

- UK GDPR: video of a person is personal data. Lawful basis here is consent, so it must be
  as easy to withdraw as to give, and each use is a separate tick. Keep the signed forms
  where the consent kit says, never in this repository.
- Under-18s: get a parent's signature, and leave children's clips out of the commercial tier
  until the kit has been checked by someone qualified.
- A clip only counts toward anything sold if both the coach (Part A) and the player (Part B)
  ticked `commercial`. `python -m strokebank.coachtweak check` enforces this in `commercial_ok`.
