# A second camera beside the phone (the iPad)

## What it is

The iPhone behind the player stays the only camera the counted measurement reads. An iPad running the same
GhostCapture app films from another side, as extra data for the two-view and racket-face work. One command,
`python -m secondcam.hometest`, checks from a short clap recording that the iPad, the watch and the iPhone can
all be put on one clock.

Everything here is **report only**. Nothing in `services/secondcam/` is read by the hit table, the model, the
coach or the trials.

## Set the iPad up (once, about 10 minutes)

1. Plug the iPad into the Mac with the cable. On the iPad tap **Trust**.
2. Open the GhostCapture project in Xcode. It is the same project as the phone's, with no code change:

   ```bash
   cd ~/ghost/apps/GhostCapture && xcodegen generate && open GhostCapture.xcodeproj
   ```

3. In Xcode's top bar choose the **GhostCapture** scheme and the **iPad**, then press **Run**.
4. The first time, the iPad asks for Developer Mode: Settings > Privacy & Security > **Developer Mode**, turn it
   on, let it restart, then tap **Turn On**. If the iPad says "Untrusted Developer", open Settings > General >
   **VPN & Device Management**, tap your Apple ID, then **Trust**, and press Run again.
5. Allow the camera and the microphone.

The app is built for the iPhone, so on the iPad it opens in a phone-sized window. That is expected. The
recording itself is full size. If the iPad has no 1920x1080 at 240 frames a second, the app records the best
the iPad has and says so on screen. The home test prints the real rate.

Then, in the app on the iPad:

- **Upload to Mac:** leave the address and the token **empty**, and turn **Send to Mac after Stop off**. A clip
  only reaches the counted hit table by being sent to the Mac, so an iPad that cannot send cannot touch it.
- Leave the **Watch** switch off. The watch belongs to the iPhone.
- Block name: type `PAD01`. It counts up by itself, and the files are easy to tell from the phone's.
- Shutter **1/1000 s**, point it, then **Lock**, as on the phone.

Keep GhostCapture as the only app on the iPad's screen while it records. If another app shares the screen,
iPadOS can take the camera away, and the app stops the recording and says "camera interrupted".

Apple's spec pages list 1080p at 240 frames a second for every 11-inch iPad Pro. The app needs iOS 17 or
later.

Free signing lasts 7 days on the iPad too. Run it from Xcode again when the app stops opening.

## The home test (about 5 minutes)

**Record**

1. Stand the iPhone and the iPad where both can see and hear you, 2 to 3 metres away.
2. For all three devices: wear the watch, tap **Arm** in Ghost on the watch, and turn on the **Watch** switch in
   the iPhone app. To test the two cameras only, skip this step.
3. Press Record on both devices, in either order.
4. Clap three times, about half a second apart, with your hands in view of both cameras.
5. Wait 70 seconds or more. Stand still or shadow swing.
6. Clap three times again, then stop both recordings.
7. On the iPhone, when it asks how many hits you played, tap **Don't send**. A clip sent to the Mac would land
   in your newest session folder and add a line to claim C6's log.

**Send the files to the Mac**

8. On each device tap **Share** and AirDrop to the Mac. The iPhone sends the clip, its sidecar and the watch
   files. The iPad sends the clip and its sidecar. They land in `~/Downloads`. The test only reads them.

**Run it**

```bash
cd ~/ghost/services && source ~/ghost-env/bin/activate && python -m secondcam.hometest ~/Downloads
```

The checkout has to be on the latest main. If it says `No module named secondcam`, run `git pull` in that
folder first.

It finds the newest pair of recordings that overlap in time. Other videos in the folder are never opened.
Three things you can add:

- `--main-distance-m 2.0 --second-distance-m 2.5`: the distance in metres from your hands to the iPhone and to
  the iPad, if you measured them. Sound takes about 2.9 ms to travel each metre, and this takes that out.
- `--video-check`: also finds the frame where your hands meet in both videos and compares the pictures with the
  sound. It takes about a minute longer.
- `--json ~/ghost/data/processed/frontier/secondcam/hometest.json`: keeps the numbers.

**What a good result looks like.** This one is from made-up sound, so it is labelled MOCK:

```text
Second camera home test (MOCK, report only)

What each device recorded:
  GC_20261203T180000Z_B01.wav: iPhone17,3, 1920x1080, 240.0 frames a second, shutter 1/1000 s, 0 dropped frames
  GC_20261203T180002Z_PAD01.wav: iPad13,18, 1920x1080, 240.0 frames a second, shutter 1/1000 s, 0 dropped frames

Sound tie: GC_20261203T180002Z_PAD01.wav (iPad13,18) against GC_20261203T180000Z_B01.wav (iPhone17,3)
  used the claps: 6 on the phone, 6 on the second device, 6 matched
  the two clocks tie to 0.02 ms (rms), worst 0.03 ms, over 72 s. One frame at 240 a second is 4.17 ms.
  drift between the two clocks: 12.3 parts per million
  the devices' own clock times were 43 ms away from what the sound says. That is why the tie uses sound.
  sound travel: not taken out. The offset still holds about 2.9 ms for every metre of difference
    between the two distances from your hands. The spread is not affected.
  PASS: the second device's frames can be put on the phone's clock (bar: 1 ms)

Watch tie: GC_20261203T180000Z_B01_watch against GC_20261203T180000Z_B01.wav
  MOCK: auto knocks matched to sounds
  6 matched over 71.9 s: rms 0.01 ms, worst 0.03 ms
  offset 1.9991 s at phone 39.0 s (+-0.01 ms); drift 0.3 ppm
  sound delay 0.00 ms: no distance given: the offset includes the sound's travel time (about 2.9 ms per metre)
  PASS: the bar is 3 ms (rms) with 3 or more matched knocks

RESULT: all three devices on one clock: yes
```

**If it says FAIL or "not yet"**

| It says | What to do |
|---|---|
| every clip found comes from one side | One device's files have not arrived. Share from that device again. |
| no phone clip overlaps a second-device clip in time | The two were not recording at the same time. Record again. |
| only N sharp impacts found | The claps were too soft or too few. Clap sharply, three times at each end. |
| looks like slowed-down slow-motion audio | The file came through Photos. Use the app's **Share** button. |
| the spread is above 1 ms | One device heard echoes more than your hands. Clap in the open, facing both. |
| drift: not measured | The two sets of claps were under 60 seconds apart. The tie still holds for a short clip. |
| Watch tie: not done | The Watch switch was off, or the watch's files have not arrived on the phone yet. |

## How the tie works

Each device stamps its sound and its frames on one capture clock. So a time on a device's sound clock is also
a time on its video. The two devices' clocks are tied by sounds that both hear:

    second seconds = offset + (1 + drift) x phone seconds

1. The claps are found in both recordings with the repo's own detector (`acoustic.onsets`, `acoustic.events`).
   A run of claps is 3 to 8 sharp sounds, evenly spaced 0.2 to 0.8 s apart. If no claps are recognised, every
   sharp sound is used, and the report says so.
2. The two lists are matched with `sync.clocks.fit_clocks`, the fit the watch sync already uses. The first
   guess comes from each sidecar's `clock.first_audio_sample_utc_ms`. The devices' own clocks are only good to
   tens of milliseconds, which is why they are a first guess and the sound is the answer.
3. A straight line is fitted through the matched times. A matched sound more than 5 robust standard deviations
   from the line, and at least 0.5 ms from it, is left out and listed: one device picked an echo. The drift is
   fitted when there are 3 claps near each end, 60 s or more apart. Otherwise it is held at zero.
4. **Sound travel.** A clap reaches each device `distance / 343 m/s` after it is made. With both distances
   given, that is taken off each side first. Without them the offset still holds
   `(second distance - phone distance) / 343 m/s`, about 2.9 ms a metre. The spread around the line is not
   affected, because every clap is made at the same spot.
5. **The picture check** (`--video-check`) uses `sync.clap_check`: in each video, the moment the palms stop
   closing. For each clap seen by both cameras, the clock difference by the pictures is compared with the
   line from the sound. Light takes no time, so with the distances given the two should agree. Without them,
   the difference is the sound-travel term, and the report turns it into metres.

## The bars

These were fixed on 3 Dec 2026, before any real two-device recording existed.

| Check | Bar | Label of the number |
|---|---|---|
| Cameras: spread of the matched sounds around the line | rms at most 1.0 ms | MEASURED on a real recording |
| Cameras: how many matched sounds | at least 3 kept, and at least two thirds of those matched | MEASURED |
| Cameras: only one way to line the claps up | or the devices' own clocks agree with it to 0.1 s | MEASURED |
| Watch against the phone (claim C3's target) | rms at most 3 ms, at least 3 matched knocks | MEASURED |
| Picture check, distances given | within one frame (report only, never part of PASS) | MEASURED |

One frame at 240 a second is 4.17 ms. A racket head at 30 m/s moves 3 cm in 1 ms, which is why the bar for the
two cameras is 1 ms and not one frame.

## On court

- Copy the iPad's clips and sidecars by cable (Finder > the iPad > Files > GhostCapture) into
  `~/ghost/data/raw/second/<session>/`. **Never** into `data/raw/sessions/<session>/phone/`: that is the folder
  the counted measurement reads.
- Clap three times at the start and at the end of every block, in view of both cameras. You already do this
  for the watch.
- The two devices count their own blocks. Recordings are paired by when they were made, never by block name.
- To check every block of a session:

  ```bash
  cd ~/ghost/services && source ~/ghost-env/bin/activate && python -m secondcam.hometest ../data/raw/sessions/<session>/phone ../data/raw/second/<session> --all
  ```

  It only reads. On court the claps are made at one spot and the hits at another, so this check uses the claps.

## The checks behind this tool

There are two layers. Both run on made-up takes with known answers (MOCK): two devices that hear the same
claps, with a planted start gap, a planted drift, a wrong device clock and a different distance to each. The
takes are made by `services/secondcam/synth.py`.

### 1. Tests

`services/secondcam/tests/` has 40 tests (about 20 seconds). They assert that:

- the offset comes back to within 0.3 ms, with and without the distances, and a 12 ppm drift to within 4 ppm;
- an echo picked on one device is left out and listed, and the take still passes;
- a take passes only when the spread is under the bar, most matched sounds are kept and the line-up is certain;
- a device clock that is seconds wrong cannot pull the tie onto half the claps;
- too few claps, one device only, recordings that do not overlap and unreadable watch files each fail with a
  plain reason, and a failed watch tie never hides the cameras' result;
- other videos in the folder are never opened, and nothing is written beside the clips;
- the picture check recovers a camera that stamps its frames 2 frames late, and says how sure it is;
- real `.mov` files are read through ffmpeg.

### 2. Known-answer checks

Twenty random takes per check. Every bar below was written down before the first run, and nothing was tuned
afterwards. It takes about a minute:

```bash
cd ~/ghost/services && source ~/ghost-env/bin/activate && python -m secondcam.validate --synthetic
```

| Check | What it asks | Result (MOCK, 20 takes each, seed 0) | Bar | Verdict |
|---|---|---|---|---|
| H1 | The clock difference is found (claps 70 s apart, distances given) | 95% within 0.018 ms, 20 of 20 tied | at most 0.3 ms, all tied | PASS |
| H2 | The drift between the two clocks is found | 95% within 0.53 ppm, 20 of 20 fitted | at most 5 ppm, all fitted | PASS |
| H3 | A clean take passes | 20 of 20 | at least 95% | PASS |
| H4 | A short take (claps 7 s apart, drift held at zero) still ties | 20 of 20 pass, 95% within 0.031 ms | at least 95% pass, at most 0.3 ms | PASS |
| H5 | An echo picked on one device is left out, and the tie stays right | 20 of 20 left out, 95% within 0.024 ms | at least 95% left out, at most 0.3 ms | PASS |
| H6 | Two recordings of different claps never pass | 0 of 20 passed | 0 | PASS |
| H7 | A second device whose own clock is 0.5 to 60 s wrong still ties | 20 of 20 pass, 95% within 0.029 ms | at least 95% pass, at most 0.3 ms | PASS |
| H8 | A take that PASSES is never far from the truth (every take of H1, H4, H5, H7 and H9) | 0 of 100 passes off by more than 0.5 ms, worst 0.162 ms | 0 | PASS |
| H9 | A hard room on the second device (echoes, 12 dB quieter, duller, noisier) | 20 of 20 pass, 95% within 0.147 ms | none | REPORT |
| H10 | The picture check finds frames stamped 0, 2 or 3 frames late, and flags the late ones | 18 of 18 within 1 ms, 18 of 18 flagged rightly | all | PASS |
| H11 | The picture check with 1.5 px of pose jitter: its error on one take of 6 claps | sd 0.41 ms, 95% within 0.99 ms | none | REPORT |
| H12 | A device that hears an echo 8 times louder than the claps, 6 ms later: the sound tie is fooled, and the picture check catches it | sound tie late by 6.0 ms with 20 of 20 passing; picture check flags 20 of 20 | at least 95% flagged | PASS |

H12 is the tool's known weak spot, kept in the table on purpose. See limit 3.

The same checks read the bars from a real recording. Use this after the home test, with the two distances:

```bash
cd ~/ghost/services && source ~/ghost-env/bin/activate && python -m secondcam.validate --real ~/Downloads --main-distance-m 2 --second-distance-m 3 --video-check
```

It prints R1 (the spread), R2 (how many sounds stayed on the line), R3 (one line-up only), R4 (the drift), R5
(the devices' own clocks against the sound), R6 (the watch) and R7 (the pictures against the sound). R1 to R3
and R6 have bars. The rest are reported. A real recording has no known answer, so these lines are labelled
MEASURED and say how well the clocks agree with each other, not how right they are.

## Limits

1. **No real two-device recording has been through this yet.** Every number above is MOCK. The first real one
   is the home test itself.
2. The tie is only as good as the sound-travel correction. At home that needs the two distances. On court the
   two-view package takes them from the court's lines (`docs/frontier/TWOVIEW.md`, once merged).
3. **An echo much louder than the clap itself fools the sound tie.** The tool times each clap at the first sharp
   rise. It stays right with echoes up to 4 times louder than the direct sound (MOCK). If a device hears every
   clap's echo 8 times louder than the clap, 6 ms later, it times the echo: the take still PASSES and is 6 ms
   late (check H12). That needs something between the clapper and the device, or a device pointed at a wall.
   Keep a clear line from the hands to both devices, and use `--video-check`: the pictures do not hear echoes,
   and they flagged every such take.
4. The picture check times each clap to about 1 ms on made-up poses with 1.5 pixels of jitter, and needs both
   hands in both pictures. It is a check for whole-frame mistakes, not a finer clock than the sound.
5. Each recording needs its own claps. A tie from one block says nothing about the next block.
6. It assumes each device's frames and sound share one clock, as the app's sidecar says. The picture check is
   what tests that on the iPad.
7. Two iPhones of the same model cannot be told apart by their sidecars. Name the two clips yourself, the
   main phone's first.
