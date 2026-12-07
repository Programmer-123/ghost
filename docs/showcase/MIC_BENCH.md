# Mic bench: can the watch's microphone tell how far away a sound was made?

**Exploratory, not a claim.** This is not one of the claims in `CLAIMS.md`. The reader prints its numbers and saves no file. It never touches `docs/showcase/results.json`, and the coach never reads it.

## The idea in four lines

A sharp sound made at the wrist (a clap, later a racket hitting the ball) reaches the watch's microphone almost at once. It reaches the phone's microphone after travelling to it at about 343 m/s, so 34 cm for every millisecond. Once the two clocks are tied together, the gap between the two sounds says how far from the phone the sound was made. This bench checks whether that works, before anything is built on it.

## The pass rule (fixed before any data)

With the 1 m claps as the clock tie:

1. the average of the five claps at each of 2, 3 and 4 m lands within **10 cm** of the tape, **and**
2. the wrist motion has **no gaps** while the microphone records.

If either fails, the idea waits.

The 10 cm is judged on the printed number (to 0.1 cm). A gap means no motion samples for more than 0.1 s (and more than 5 sample steps), the same rule the rest of Ghost uses. Missing motion at the start or end of the sound recording counts too, and the report lists it separately so you can tell it apart from a dropout in the middle.

## What you need

- The iPhone on its tripod with GhostCapture, as on court.
- The Apple Watch on your hitting wrist, with Sensor Logger **1.61 or later**. Version 1.61 added the watch's microphone. Version 1.68 fixed a bug that could corrupt the watch's sound file, so update first if you can.
- Nobody has checked that the Series 4 shows the Microphone switch. If it is not there in step 3, stop. The bench can't run on this watch, and that is the answer.
- A tape measure and four pieces of floor tape.
- A quiet room. Hard walls are fine.

## Steps

1. **Tape the floor.** Measure from the phone's bottom edge (where its microphone is) straight out along the floor. Put tape at 1, 2, 3 and 4 m.
2. **Set the phone's height.** If you can, put the phone at about chest height, where your hands will clap. The report says how much a height difference would change each mark.
3. **Set up the watch.** In Sensor Logger on the watch, swipe to **Watch Only Mode**. Turn on **Wrist Motion**, **Heart Rate** and **Microphone**. Heart Rate keeps the watch recording in the background. Set Wrist Motion to its fastest rate (gear icon).
4. **Start the watch first.** Tap **Start Recording** on the watch.
5. **Then start the phone.** Press **Record** in GhostCapture, as normal.
6. **Clap.** Stand on the 1 m tape, facing the phone, hands at chest height. Clap five times, about half a second apart. Walk to 2 m and clap five times. Then 3 m, then 4 m. Then walk back to 1 m and clap five more. Wait about 3 seconds at each mark before you clap, so each set of five stands apart.
7. **Stop both.** Stop GhostCapture, then stop the watch.
8. **Export the watch recording.** Keep the phone near the watch until no files are waiting. Open the recording in Sensor Logger on the phone and export it as **CSV in Zip File (Recommended, Always Complete)**, then **Save to Files**.
9. **Put the files on the Mac.** Make the bench folder once (from inside `services/`):

```
mkdir -p ../data/raw/bench-mic
```

Put two things in it, unchanged: the GhostCapture clip (`.mov`) and the watch's zip. Nothing else. The folder is git-ignored, so nothing in it is ever committed.

10. **Run the reader.** In a new terminal:

```
cd ~/ghost/services
```

```
source ~/ghost-env/bin/activate
```

```
python ../scripts/mic_bench.py
```

If you know the room's temperature, give it (it changes the speed of sound a little):

```
python ../scripts/mic_bench.py --temp-c 18
```

To pass the files by hand instead of using the folder:

```
python ../scripts/mic_bench.py ../data/raw/bench-mic/GC_clip.mov ../data/raw/bench-mic/2026-12-04_10-15-00.zip
```

To get the same numbers as JSON (still printed, never saved):

```
python ../scripts/mic_bench.py --json
```

Other options: `--marks 1,2,3,4,1` (the marks in the order you clapped), `--claps 5`, `--tie-m 1`, `--watch-audio PATH` (the watch's sound file, if the reader can't find it in the zip).

## What the report says

Here is the report from a made-up recording (that is why it says MOCK). Your numbers will differ.

```
MIC BENCH: EXPLORATORY, not a claim. Nothing is saved: not docs/showcase/results.json, not any file.
MOCK input: the watch export says it is made up.
Phone: IMG_0001.wav (48000 Hz, 36.51 s)
Watch: watch-export; sound Microphone.wav (22050 Hz, 42.01 s, pcm_s16le, 352 kb/s, read like the phone's sound)
Loudness: Microphone.csv (421 rows, 10.0 a second, column dBFS, -55.0 to -45.0); optional, only reported
Speed of sound 343.21 m/s at 20 C (ASSUMED: --temp-c not given).
Claps heard by both microphones: 25 (phone 25 sharp sounds, watch 25), in 5 groups for marks 1, 2, 3, 4, 1 m, 5 claps expected at each.

Clock tie (the 1 m groups; gap = phone onset - watch onset, each on its own clock):
  group 1 at 3.99 s: mean gap -4.997534 s, standard error 0.013 ms (0.4 cm)
  group 5 at 34.00 s: mean gap -4.998763 s, standard error 0.043 ms (1.5 cm)
  drift -41.0 ppm +- 1.5, corrected as a straight line (the watch's sound clock gains 41.0 microseconds a second on the phone's)

Distance from the phone (mean of each mark's claps; the tie rows set the clock):
  mark   measured   error     per-clap spread   standard error (tie part)   claps
  1 m    tie        -         0.6 cm            0.4 cm                      5 of 5 heard (5 expected)
  2 m    1.998 m    -0.2 cm   0.6 cm            0.7 cm (0.5 cm)             5 of 5 heard (5 expected)
  3 m    3.014 m    +1.4 cm   1.4 cm            1.3 cm (0.8 cm)             5 of 5 heard (5 expected)
  4 m    4.014 m    +1.4 cm   1.0 cm            1.4 cm (1.1 cm)             5 of 5 heard (5 expected)
  1 m    tie        -         2.6 cm            1.5 cm                      5 of 5 heard (5 expected)

Watch sound against watch motion (each clap is also a knock in the wrist accelerometer):
  offset: motion clock = sound clock + 0.3507 s at the middle of the claps (+- 0.29 ms), 25 of 25 claps matched to 25 knocks
  spread across claps: 1.43 ms (standard deviation); 1.40 ms rms about the trend; worst 2.56 ms
  trend: -1.7 ppm +- 27.4, so -0.06 ms from the first clap to the last
  by group, about the fit: 1 m +1.07 ms, 2 m -0.95 ms, 3 m -0.61 ms, 4 m -0.36 ms, 1 m +0.84 ms
  so this export's sound lines up with its motion to about 1.40 ms per clap (one motion sample is 10.0 ms)

Wrist motion while the microphone records (0.35 to 42.36 s on the export's clock, from the watch sound's length, put on the motion clock by the sound-to-motion offset):
  no gaps. 100 samples a second; largest step between samples 0.010 s (a gap is longer than 0.100 s).

Result: PASS. Every measured mark (2, 3, 4 m) is within 10 cm of the tape, and the wrist motion has no gaps while the microphone records.

Assumptions:
  - ...
```

Line by line:

- **Phone, Watch.** Which files it read, their sample rates and lengths, and the watch file's codec and bit rate. "read like the phone's sound" means the repo's own reader decoded it. Under 16 kHz it says the watch's timing is coarser.
- **Loudness.** The watch's loudness file, if the export has one. It is only reported, never used for a distance.
- **Speed of sound.** 343 m/s at 20 C. It says ASSUMED unless you gave `--temp-c`.
- **Claps heard by both microphones.** Only claps both microphones heard are used. They are grouped by the pauses between marks.
- **Clock tie.** The two 1 m groups. "Gap" is the phone's onset time minus the watch's, each on its own file's clock, so it can be seconds. The two groups give the clocks' offset and their drift (how fast one clock runs against the other). The standard error after each group is the tie's own uncertainty.
- **Distance from the phone.** One row per group. "measured" is the mean of that mark's claps. "error" is measured minus the tape. "per-clap spread" is how much single claps scatter. "standard error" is how well the mean is known, and the part in brackets comes from the tie. "claps" says how many were used, heard and expected.
- **Watch sound against watch motion.** Every clap is also a knock in the wrist accelerometer. This lines the watch's sound file up with its own motion samples: the offset between the two clocks, how much it scatters from clap to clap, and whether it drifts over the recording. It answers "can this watch's sound be lined up closely with its motion?".
- **Wrist motion while the microphone records.** Gaps in the motion samples during the sound recording: how many, the largest, and where (on the export's clock and in the phone clip).
- **Result.** PASS or FAIL against the rule above, with the reason for a FAIL.
- **Assumptions.** Each assumption, with how much it could move the numbers.

## When it can't measure

It prints `Could not measure: ...`, says nothing was saved, and exits with a non-zero code. The usual reasons:

| Message | What happened | What to do |
|---|---|---|
| `No bench recording yet` | The clip or the zip is not in `data/raw/bench-mic/` | Put both there |
| `No sound file (...) in ...` | The export has no sound file | Check Microphone was on in Sensor Logger on the watch. If the sound file is somewhere else, pass `--watch-audio PATH` |
| `... holds 2 sound files ... nothing in their names says which is the watch's` | More than one sound file and no way to tell | Pass `--watch-audio` with the watch's one |
| `Found 4 clap groups, but --marks ... expects 5` | A set of claps was missed, or two sets ran together | It lists each group it found with its start time. Clap again with longer pauses, or set `--marks` to what you did |
| `Too few claps` | Fewer than 3 sharp sounds, or too few heard by both microphones | Clap louder, closer to the watch's microphone, in a quieter room |

## What is known about the watch's sound file, and what is assumed

Confirmed:

- Sensor Logger 1.61 (13 July) says "Introducing audio recording on watches", and that it "works in standalone recording and in combined Phone + Watch recording modes" (standalone is what the watch app calls Watch Only Mode). It "logs audio file and dBFS, like the already existing Microphone sensor on the phone". In combined mode "the recording itself is only transferred after the recording ends". Source: the app's App Store version history, https://apps.apple.com/gb/app/sensor-logger/id1531582925, read on 3 Dec 2026.
- Sensor Logger 1.68 (7 October) "fixes a bug where the audio file from the Apple Watch can be corrupted". Same source.
- The watch app "requires watchOS 9.4 or later", so it runs on the Series 4's watchOS 10.6. The newest version on that day was 1.68.1. Same source.
- A phone recording's zipped export holds `Microphone.csv` and `Microphone.mp4` (the sound). Source: the README of a third-party viewer for Sensor Logger exports, https://github.com/CaptureProjectAdmin/CaptureDataVisualizer. That is for the phone, not the watch, and not from the app's author.

Assumed, because nobody has seen a watch export with sound yet:

- **That the Series 4 can record sound in the app.** The version note says "watches" and names no model.
- **The sound file's name and format.** The reader finds it by its extension (m4a, wav, caf, mp4, aac or mp3) anywhere in the zip or folder. It skips names with "camera" or "video". With more than one, a name with "watch" wins, then one with "microphone", "mic", "audio" or "sound". If that still leaves a tie, it stops and asks for `--watch-audio`. It never guesses.
- **The loudness file** (`Microphone.csv` with a dBFS column, like the phone's) is optional. It is only reported.
- **Where the sound file's time zero sits on the motion clock.** This is never assumed. The claps measure it.
- **The hands to watch distance**, 0.10 m. It cancels in the distances. It only shifts the sound against motion offset, by about 0.3 ms.

## What else to know

- **Hands at the phone's height.** The tape is along the floor, the sound travels in a straight line. If your hands are 0.3 m above or below the phone's microphone, the 2 to 4 m results read about 2 to 3 cm short. The report prints the exact figure for each mark.
- **Temperature.** Each degree off moves the 4 m mark by about 0.5 cm.
- **Quiet claps read slightly late.** On made-up recordings the sound detector times a quieter sound a little later. A clap at 4 m is quieter at the phone than one at 1 m, so the 4 m mark reads about 1 cm long. A real room may do more. This is part of what the bench tests.
- **Compression can spoil the timing.** The report prints the watch file's codec and bit rate (for example `aac, 64 kb/s`). On made-up claps, with the watch's copy compressed by ffmpeg's AAC encoder, compression alone was enough to fail the bench. At 128 kb/s and 44.1 kHz all six recordings stayed within about 4 cm. At 64 kb/s and 44.1 kHz all six had a mark 23 to 59 cm off. At 22 kHz, two of six at 85 kb/s had a mark 73 or 82 cm off, and all six at 32 kb/s were 62 to 137 cm off. The watch's own encoder was not tested. So if the watch's file is compressed and a mark is far off with a huge per-clap spread, that is the likely cause, not the idea itself. The report adds a `note:` line under the watch's line whenever the file is compressed, and says so again beside a FAIL. Note the codec and bit rate when you report the result.
- **A zipped, compressed sound file** (an `.m4a` inside the `.zip`) is copied to your computer's temporary folder for decoding and deleted straight away. Nothing is kept. To avoid even that, unzip a copy and pass `--watch-audio PATH`.

## The `--hits` mode (for later, on court)

Record "claps, a few forehands, claps" with the watch's microphone on, clapping at the hitting spot. Then:

```
python ../scripts/mic_bench.py CLIP WATCH_ZIP --hits --distance-m 4.2
```

`--distance-m` is the tape distance from the phone to where you clapped. The claps tie the clocks. For each racket sound both microphones heard, it prints the distance from the phone to the contact point, then the mean and the spread. It uses two ASSUMED distances, printed on screen: watch to strings 0.55 m (`--watch-to-strings-m`) and watch to clapping hands 0.10 m (`--watch-to-hands-m`). Every hit moves by as much as either is off. Racket sounds it could not pair are listed with the reason.

## Tests

The tests use made-up recordings only: the same claps on two clocks, with a drift and an offset, and a made-up wrist motion file with a knock at each clap. From inside `services/`:

```
python -m pytest -q micbench/tests
```
