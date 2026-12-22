# GhostCapture

A small iPhone app that records exactly what Ghost needs, and writes down what it recorded.

- 1920x1080 at 240 fps from the back wide camera. If the phone has no such format, it records the best high-frame-rate format and says so on screen.
- Shutter 1/1000 s by default (1/500 to 1/2000 to pick). **Lock** freezes exposure, focus and white balance until you unlock or close the app. ISO is shown.
- Sound at 48 kHz, uncompressed, in measurement mode, which turns off the automatic gain and voice processing. The stock Camera app seems to turn its volume down after a loud sound, which blurs the timing of the next one.
- One big Record button, and the volume buttons do the same (iOS 17.2 or later). Blocks stop by themselves at 4 minutes. The screen shows the time, free storage and how hot the phone is.
- Two guide lines to drag onto the service line and the tin, so every session is framed the same way.
- Each clip is a `.mov` (HEVC video, raw sound) with a `.json` sidecar beside it. The sidecar holds the phone model, iOS version, resolution, frame rate, shutter, ISO, lens, orientation, the block name, the UTC time of the first frame and of the first sound sample, and **every frame's time**, so a dropped frame can never shift the later ones (audit H3).

- An optional Apple Watch app, GhostCaptureWatch, records the wrist with each clip ([below](#the-watch-app-optional)). Off unless you turn on the phone's **Watch** switch.

No accounts, no analytics, no third-party packages.

## Set it up (one time, about 45 minutes, most of it waiting)

You need a Mac with Xcode, your iPhone, and its cable.

1. Free up space on the Mac. Xcode needs about 35 GB free while it installs. System Settings > General > Storage shows what is big.
2. Open the App Store on the Mac, search for **Xcode**, and click Get. It is a large download.
3. Open Xcode once. Agree to the licence. When it asks which platforms to add, you only need iOS. You can skip the simulators.
4. In Terminal, install XcodeGen (it turns `project.yml` into an Xcode project):

   ```bash
   brew install xcodegen
   ```

5. Make the Xcode project and open it:

   ```bash
   cd ~/ghost/apps/GhostCapture && xcodegen generate && open GhostCapture.xcodeproj
   ```

6. In Xcode, open Xcode > Settings > Accounts, click **+**, choose Apple ID, and sign in. A free account is fine.
7. In the left column click the blue **GhostCapture** project, then the **GhostCapture** target, then the **Signing & Capabilities** tab.
8. Tick **Automatically manage signing**, and set **Team** to your name with "(Personal Team)".
9. If Xcode says the bundle identifier is not available, change the end of **Bundle Identifier** to any word of your own, for example `com.ghostcapture.aryan2`.
10. Plug the iPhone into the Mac with the cable. On the iPhone, tap **Trust** and enter your passcode.
11. On the iPhone, open Settings > Privacy & Security > **Developer Mode**, turn it on, and let the phone restart. After the restart, tap **Turn On** when asked. The Developer Mode switch only appears after the phone has been plugged into Xcode once.
12. In Xcode's top bar, click the device menu (next to "GhostCapture") and choose your iPhone.
13. Press **Run** (the triangle, or Cmd+R). The first build takes a few minutes.
14. If the phone says "Untrusted Developer": open Settings > General > **VPN & Device Management**, tap your Apple ID under Developer App, then **Trust**. Press Run in Xcode again.
15. The app asks for the camera and the microphone. Allow both.

**Free signing expires after 7 days.** The app then stops opening. Plug the phone in and press Run in Xcode again on **Tue 8 Dec**, before the trials on Wed 9 Dec.

## Record

1. Put the phone on the tripod in landscape, with its charging port on your right.
2. Drag the two guide lines onto the service line and the tin on the front wall.
3. Pick the shutter (1/1000 s unless the court is dark), point at the court, and press **Lock**.
4. Type the block name. It counts up by itself after each recording (B01, B02, ...). On trial day use **T01 to T20 only**, never the condition's name, so the coach can't learn it from a file name.
5. Press Record, or a volume button. Clap three times in view of the camera at the start **and at the end** of every block.
6. Press stop, or let it stop at 4 minutes. The last clip's line shows its length and how many frames were dropped.

## Get the files off the phone

- **Finder (best for big clips):** plug the phone in, open Finder, click the iPhone in the sidebar, open the **Files** tab, open GhostCapture, and drag the `.mov` and `.json` pairs into `~/ghost/data/raw/...`. A 4-minute block is about 2 GB.
- **Share:** the Share button sends the last clip and its sidecar by AirDrop or to Files. These are the original files, not a re-encoded copy.
- **Upload to Mac:** the button sends the last clip and its sidecar to the Ghost service on your Mac ([Upload to Mac](#upload-to-mac)). With **Send to Mac after Stop** on, the phone sends each clip by itself and shows what the Mac measured ([Phone as remote](#phone-as-remote)).

## Check a clip

```bash
cd ~/ghost/services && source ~/ghost-env/bin/activate && python -m capture.check ../data/raw/bench/GC_*.mov
```

It reads the file and the sidecar beside it and prints yes or no for: 240 fps (measured from the frame times), 48 kHz raw sound, complete sidecar, no dropped frames, and whether the sidecar's frame list matches the file.

## The watch app (optional)

GhostCaptureWatch records the wrist itself, so Sensor Logger is not needed. Until it has worked on your own watch, **Sensor Logger stays the fallback** for the pilot and the trials: the phone's **Watch** switch is off by default, and with it off GhostCapture records exactly as before.

- It records the watch's motion at the highest rate the watch gives (it asks for 100 Hz and writes down what it got): acceleration, gravity, rotation rate and the attitude quaternion, each with the watch's own time stamp. The file is `WristMotion.csv` in Sensor Logger's watch layout, so `wrist.load`, `wrist.watch_export` and `sync.run` read it unchanged.
- It keeps running with your wrist down: a squash workout session (nothing is saved to Health), or a one-hour session if HealthKit is not allowed.
- With the **Watch** switch on, the phone's Record button starts and stops the watch too. The watch also has its own Record button.
- Clock pings: at the start and the end of each recording the watch pings the phone 12 times and keeps each round trip's four times. The phone saves its own copy at once as `<clip>.watchclock.json` beside the clip, with the chosen offset and its bound (plus or minus half the shortest round trip). The clip's sidecar names that file under `watch`.
- After you stop, the watch sends two files, which land beside the clip as `<clip>_watch/`: `WristMotion.csv`, and `watch.json` (the watch, its watchOS, the rate asked for and achieved, samples, gaps, what kept it running, and the clock pings).

**Keep clapping.** Bluetooth round trips take tens of milliseconds, so the pings are only a first guess and a cross-check against the 3 ms target (C3). Three claps at the start and the end of every block stay the fine sync, unless the bench test below shows the pings alone are good enough.

### Put it on the watch (about 20 minutes)

With a free Apple account (a Personal Team), the watch app goes on **straight from the Mac, over Wi-Fi**. The phone can't pass it on: the watch refuses an app with a free profile when it arrives through the phone. On 2 Dec the Watch app's Install kept going round, the watch showed Ghost greyed out at about 75% and then "Unable to install", and the phone's log said `MIInstallerErrorDomain` error 111. With a paid Apple Developer Program membership the phone can install it ([below](#with-a-paid-developer-account-through-the-phone)).

1. `Local.xcconfig`, beside `project.yml`, holds your team (`DEVELOPMENT_TEAM = J4QN88V54N`). It is git-ignored, and every regenerated project reads it. If Xcode has the project open, close it (File > Close Project), then make the project again:

   ```bash
   cd ~/ghost/apps/GhostCapture && xcodegen generate && open GhostCapture.xcodeproj
   ```

   If Signing & Capabilities shows **Team: None** on either target, pick your Personal Team there.
2. Plug the iPhone in. In Xcode's top bar choose the **GhostCapture** scheme and the **iPhone**, and press **Run**. That installs the phone app and builds the watch app with it.
3. On the watch, turn on Developer Mode: Settings > Privacy & Security > Developer Mode. Let the watch restart, then confirm.
4. Put the Mac and the watch on the same 2.4 GHz Wi-Fi network, one that lets devices reach each other: a Series 4 can't use 5 GHz, and university or other enterprise Wi-Fi blocks device-to-device traffic. A phone hotspot with Maximize Compatibility on works. Turn the iPhone's Bluetooth off so the watch stays on Wi-Fi, and keep the watch on its charger.
5. In Xcode choose the **GhostCaptureWatch** scheme and your watch, and press **Run**. The first time, Xcode prepares the watch, which can take 10 minutes or more. Until Xcode has connected, it lists the watch as "OS version lower than deployment target", because it can't read the watch's watchOS yet. That label is about the connection, not about watchOS 10.6.
6. If the watch says the developer is not trusted, trust it on the iPhone as you did for the phone app (Settings > General > VPN & Device Management). Turn the iPhone's Bluetooth back on.
7. On the watch, open Ghost and tap **Arm**. Allow Workouts the first time Health asks. **Armed** (cyan) means it keeps running with your wrist down.
8. In GhostCapture on the phone, turn on the **Watch** switch under the block name. It should say "Watch: ready".
9. Record as usual, claps included. While recording, the status line shows the watch's samples and rate.
10. Files: in Finder, `<clip>_watch` and `<clip>.watchclock.json` sit beside the clip. The Share button sends them too (the folder as a zip). Check one:

    ```bash
    cd ~/ghost/services && source ~/ghost-env/bin/activate && python -m wrist.watch_app ../data/raw/bench-watch/<clip>_watch --clip ../data/raw/bench-watch/<clip>.mov
    ```

- If signing fails on HealthKit, add the line `GHOST_WATCH_ENTITLEMENTS =` to `Local.xcconfig`, run `xcodegen generate` again and press Run. The watch then uses the one-hour session instead of a workout.
- Free signing lasts 7 days, on the watch too, and Xcode may keep using a profile until it runs out. The profiles made on 2 Dec run out on Wed 9 Dec (the phone app's at 18:04 UTC, the watch app's at 22:27 UTC). On Mon 7 or Tue 8 Dec, move the old profiles aside so that Xcode makes fresh 7-day ones, then do steps 2, 4 and 5 again.

  ```bash
  mkdir -p ~/old-profiles && mv ~/Library/Developer/Xcode/UserData/Provisioning\ Profiles/*.mobileprovision ~/old-profiles/
  ```

- A recording stays on the watch until the phone has both files. If some did not arrive, the watch shows **Send N again**.

#### With a paid developer account, through the phone

The phone app carries the watch app, so with a paid membership the phone passes it on over Bluetooth and the Mac and the watch never need to share a network. Do steps 1 to 3 with the iPhone's Bluetooth on and the watch unlocked near the phone. Then, instead of steps 4 and 5, open the **Watch** app on the iPhone, scroll down to **Available Apps** and tap **Install** next to Ghost (with Automatic App Install on, it installs by itself). After a minute or two Ghost is in the watch's app list. Carry on from step 6. When the profiles are renewed, Run GhostCapture on the iPhone again, and tap Install in the Watch app if the phone does not update the watch app by itself.

### Buzz test

A switch at the bottom of the watch app's screen, **off every time the app starts**. Off, every recording is exactly as before. On, the watch buzzes at random on some swings and logs which, under `buzz` in `watch.json`. What it is for, how to run it and what the answer means: [docs/frontier/BUZZ.md](../../docs/frontier/BUZZ.md).

- To get it, do steps 1 to 5 above again with the latest code. It needs `xcodegen generate` first, because the build has two new files.
- **Arm** first and allow Health. Without the workout the watch can't buzz with your wrist down, so it records without buzzes and says so.
- While recording, the orange line says "Learning your swing: 5 of 8", then "Buzz test: 34 swings".
- **Buzz check, arm still** is the half-minute bench recording. It stops by itself.
- Trial blocks (T01 to T99) and blocks whose name starts with "normal" never buzz.

### Bench test: can the pings replace the claps?

Once the app is on the watch, record 5 bench clips. The rule needs all 5.

1. Phone on the tripod, **Watch** switch on, Ghost armed on the watch you wear. Measure from the bottom edge of the phone (its microphone) to where your hands will meet, for example 1.5 m.
2. Record. Clap 3 times, about half a second apart.
3. Stand still for 20 seconds, then do shadow swings, so the two sets of claps are at least 90 seconds apart. The clap fit needs 60 seconds or more between them to measure the drift.
4. Clap 3 times again, then stop.
5. Copy each clip, its `.json`, its `.watchclock.json` and its `_watch` folder (or the `_watch.zip` the Share button makes) to `~/ghost/data/raw/bench-watch/`. Keep them out of `data/raw/bench/`, because the C3 bench script there takes the first clip and watch export it finds.
6. Once all 5 are there, run:

   ```bash
   cd ~/ghost/services && source ~/ghost-env/bin/activate && python -m wrist.watch_app compare --folder ../data/raw/bench-watch --distance-m 1.5 --json ../data/processed/bench-watch.json
   ```

For each clip it prints the pings' offset and drift next to the clap fit's (`sync.run` on the claps alone), then **handshake minus claps** in milliseconds at each clap. Then it takes the **usual gap**: the median of handshake minus claps over every clap of every clip.

The clap fit's offset includes the watch's own lag (its motion filter, and where a knock is timed), and the pings' offset does not. So the rule takes the usual gap as that lag, a constant, and counts only how far each clap is from it. The VERDICT line says which of these it is:

- Every clap of all 5 clips within 3 ms of the usual gap: the pings alone can replace the claps.
- Any clap more than 3 ms from it: the claps stay. It names the clip.
- Fewer than 5 clips compared: it says how many more to record.

The JSON file keeps the numbers, the usual gap included. A steady one-sided Bluetooth delay would end up in the usual gap too. To check one clip as you go, give the clip and its watch files instead of `--folder`:

```bash
cd ~/ghost/services && source ~/ghost-env/bin/activate && python -m wrist.watch_app compare ../data/raw/bench-watch/<clip>.json ../data/raw/bench-watch/<clip>_watch --distance-m 1.5
```

## What only a real phone can confirm

I could only type-check this code on the Mac (the iOS tools need Xcode), so these need the phone:

- That 240 fps holds for a full 4-minute block without dropped frames or the phone getting too hot.
- That measurement mode really keeps the volume flat after a loud clap (rehearsal recording 4 tests this against the stock Camera app).
- That Lock holds exposure, focus and white balance, and that 1/1000 s is bright enough on court.
- That the volume buttons start and stop recording.
- Which microphone is used (the sidecar's `audio.data_source` says; the app asks for the back one).
- For the watch app: the rate a Series 4 really gives, that the workout session keeps it recording through a 4-minute block with the wrist down, and that the phone and the watch reach each other with the watch app installed on its own (not inside the phone app).
- For the phone as remote, which was written on a machine with no Swift compiler at all:
  - that the new files build in Xcode (run `xcodegen generate` first, so the project picks them up);
  - that a clip recorded after a spoken cue sounds the same as one recorded before it, and that no "Camera error" appears when the cue starts or ends;
  - that the cue is loud enough on court through the phone's speaker;
  - whether a volume button still reaches the app while the results screen is up (if it does, the press is ignored and the screen says to close it first).

## Phone as remote

Swing, the phone speaks the coach's cue, swing again. Nobody walks to the Mac.

**Send to Mac after Stop** is on by default. Its switch is in **Upload to Mac**, under the address and the token. The **Upload to Mac** button sits beside the last clip, so it appears once you have recorded one. With the switch on, this happens after every Stop:

1. The phone asks **How many hits did you play?**, with big plus and minus buttons, starting at your last count. Tap **Send**, or **Send without a count**. Claim C6's 60 seconds run from Stop, so answer straight away.
2. It sends the sidecar, then the clip with your count.
3. It shows what the Mac measured: the session, the clip, hits measured against hits played, and **Complete** or **Measured, not complete** with the Mac's reason. Each hit shows its launch speed in km/h, its height on the front wall and its miss, under the Mac's own label, MEASURED or MOCK.
4. It asks the coach, which takes 30 to 90 seconds. You can cancel. Then it shows the cue as a caption, speaks it in the coach's voice, and shows the fix with its PREDICTED gain and range.
5. **Open the ghost** opens the Mac's ghost page in Safari at the coach panel. This turn is the newest recorded run there: scroll down a little and tap **Replay**. The page does not draw this hit's ghost in 3D yet.
6. Tap **Done**, then record the next swing. The record button does nothing while this screen is up.

The three switches, all in **Upload to Mac**:

- **Send to Mac after Stop.** Off means the app behaves exactly as it did before: nothing is sent until you tap **Send the last clip and its sidecar**.
- **Ask the coach after sending.** Off stops at step 3, with an **Ask the coach** button.
- **Speak the cue.** Off shows the cue and never touches the phone's sound.

Things to know:

- **Trials.** A block named T and two digits (T01 to T20 on trial day), or any session with "trial" in its name, is only sent. The phone shows no hit numbers for it, never asks the coach about it and never speaks. The Mac refuses too if it is asked, because the blind trial routine coaches trials.
- **The voice and the microphone.** To speak, the phone has to take its sound out of measurement mode for a few seconds. It never does that while recording, it puts it back before the next recording starts, and it checks the result. A line under "Sound:" on the main screen then says "Microphone checked after the spoken cue", or says in red what is wrong. If it is red, close the app and open it again before you record. Before the trials, close the app and open it again anyway if a cue was spoken since it was opened.
- **No voice.** If the Mac has no ElevenLabs key, or the call fails, the cue stays as a caption. A button then offers the phone's own voice, marked as not the coach's.
- **Volume.** The volume buttons record, so set the volume in Control Centre first. Opening Control Centre stops a cue that is playing: tap **Play the cue** to hear it again.
- **The count.** The count you send comes first when C6 is counted, ahead of `played:` in session.yaml. If you sent the wrong number, say so in your notes: session.yaml cannot correct it. **Send without a count** leaves the count to session.yaml, as before.
- **Rehearse at home.** **Upload to Mac > Rehearse with MOCK hits** asks the coach about the Mac's made-up hits, with no clip and no ball. Everything it shows is labelled MOCK. See [Try it at home first](#try-it-at-home-first).

### Install this build

The new screens are new files, so make the Xcode project again before you build:

```bash
cd ~/ghost/apps/GhostCapture && xcodegen generate && open GhostCapture.xcodeproj
```

In Xcode, check that **Signing & Capabilities** still shows your team and the same bundle identifier as before (a remade project forgets a bundle identifier you changed by hand), choose the **GhostCapture** scheme and your iPhone, and press **Run**.

### Start the Mac side

Use two Terminal windows on the Mac, one for the service and one for the web app. Pick a token: any long word, the same one you type into the app. If macOS asks whether Python or node may accept incoming connections, click **Allow**.

1. Find the Mac's address on the network it shares with the phone:

   ```bash
   ipconfig getifaddr en0
   ```

2. Start the service so the phone can reach it. It puts each clip in the newest session folder that has a `session.yaml`, so make the day's folder first:

   ```bash
   cd ~/ghost/services && source ~/ghost-env/bin/activate && GHOST_CAPTURE_TOKEN=your-token python -m uvicorn pipeline.server:app --host 0.0.0.0 --port 8000
   ```

3. Start the web app on that address, for the ghost page:

   ```bash
   cd ~/ghost && npm run dev -- --hostname $(ipconfig getifaddr en0)
   ```

   Started this way, the page is at `http://<the Mac's address>:3000/ghost`, on the Mac as well, and `localhost:3000` no longer answers. Started the usual way, the page opens on the phone but nothing on it responds: Next's dev server only runs a page's scripts for the address it was started on. (Checked on 3 Dec with a browser pointed at the machine's network address.)

4. In the app, open **Upload to Mac** and type the address with `:8000` after it, for example `172.20.10.2:8000`, and the token.

**On court,** turn on the iPhone's Personal Hotspot and join it from the Mac. The Mac then has both the link to the phone and the internet, which the coach and its voice need. The Mac's address is different on every network, so do steps 1, 3 and 4 again there.

### Try it at home first

At home there is no ball and no court, so no clip can come out complete. Two things can still be tested.

- **The coach, its voice and the phone's sound:** **Upload to Mac > Rehearse with MOCK hits**. No clip is sent. Start the Mac side as above.
- **Sending a clip:** every clip the phone sends is saved in your newest session folder and adds a line to claim C6's log, where a clip with no hits counts as a failure. So send practice clips to a practice folder. Make it once (the second command copies the court facts from one of your sessions: put its name in):

  ```bash
  mkdir -p ~/ghost-practice/sessions/2026-12-07-pilot-home ~/ghost-practice/out
  ```

  ```bash
  cp ~/ghost/data/raw/sessions/YOUR-SESSION/session.yaml ~/ghost-practice/sessions/2026-12-07-pilot-home/
  ```

  Then start the service with three more settings, which keep its sessions, its hit tables and C6's log in that folder:

  ```bash
  cd ~/ghost/services && source ~/ghost-env/bin/activate && GHOST_CAPTURE_TOKEN=your-token GHOST_CAPTURE_SESSIONS=$HOME/ghost-practice/sessions GHOST_CAPTURE_OUT=$HOME/ghost-practice/out GHOST_RELIABILITY_LOG=$HOME/ghost-practice/reliability.jsonl python -m uvicorn pipeline.server:app --host 0.0.0.0 --port 8000
  ```

  Record a few seconds and tap **Send**. The phone should show **Measured, not complete** with the Mac's reason: "no racket hits found in the sound" is one you may see. On court, start the service without those three settings.

### If the new build misbehaves

Either of these gets you back to the app as it was on 3 Dec.

- **Turn it off.** In **Upload to Mac**, turn off **Send to Mac after Stop**. Nothing is sent or spoken by itself, and the button sends as before.
- **Install the build from before this change** (commit `9ce1b1a`). These commands make a second copy of the code beside `~/ghost`, so your own checkout is not touched. The new folder has no `Local.xcconfig`, so the third command copies your signing team across. If it says there is no such file, you picked your team in Xcode instead: skip it, and pick the team again in **Signing & Capabilities**.

  ```bash
  cd ~/ghost && git worktree add ~/ghost-capture-9ce1b1a 9ce1b1a
  ```

  ```bash
  cd ~/ghost-capture-9ce1b1a/apps/GhostCapture
  ```

  ```bash
  cp ~/ghost/apps/GhostCapture/Local.xcconfig .
  ```

  ```bash
  xcodegen generate && open GhostCapture.xcodeproj
  ```

  In Xcode, check that **Signing & Capabilities** shows your team and the same bundle identifier as before, choose the **GhostCapture** scheme and your iPhone, and press **Run**. With the same bundle identifier it installs over the new build, and the app's clips and settings stay. When you no longer need the copy:

  ```bash
  cd ~/ghost && git worktree remove ~/ghost-capture-9ce1b1a
  ```

## Upload to Mac

The Ghost service on the Mac (`services/pipeline/server.py`) has the routes the app uses. Each needs the shared token in the `X-Ghost-Token` header, and it must match `GHOST_CAPTURE_TOKEN` in the Mac's environment. With no token set, every request is refused.

- `PUT /capture/<clip>.json`: the sidecar, sent first. It is checked and saved where the clip will go.
- `PUT /capture/<clip>.mov`: the clip. The Mac saves it in `data/raw/sessions/<session>/phone/`, measures it on its own, puts its hit rows in the session's hit table and sends them back.
  - The session is the newest session folder that has a `session.yaml`. Make the day's folder first.
  - `?played=N` adds the hits you say you played, from 1 to 500. Claim C6 checks the row count against it.
  - 201 means complete. 422 means measured but not complete: the reply still has the rows, and a `reason` in plain words. Every clip answers 422 until `wall_points: auto` is switched on in `session.yaml`, because no clip is complete without its wall point.
  - Names are letters, digits, `_` and `-`, like `GC_20261202T190000Z_B01.mov`. A clip can be 8 GB and a sidecar 5 MB. An existing file is never replaced (409), so a clip sent twice is refused the second time.
- `POST /remote/coach` with `{"session": "...", "hit_ids": [...]}`: one turn of the coach on those hits. The reply has the cue, the fix with its PREDICTED numbers, the cue's audio and the web path to open. `{"rehearsal": true}` asks about the Mac's MOCK hits instead. A trial session is refused (409).

The **Upload to Mac** button reads only the status code, so a 422 shows as "The Mac answered 422". The clip was still saved and measured. **Send to Mac after Stop** reads the whole reply. The full contracts are at the top of `services/pipeline/capture_route.py` and `services/pipeline/remote_route.py`.

The phone can only reach the service if it listens on the network (`--host 0.0.0.0`). Only do that on your own Wi-Fi or your phone's hotspot, with the token set.
