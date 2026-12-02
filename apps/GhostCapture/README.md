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
- **Upload to Mac:** needs a server change first (below). Until then the button shows the server's answer.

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

## Upload to Mac: proposed server change (not made yet)

The existing `POST /process` route in `services/pipeline/server.py` takes one clip of up to 250 MB and runs the whole pose pipeline on it. A 4-minute 240 fps block is about 2 GB, and the sidecar has nowhere to go, so the app uses a new route instead:

- `PUT /capture/{file}`: the request body is the file itself. The app sends the `.json` first, then the `.mov`.
- Only names like `GC_20261202T190000Z_B01.mov` or `.json` (letters, digits, `_` and `-`), so no path can escape the folder.
- A shared token in the `X-Ghost-Token` header must match `GHOST_CAPTURE_TOKEN` in the Mac's environment. With no token set, every upload is refused.
- Files stream to `data/raw/inbox/` (git-ignored) in 1 MB chunks, under a temporary name that is renamed only when complete. Limits: 8 GB for a `.mov`, 5 MB for a `.json`. An existing file is never overwritten (409).
- For a `.json`, the reply includes `capture.sidecar.check()`'s problems, so the phone can show "sidecar complete" or what is wrong.
- Nothing is processed on upload. Moving clips into a session folder stays a separate step.
- The phone can only reach the server if it listens on the network (`--host 0.0.0.0`), so only do that on your own Wi-Fi, with the token set.
