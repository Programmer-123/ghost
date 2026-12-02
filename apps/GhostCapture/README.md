# GhostCapture

A small iPhone app that records exactly what Ghost needs, and writes down what it recorded.

- 1920x1080 at 240 fps from the back wide camera. If the phone has no such format, it records the best high-frame-rate format and says so on screen.
- Shutter 1/1000 s by default (1/500 to 1/2000 to pick). **Lock** freezes exposure, focus and white balance until you unlock or close the app. ISO is shown.
- Sound at 48 kHz, uncompressed, in measurement mode, which turns off the automatic gain and voice processing. The stock Camera app seems to turn its volume down after a loud sound, which blurs the timing of the next one.
- One big Record button, and the volume buttons do the same (iOS 17.2 or later). Blocks stop by themselves at 4 minutes. The screen shows the time, free storage and how hot the phone is.
- Two guide lines to drag onto the service line and the tin, so every session is framed the same way.
- Each clip is a `.mov` (HEVC video, raw sound) with a `.json` sidecar beside it. The sidecar holds the phone model, iOS version, resolution, frame rate, shutter, ISO, lens, orientation, the block name, the UTC time of the first frame and of the first sound sample, and **every frame's time**, so a dropped frame can never shift the later ones (audit H3).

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

## What only a real phone can confirm

I could only type-check this code on the Mac (the iOS tools need Xcode), so these need the phone:

- That 240 fps holds for a full 4-minute block without dropped frames or the phone getting too hot.
- That measurement mode really keeps the volume flat after a loud clap (rehearsal recording 4 tests this against the stock Camera app).
- That Lock holds exposure, focus and white balance, and that 1/1000 s is bright enough on court.
- That the volume buttons start and stop recording.
- Which microphone is used (the sidecar's `audio.data_source` says; the app asks for the back one).

## Upload to Mac: proposed server change (not made yet)

The existing `POST /process` route in `services/pipeline/server.py` takes one clip of up to 250 MB and runs the whole pose pipeline on it. A 4-minute 240 fps block is about 2 GB, and the sidecar has nowhere to go, so the app uses a new route instead:

- `PUT /capture/{file}`: the request body is the file itself. The app sends the `.json` first, then the `.mov`.
- Only names like `GC_20261202T190000Z_B01.mov` or `.json` (letters, digits, `_` and `-`), so no path can escape the folder.
- A shared token in the `X-Ghost-Token` header must match `GHOST_CAPTURE_TOKEN` in the Mac's environment. With no token set, every upload is refused.
- Files stream to `data/raw/inbox/` (git-ignored) in 1 MB chunks, under a temporary name that is renamed only when complete. Limits: 8 GB for a `.mov`, 5 MB for a `.json`. An existing file is never overwritten (409).
- For a `.json`, the reply includes `capture.sidecar.check()`'s problems, so the phone can show "sidecar complete" or what is wrong.
- Nothing is processed on upload. Moving clips into a session folder stays a separate step.
- The phone can only reach the server if it listens on the network (`--host 0.0.0.0`), so only do that on your own Wi-Fi, with the token set.
