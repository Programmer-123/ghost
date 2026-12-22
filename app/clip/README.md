# Send a clip (app/clip)

A coach opens a video, talks over it while it plays, slows, stops and is drawn on, and sends the result as a normal video. It opens from a player's page ("Send a clip", `#/p/<id>/clip`), from the menu and from the page for coaches (`#/clip`, for nobody in particular). It's fetched only when it's opened.

The canvas on the screen is the clip: the picture, the lines, and a strip under it with the plan's cue, the coach's name and "Made with Regroove". The canvas and the microphone are recorded together by the phone's own `MediaRecorder`. Nothing is uploaded, nothing is stored, and the finished clip is only in the tab's memory until the page is closed. The video's own sound is left out, because it's mostly the ball machine.

- A tap plays or stops, a drag draws. A nearly straight drag becomes a straight line (`tidied`), so there's no tool to choose.
- A line belongs to the frame it was drawn on. It goes when the video moves on, and is there again on that frame.
- The microphone is on from the count-in to stop, and is let go of however a recording ends.
- Up to 3 minutes. The size is shown before it's sent.

| File | Job |
|---|---|
| `clip-page.tsx` | Choosing the video, and the clip ready to send |
| `studio.tsx` | The working screen and its drawing loop |
| `take.ts` | The microphone and the recorder, and every way a phone can end one early |
| `whole.ts` | Turns the recording into an ordinary MP4 with its length in it |
| `draw.ts` | The picture, the lines and the strip |
| `clip.ts` | What can be decided without a browser: file type, sizes, layout, words |

## The file

H.264 at 720 on the short side and AAC, in an MP4: 1.4 Mbit/s and 64 kbit/s, so at most 11 MB a minute and 33 MB for three. `whole.ts` is there because both Safari and Chrome write a recording in pieces with [no length, or the wrong one](https://blog.addpipe.com/duration-in-mp4-files-produced-by-chrome-safari/). It rewrites the index and never touches the pictures or the sound. A file it doesn't recognise is left as it was.

WhatsApp takes a video of up to 100 MB, or 64 MB on a slow connection, going by [two](https://fast.io/resources/whatsapp-file-size-limit/) [guides](https://squeezius.com/guides/whatsapp-video-size-limit/) to its help page, which couldn't be read directly.

## Which browsers

Read from the browsers' own code and bug lists in December 2026. **No real iPhone or Android phone has been tried yet.**

| Browser | |
|---|---|
| Safari on iPhone | Records H.264 and AAC in MP4 ([since iOS 14](https://www.testmuai.com/learning-hub/mediarecorder-browser-support/)) |
| Chrome on Android, Mac and Windows | The same, since Chrome 126, where the phone or computer has an AAC encoder ([source](https://github.com/chromium/chromium/blob/main/third_party/blink/renderer/modules/mediarecorder/audio_track_recorder.cc)) |
| Firefox, Chrome on Linux | Can't make a file an iPhone plays. The page says so before anyone records |

Chrome also says yes to a bare `video/mp4`, then writes VP9 and Opus into it, which iPhones can't be trusted to play. So `pickType` asks for the exact codecs.

What the code does about known faults:

- The picture freezes part way in Safari 26.5 ([315091](https://bugs.webkit.org/show_bug.cgi?id=315091)): the recorder hands over a piece every second.
- iOS 26.0 and 26.1 lose the end of a recording ([299164](https://bugs.webkit.org/show_bug.cgi?id=299164)): the file's real length is compared with the time recorded, and the page says when it's short.
- Some iPhones never say a recording has stopped ([iOS 15](https://developer.apple.com/forums/thread/694207)): after 4 seconds what was handed over is used.
- A call, a locked screen or another app ends the recording. Everything up to then is kept.
- A phone that can't keep up draws fewer pictures, evenly, and its next clip is made at 540. The voice always keeps its time.

## Checked

`clip.test.ts` and `whole.test.ts` run with the others. By hand in Chromium 158 on Linux, with a made-up microphone and Opus standing in for the AAC it hasn't got: upright and sideways videos, a refused microphone, a video it can't open, stopping at once, leaving, a hidden page and a taken microphone. 
A beep a second in the microphone, with a flash drawn on the picture when it's heard, came out with the picture 0 to 42 ms behind the sound in clips of 30 and 62 seconds. That machine has no graphics chip, so a 10-bit HDR video drew only about 8 pictures a second, and those stayed within 90 ms. iPhones can film in HDR, so that's the first thing to try on a real one. A clip of 30 seconds came to 3 MB, was ready a second after stop, and one left running ended by itself at 3:00.
