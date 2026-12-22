# Before and after film (app/swing-film)

Under a player's two swings in the body check, **Make the film** joins them into one short video to send: both side by side, a quarter of real speed, stopped for half a second at the hit, then once more with the body's lines on, holding at the hit. About ten seconds, no sound, made on the coach's own phone.

- **Fair by how it's made.** The hits are lined up at the moment of contact, both play at the same speed, the player is drawn the same height standing on the same line, and each side has the day it was filmed. The days start from the videos' own dates when those are believable (`filmedOn`) and the coach can change them.
- **No number and no claim.** It shows two real swings. The second pass says "Lines by a body tracker". A made-up player's film says MOCK on every picture.
- **When it won't.** One video read as the other hand, swings going opposite ways across the picture, a video that starts too close to the hit, or a browser with no video encoder (before iOS 16.4): the page says which, and makes nothing.

## How

1. `moments.ts` copies up to a second of pictures round the swing the body check shows, while its video is still open: from 0.65 s before the hit to 0.35 s after, up to 60 a second, cut to the player. They stay in the browser's own database (`ghost.coach.film`), about half a megabyte a side, at most 60 sides, and go when the player is removed. They are not in a saved copy.
2. `layout.ts` is the plain sums: how big each side is, which picture shows when, and why a pair can't be shown.
3. `make.ts` draws each picture (1080 wide, 30 a second) and encodes it with the phone's own encoder (WebCodecs, H.264).
4. `mp4.ts` wraps that as an MP4 with its contents list first, so WhatsApp can show it before it has all arrived.

Taking the pictures can't break a reading: it runs after the numbers are in, and if it fails only the film is lost.

## Checked

- `film.test.ts`: the sums, and MP4s read back by ffprobe and decoded by ffmpeg with every picture in order, with and without pictures sent out of order.
- aryan's clips 5380 and 5382 (11 Dec) through the page in Chromium: 9.5 s, 1080 x 1120, about 3.4 MB, made in 3 to 7 s once both videos were read.
- **Not checked:** an iPhone's encoder, how long it takes there, and the film arriving in WhatsApp.
