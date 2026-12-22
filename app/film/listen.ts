// The sound of a video that is on this phone, brought down to one plain channel and read for sharp sounds. A phone
// can't hold a whole clip in memory, so an iPhone or Android video is read a stretch at a time: just the sound's own
// bytes, half a minute of them, decoded, read and let go. Anything else (a screen recording, a clip an app has
// rewritten) is handed to the browser whole, if it is small enough. Nothing leaves the phone.

import { RATE, RISE_HZ, impactsIn, type Heard, type Impact } from "./impacts";
import { adts, readMovie, type Movie, type SoundTrack } from "./mp4";

/** Seconds read at a time, and how much of the neighbours is read with them so nothing is missed at a join. */
const STRETCH_S = 60;
const LAP_S = 1;
const PIECE_FRAMES = 1400; // about 30 s at 48 kHz
const RUN_IN = 4; // frames decoded before the ones wanted, because each AAC frame leans on the one before
/** Samples Apple's decoder drops from the front of a stream that doesn't say how long its run-in is. */
const APPLE_RUN_IN = 2112;
const WHOLE_MAX = 250_000_000;

export type Listened = { movie: Movie | null; heard: Heard | null; /** Why there is no sound to go on. */ why: "silent" | "unread" | null };

function decoder(): (bytes: ArrayBuffer) => Promise<{ x: Float32Array; samples: number }> {
  const make = (rate: number) => new OfflineAudioContext(1, 1, rate);
  let ctx: OfflineAudioContext;
  try {
    ctx = make(RATE);
  } catch {
    ctx = make(2 * RATE); // an older browser that won't go that low
  }
  const by = Math.round(ctx.sampleRate / RATE);
  return async (bytes) => {
    const sound = await ctx.decodeAudioData(bytes);
    const n = Math.floor(sound.length / by);
    const x = new Float32Array(n);
    for (let c = 0; c < sound.numberOfChannels; c += 1) {
      const from = sound.getChannelData(c);
      for (let i = 0; i < n; i += 1) for (let k = 0; k < by; k += 1) x[i] += from[i * by + k];
    }
    const share = 1 / (by * sound.numberOfChannels);
    for (let i = 0; i < n; i += 1) x[i] *= share;
    return { x, samples: n };
  };
}

/** One clip's sharp sounds. `onPart` is told how far along it is, 0 to 1. A file bigger than `wholeMax` is never loaded whole. */
export async function listen(file: Blob, onPart: (share: number) => void = () => {}, wholeMax = WHOLE_MAX): Promise<Listened> {
  const movie = await readMovie(file);
  if (movie && !movie.sound && movie.video) return { movie, heard: null, why: "silent" };
  const decode = decoder();
  if (movie?.sound) {
    try {
      return { movie, heard: await inStretches(file, movie.sound, decode, onPart), why: null };
    } catch {
      // Not a kind this browser decodes in pieces: try it whole, below.
    }
  }
  if (file.size > wholeMax) return { movie, heard: null, why: "unread" };
  try {
    const { x } = await decode(await file.arrayBuffer());
    onPart(1);
    return x.length ? { movie, heard: impactsIn(x), why: null } : { movie, heard: null, why: "silent" };
  } catch {
    return { movie, heard: null, why: "unread" };
  }
}

async function inStretches(file: Blob, s: SoundTrack, decode: ReturnType<typeof decoder>, onPart: (share: number) => void): Promise<Heard> {
  const each = s.frame / s.rate;
  const count = s.sizes.length;
  const seconds = Math.max(0, s.start + count * each);
  const parts: { heard: Heard; from: number; to: number }[] = [];
  for (let from = 0; from < seconds; from += STRETCH_S) {
    const to = Math.min(seconds, from + STRETCH_S);
    const [a, b] = [Math.max(0, from - LAP_S), Math.min(seconds, to + LAP_S)];
    const x = new Float32Array(Math.ceil((b - a) * RATE));
    let f = Math.max(0, Math.floor((a - s.start) / each));
    const last = Math.min(count, Math.ceil((b - s.start) / each) + 1);
    while (f < last) {
      const lead = Math.max(0, f - RUN_IN);
      const end = Math.min(last, f + PIECE_FRAMES);
      const bytes = await adts(file, s, lead, end);
      const got = await decode(bytes.buffer as ArrayBuffer);
      const whole = ((end - lead) * s.frame * RATE) / s.rate;
      if (got.samples < whole / 2) throw new Error("short");
      const dropped = trimmed(whole - got.samples, s.rate);
      // Where the piece's first sample sits on the clip's clock, then on this stretch.
      const at = Math.round((s.start + lead * each - a) * RATE + dropped);
      const keep = Math.round((s.start + f * each - a) * RATE); // before this is the run-in, already filled by the last piece
      for (let i = Math.max(0, keep - at, -at); i < got.samples && at + i < x.length; i += 1) x[at + i] = got.x[i];
      f = end;
    }
    parts.push({ heard: impactsIn(x, a), from, to });
    onPart(to / seconds);
  }
  return joined(parts, seconds);
}

/** How many of the samples that didn't come back were cut from the front, at RATE. Some decoders cut the run-in off
 *  for themselves; the ones that don't may still be a few samples short at the end. */
function trimmed(missing: number, rate: number): number {
  const apple = (APPLE_RUN_IN * RATE) / rate;
  return Math.abs(missing - apple) < apple / 4 ? apple : 0;
}

/** Stretches that overlap, as one: each second is taken from the stretch it belongs to. */
export function joined(parts: readonly { heard: Heard; from: number; to: number }[], seconds: number): Heard {
  const impacts: Impact[] = [];
  const rise = new Float32Array(Math.ceil(seconds * RISE_HZ));
  for (const { heard, from, to } of parts) {
    impacts.push(...heard.impacts.filter((i) => i.t >= from && (i.t < to || to >= seconds)));
    for (let i = Math.round(from * RISE_HZ); i < Math.min(rise.length, Math.round(to * RISE_HZ)); i += 1) rise[i] = heard.rise[i - Math.round(heard.start * RISE_HZ)] ?? 0;
  }
  return { impacts, rise, start: 0, seconds };
}
