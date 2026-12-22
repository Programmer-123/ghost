// Reading a phone's video file just far enough to get at its sound: which bytes are sound, when each piece plays, and
// how the picture is timed. A clip can be hundreds of megabytes and a phone can't hold that in memory, so this reads
// the file's index (its "moov" box) and then only the sound, a few megabytes. The sound comes out in pieces every
// browser can decode: plain AAC frames with their own small headers (ADTS), which is what a phone's own camera records,
// or a small WAV where an app kept the sound uncompressed.
//
// iPhones write a second, spatial sound track that browsers can't read, beside the ordinary one; this takes the
// ordinary one. No React and no browser calls but Blob, so film.test.ts can run it.

export type VideoTrack = {
  /** As shown, after the phone's rotation is applied. */
  width: number;
  height: number;
  /** Pictures a second, averaged over the clip. */
  fps: number;
  seconds: number;
};

export type SoundTrack = {
  rate: number;
  channels: number;
  /** Samples in one frame, the least that is read at a time, and how many frames there are. */
  frame: number;
  count: number;
  /** When the first frame's first sample plays, in seconds on the clip's own clock (what a <video> calls currentTime).
   *  Usually a little below zero: the encoder's run-in is there to be skipped. */
  start: number;
  kept: Aac | Plain;
};
/** Where each frame's bytes are in the file, and the two settings an ADTS header needs. */
type Aac = { as: "aac"; offsets: Float64Array; sizes: Uint32Array; profile: number; rateIndex: number };
/** Uncompressed: every sample as a number, all channels of one moment together. */
type Plain = {
  as: "plain";
  /** Bytes in one number, and how they are laid out. */
  bytes: 2 | 3 | 4 | 8;
  float: boolean;
  little: boolean;
  /** Where each run of samples starts in the file, and which sample it starts at, with the total at the end. */
  offsets: Float64Array;
  firsts: Float64Array;
};

export type Movie = {
  video: VideoTrack | null;
  sound: SoundTrack | null;
  /** It has sound, but only in a form this can't take apart. The browser may still read the whole file. */
  odd: boolean;
  /** ms since 1970, when the file says so. */
  made: number | null;
};

type Box = { type: string; start: number; end: number };

const four = (v: DataView, at: number) => String.fromCharCode(v.getUint8(at), v.getUint8(at + 1), v.getUint8(at + 2), v.getUint8(at + 3));
const big = (v: DataView, at: number) => v.getUint32(at) * 2 ** 32 + v.getUint32(at + 4);

/** The boxes directly inside [from, to), as positions of their contents. Stops at anything that doesn't add up. */
function boxes(v: DataView, from: number, to: number): Box[] {
  const out: Box[] = [];
  let at = from;
  while (at + 8 <= to) {
    let size = v.getUint32(at);
    let head = 8;
    if (size === 1 && at + 16 <= to) {
      size = big(v, at + 8);
      head = 16;
    } else if (size === 0) size = to - at;
    if (size < head || at + size > to) break;
    out.push({ type: four(v, at + 4), start: at + head, end: at + size });
    at += size;
  }
  return out;
}
const inside = (v: DataView, b: Box | undefined, ...path: string[]): Box | undefined => {
  let here = b;
  for (const type of path) here = here && boxes(v, here.start, here.end).find((x) => x.type === type);
  return here;
};

const MOOV_MAX = 80_000_000;
const APPLE_EPOCH_S = 2_082_844_800; // seconds from 1904, which MP4 counts from, to 1970

/** The file's index, or null when it isn't an MP4 or MOV file, or was cut short. */
async function index(file: Blob): Promise<DataView | null> {
  let at = 0;
  for (let n = 0; n < 64 && at + 8 <= file.size; n += 1) {
    const v = new DataView(await file.slice(at, at + 16).arrayBuffer());
    if (v.byteLength < 8) return null;
    let size = v.getUint32(0);
    let head = 8;
    if (size === 1 && v.byteLength >= 16) {
      size = big(v, 8);
      head = 16;
    } else if (size === 0) size = file.size - at;
    if (size < head) return null;
    if (four(v, 4) === "moov") {
      if (size > MOOV_MAX || at + size > file.size) return null;
      return new DataView(await file.slice(at + head, at + size).arrayBuffer());
    }
    at += size;
  }
  return null;
}

/** One long list of numbers from a box of runs, such as "the next 300 samples each last 1024". */
function durations(v: DataView, stts: Box | undefined): { count: number; total: number; first: number } {
  let [count, total, first] = [0, 0, 0];
  if (!stts) return { count, total, first };
  const n = Math.min(v.getUint32(stts.start + 4), (stts.end - stts.start - 8) / 8);
  for (let i = 0; i < n; i += 1) {
    const [c, d] = [v.getUint32(stts.start + 8 + i * 8), v.getUint32(stts.start + 12 + i * 8)];
    if (i === 0) first = d;
    count += c;
    total += c * d;
  }
  return { count, total, first };
}

/** Every chunk of a track: where it starts in the file, and how many samples it holds. */
function chunksOf(v: DataView, stbl: Box): { at: number; holds: number }[] | null {
  const [stsc, stco, co64] = [inside(v, stbl, "stsc"), inside(v, stbl, "stco"), inside(v, stbl, "co64")];
  const box = stco ?? co64;
  if (!stsc || !box) return null;
  const wide = stco ? 4 : 8;
  const [n, runs] = [v.getUint32(box.start + 4), v.getUint32(stsc.start + 4)];
  if (box.start + 8 + n * wide > box.end || stsc.start + 8 + runs * 12 > stsc.end) return null;
  let run = 0;
  return Array.from({ length: n }, (_, c) => {
    while (run + 1 < runs && v.getUint32(stsc.start + 8 + (run + 1) * 12) <= c + 1) run += 1;
    return { at: stco ? v.getUint32(box.start + 8 + c * 4) : big(v, box.start + 8 + c * 8), holds: runs ? v.getUint32(stsc.start + 12 + run * 12) : 0 };
  });
}

/** Where every sample's bytes start. */
function places(v: DataView, stbl: Box): { offsets: Float64Array; sizes: Uint32Array } | null {
  const [stsz, chunks] = [inside(v, stbl, "stsz"), chunksOf(v, stbl)];
  if (!stsz || !chunks) return null;
  const same = v.getUint32(stsz.start + 4);
  const count = v.getUint32(stsz.start + 8);
  if (!same && stsz.start + 12 + count * 4 > stsz.end) return null;
  const sizes = new Uint32Array(count);
  const offsets = new Float64Array(count);
  let sample = 0;
  for (const chunk of chunks) {
    let at = chunk.at;
    for (let i = 0; i < chunk.holds && sample < count; i += 1, sample += 1) {
      const size = same || v.getUint32(stsz.start + 12 + sample * 4);
      sizes[sample] = size;
      offsets[sample] = at;
      at += size;
    }
  }
  return sample === count && count > 0 ? { offsets, sizes } : null;
}

const RATES = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];

/** The AAC settings inside an "esds" box: walks its nested descriptors to the few bytes that hold them. */
function aac(v: DataView, esds: Box): { profile: number; rateIndex: number; channels: number } | null {
  let at = esds.start + 4;
  const read = () => {
    const tag = v.getUint8(at);
    at += 1;
    let size = 0;
    for (let i = 0; i < 4; i += 1) {
      const b = v.getUint8(at);
      at += 1;
      size = (size << 7) | (b & 0x7f);
      if (!(b & 0x80)) break;
    }
    return { tag, size };
  };
  while (at + 2 < esds.end) {
    const { tag, size } = read();
    if (tag === 3) {
      const flags = v.getUint8(at + 2);
      at += 3 + (flags & 0x80 ? 2 : 0) + (flags & 0x20 ? 2 : 0);
      if (flags & 0x40) at += 1 + v.getUint8(at);
    } else if (tag === 4) at += 13;
    else if (tag === 5 && size >= 2 && at + 2 <= esds.end) {
      const two = v.getUint16(at);
      const kind = two >> 11;
      const rateIndex = (two >> 7) & 15;
      const channels = (two >> 3) & 15;
      // ADTS can only say the four oldest kinds of AAC. A newer kind (5, 29) carries an ordinary one inside it.
      const profile = kind === 5 || kind === 29 ? 1 : kind - 1;
      return profile >= 0 && profile <= 3 && rateIndex < RATES.length && channels >= 1 && channels <= 7 ? { profile, rateIndex, channels } : null;
    } else at += size;
  }
  return null;
}

/** How the numbers are laid out in an uncompressed track, or null when it isn't one. A minute of it is millions of
 *  samples, so only its runs are listed, never each sample. */
function plain(v: DataView, entry: Box, stbl: Box): { rate: number; channels: number; kept: Plain } | null {
  const version = v.getUint16(entry.start + 8);
  let [rate, channels, bits] = [v.getUint32(entry.start + 24) / 65536, v.getUint16(entry.start + 16), v.getUint16(entry.start + 18)];
  let [float, little] = [entry.type === "fl32" || entry.type === "fl64" || entry.type === "fpcm", entry.type === "sowt" || entry.type === "lpcm"];
  if (version === 2) {
    const flags = v.getUint32(entry.start + 52);
    [rate, channels, bits, float, little] = [v.getFloat64(entry.start + 32), v.getUint32(entry.start + 40), v.getUint32(entry.start + 48), (flags & 1) !== 0, (flags & 2) === 0];
  } else if (entry.type === "ipcm" || entry.type === "fpcm") {
    const set = inside(v, { ...entry, start: entry.start + 28 }, "pcmC");
    if (!set) return null;
    [little, bits] = [(v.getUint8(set.start + 4) & 1) === 1, v.getUint8(set.start + 5)];
  } else if (entry.type === "sowt" || entry.type === "twos") bits = 16;
  else if (entry.type !== "lpcm") {
    const inner = { ...entry, start: entry.start + (version === 1 ? 44 : 28) };
    const enda = inside(v, inner, "wave", "enda") ?? inside(v, inner, "enda");
    [bits, little] = [Number(entry.type.slice(2)), enda ? v.getUint16(enda.start) === 1 : false];
  }
  const bytes = ([2, 3, 4, 8] as const).find((b) => b * 8 === bits);
  const chunks = chunksOf(v, stbl);
  if (!bytes || !chunks || (float ? bytes < 4 : bytes > 4) || !(rate >= 8000 && rate <= 192_000) || channels < 1 || channels > 16) return null;
  const firsts = new Float64Array(chunks.length + 1);
  chunks.forEach((c, i) => (firsts[i + 1] = firsts[i] + c.holds));
  return { rate, channels, kept: { as: "plain", bytes, float, little, offsets: Float64Array.from(chunks, (c) => c.at), firsts } };
}
const PLAIN = ["sowt", "twos", "lpcm", "in24", "in32", "fl32", "fl64", "ipcm", "fpcm"];
const PLAIN_FRAME = 1024;

function sound(v: DataView, trak: Box, movieScale: number): SoundTrack | null {
  const mdia = inside(v, trak, "mdia");
  const mdhd = inside(v, mdia, "mdhd");
  const stbl = inside(v, mdia, "minf", "stbl");
  const stsd = inside(v, stbl, "stsd");
  if (!mdhd || !stbl || !stsd) return null;
  const scale = v.getUint32(mdhd.start + (v.getUint8(mdhd.start) === 1 ? 20 : 12));
  const { delay, from } = edits(v, trak, movieScale);
  const start = delay - from / scale;
  const entries = boxes(v, stsd.start + 8, stsd.end);
  const raw = entries.find((b) => PLAIN.includes(b.type));
  if (raw) {
    const p = plain(v, raw, stbl);
    return p && { ...p, frame: PLAIN_FRAME, count: Math.floor(p.kept.firsts[p.kept.firsts.length - 1] / PLAIN_FRAME), start };
  }
  const entry = entries.find((b) => b.type === "mp4a");
  if (!entry) return null;
  // QuickTime (.mov) and MP4 lay the same entry out differently; the version says how much comes before its boxes.
  const version = v.getUint16(entry.start + 8);
  const inner = { ...entry, start: entry.start + (version === 1 ? 44 : version === 2 ? 64 : 28) };
  const esds = inside(v, inner, "esds") ?? inside(v, inner, "wave", "esds");
  const set = esds && aac(v, esds);
  const where = places(v, stbl);
  if (!set || !where) return null;
  const frame = durations(v, inside(v, stbl, "stts")).first || 1024;
  const rate = RATES[set.rateIndex];
  return { rate, channels: set.channels, frame: Math.round((frame * rate) / scale), count: where.sizes.length, start, kept: { as: "aac", ...where, profile: set.profile, rateIndex: set.rateIndex } };
}

/** The track's edit list: how long before it starts, and how far into itself. */
function edits(v: DataView, trak: Box, movieScale: number): { delay: number; from: number } {
  const elst = inside(v, trak, "edts", "elst");
  let delay = 0;
  if (!elst) return { delay, from: 0 };
  const long = v.getUint8(elst.start) === 1;
  const n = v.getUint32(elst.start + 4);
  for (let i = 0; i < n; i += 1) {
    const at = elst.start + 8 + i * (long ? 20 : 12);
    if (at + (long ? 20 : 12) > elst.end) break;
    const length = long ? big(v, at) : v.getUint32(at);
    const from = long ? v.getInt32(at + 8) * 2 ** 32 + v.getUint32(at + 12) : v.getInt32(at + 4);
    if (from >= 0) return { delay, from };
    delay += length / movieScale;
  }
  return { delay, from: 0 };
}

function picture(v: DataView, trak: Box): VideoTrack | null {
  const [tkhd, mdhd] = [inside(v, trak, "tkhd"), inside(v, trak, "mdia", "mdhd")];
  const stbl = inside(v, trak, "mdia", "minf", "stbl");
  if (!tkhd || !mdhd || !stbl) return null;
  const long = v.getUint8(tkhd.start) === 1;
  const matrix = tkhd.start + (long ? 52 : 40);
  const [w, h] = [v.getUint32(matrix + 36) / 65536, v.getUint32(matrix + 40) / 65536];
  const turned = Math.abs(v.getInt32(matrix)) < Math.abs(v.getInt32(matrix + 4)); // a phone held upright
  const scale = v.getUint32(mdhd.start + (v.getUint8(mdhd.start) === 1 ? 20 : 12));
  const { count, total } = durations(v, inside(v, stbl, "stts"));
  if (!count || !total || !scale) return null;
  return { width: turned ? h : w, height: turned ? w : h, fps: (count * scale) / total, seconds: total / scale };
}

/** What a phone's video file holds, or null when it can't be read this way. */
export async function readMovie(file: Blob): Promise<Movie | null> {
  try {
    const v = await index(file);
    if (!v) return null;
    const top = boxes(v, 0, v.byteLength);
    const mvhd = top.find((b) => b.type === "mvhd");
    if (!mvhd) return null;
    const long = v.getUint8(mvhd.start) === 1;
    const scale = v.getUint32(mvhd.start + (long ? 20 : 12)) || 600;
    const made = (long ? big(v, mvhd.start + 4) : v.getUint32(mvhd.start + 4)) - APPLE_EPOCH_S;
    const traks = top.filter((b) => b.type === "trak");
    const kind = (t: Box) => {
      const hdlr = inside(v, t, "mdia", "hdlr");
      return hdlr ? four(v, hdlr.start + 8) : "";
    };
    let [video, heard]: [VideoTrack | null, SoundTrack | null] = [null, null];
    for (const t of traks) {
      if (!video && kind(t) === "vide") video = picture(v, t);
      if (!heard && kind(t) === "soun") heard = sound(v, t, scale);
    }
    return { video, sound: heard, odd: !heard && traks.some((t) => kind(t) === "soun"), made: made > 0 ? made * 1000 : null };
  } catch {
    return null; // a table that points outside the file
  }
}

/** Frames [from, to) as something a browser can decode by itself. */
export const piece = (file: Blob, s: SoundTrack, from: number, to: number): Promise<Uint8Array<ArrayBuffer>> => (s.kept.as === "aac" ? adts(file, s, s.kept, from, to) : wav(file, s, s.kept, from, to));

/** One channel, all of them mixed, as a 16-bit WAV. */
async function wav(file: Blob, s: SoundTrack, k: Plain, from: number, to: number): Promise<Uint8Array<ArrayBuffer>> {
  const [first, last] = [from * s.frame, to * s.frame];
  const out = new DataView(new ArrayBuffer(44 + (last - first) * 2));
  const word = (at: number, w: string) => [...w].forEach((c, i) => out.setUint8(at + i, c.charCodeAt(0)));
  const rate = Math.round(s.rate);
  word(0, "RIFF");
  out.setUint32(4, out.byteLength - 8, true);
  word(8, "WAVEfmt ");
  [16, 1 | (1 << 16), rate, rate * 2, 2 | (16 << 16), 0, out.byteLength - 44].forEach((n, i) => out.setUint32(16 + i * 4, n, true));
  word(36, "data");
  const wide = k.bytes * s.channels;
  const number = (v: DataView, at: number) => {
    if (k.float) return k.bytes === 8 ? v.getFloat64(at, k.little) : v.getFloat32(at, k.little);
    if (k.bytes === 2) return v.getInt16(at, k.little) / 2 ** 15;
    if (k.bytes === 4) return v.getInt32(at, k.little) / 2 ** 31;
    return (k.little ? (v.getInt8(at + 2) << 16) | v.getUint16(at, true) : (v.getInt8(at) << 16) | v.getUint16(at + 1)) / 2 ** 23;
  };
  for (let c = 0; c < k.offsets.length; c += 1) {
    const [a, b] = [Math.max(first, k.firsts[c]), Math.min(last, k.firsts[c + 1])];
    if (a >= b) continue;
    const at = k.offsets[c] + (a - k.firsts[c]) * wide;
    const v = new DataView(await file.slice(at, at + (b - a) * wide).arrayBuffer());
    for (let i = 0; i < b - a; i += 1) {
      let x = 0;
      for (let ch = 0; ch < s.channels; ch += 1) x += number(v, i * wide + ch * k.bytes);
      out.setInt16(44 + (a - first + i) * 2, Math.max(-32768, Math.min(32767, Math.round((x / s.channels) * 32768))), true);
    }
  }
  return new Uint8Array(out.buffer);
}

/** AAC frames [from, to) as an ADTS stream. Reads the span they sit in, which on a phone's file is mostly picture, in
 *  runs, so it never holds more than it needs. */
async function adts(file: Blob, { channels }: SoundTrack, s: Aac, from: number, to: number): Promise<Uint8Array<ArrayBuffer>> {
  let total = 0;
  for (let i = from; i < to; i += 1) total += s.sizes[i] + 7;
  const out = new Uint8Array(total);
  let at = 0;
  let i = from;
  while (i < to) {
    // Frames that sit next to each other in the file are read together.
    let j = i + 1;
    while (j < to && s.offsets[j] === s.offsets[j - 1] + s.sizes[j - 1]) j += 1;
    const start = s.offsets[i];
    const end = s.offsets[j - 1] + s.sizes[j - 1];
    const bytes = new Uint8Array(await file.slice(start, end).arrayBuffer());
    let read = 0;
    for (; i < j; i += 1) {
      const size = s.sizes[i];
      const whole = size + 7;
      out.set([0xff, 0xf1, (s.profile << 6) | (s.rateIndex << 2) | (channels >> 2), ((channels & 3) << 6) | (whole >> 11), (whole >> 3) & 0xff, ((whole & 7) << 5) | 0x1f, 0xfc], at);
      out.set(bytes.subarray(read, read + size), at + 7);
      at += whole;
      read += size;
    }
  }
  return out;
}
