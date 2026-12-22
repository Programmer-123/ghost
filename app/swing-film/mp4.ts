// Puts encoded pictures into an MP4 that a phone, WhatsApp and a computer all play: one H.264 track, no sound, with the
// table of contents first so it starts before it has all arrived. The browser's encoder gives the pictures; it doesn't
// give a file. The layout is ISO/IEC 14496-12 (the boxes) and 14496-15 (H.264 in them).

export type Sample = {
  data: Uint8Array<ArrayBuffer>;
  /** Can be shown without the ones before it. */
  key: boolean;
  /** When it is shown, in pictures from the start. The samples come in the order they are decoded. */
  at: number;
};

/** One second's worth of file time, and what one picture takes of it, set by the film's rate. */
const TICKS = 30_000;
/** Pictures kept together in the file. */
const RUN = 30;

const joined = (parts: Uint8Array[]): Uint8Array<ArrayBuffer> => {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) { out.set(p, at); at += p.length; }
  return out;
};
const bytes = (size: number, ...values: number[]) => {
  const out = new Uint8Array(size * values.length), view = new DataView(out.buffer);
  values.forEach((v, i) => (size === 4 ? view.setUint32(i * 4, v >>> 0) : size === 2 ? view.setUint16(i * 2, v) : view.setUint8(i, v)));
  return out;
};
const u32 = (...v: number[]) => bytes(4, ...v), u16 = (...v: number[]) => bytes(2, ...v), u8 = (...v: number[]) => bytes(1, ...v);
const text = (s: string) => new TextEncoder().encode(s);
const box = (name: string, ...parts: Uint8Array[]) => {
  const body = joined(parts);
  return joined([u32(body.length + 8), text(name), body]);
};
/** A box that carries a version and flags first. */
const full = (name: string, version: number, flags: number, ...parts: Uint8Array[]) => box(name, u32((version << 24) | flags), ...parts);
/** No turning and no scaling. */
const STRAIGHT = u32(0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000);

export type Track = {
  wide: number;
  high: number;
  fps: number;
  /** The encoder's own description of how to decode it (an avcC record). */
  avcC: Uint8Array;
  samples: readonly Sample[];
};

export function mp4({ wide, high, fps, avcC, samples }: Track): Uint8Array<ArrayBuffer> {
  const each = Math.round(TICKS / fps), long = samples.length * each;
  // An encoder may send a picture before one that is shown earlier. Then each says how long after its turn it is shown,
  // and the whole film is moved along so that none is shown before it has been decoded.
  const early = Math.max(0, ...samples.map((s, i) => i - s.at));
  const shifts = samples.map((s, i) => (s.at - i + early) * each);
  const turned = shifts.some((s) => s !== 0);
  const keys = samples.flatMap((s, i) => (s.key ? [i + 1] : []));
  const runs = Array.from({ length: Math.ceil(samples.length / RUN) }, (_, i) => samples.slice(i * RUN, (i + 1) * RUN));
  const rest = samples.length % RUN;

  const avc1 = box(
    "avc1", new Uint8Array(6), u16(1), new Uint8Array(16), u16(wide, high), u32(0x480000, 0x480000, 0), u16(1), new Uint8Array(32), u16(24, 0xffff),
    box("avcC", avcC),
  );
  const moov = (start: number) => {
    let at = start;
    const starts = runs.map((run) => { const here = at; at += run.reduce((n, s) => n + s.data.length, 0); return here; });
    const stbl = box(
      "stbl",
      full("stsd", 0, 0, u32(1), avc1),
      full("stts", 0, 0, u32(1, samples.length, each)),
      ...(turned ? [full("ctts", 0, 0, u32(shifts.length, ...shifts.flatMap((s) => [1, s])))] : []),
      full("stss", 0, 0, u32(keys.length, ...keys)),
      full("stsc", 0, 0, u32(...(rest && runs.length > 1 ? [2, 1, RUN, 1, runs.length, rest, 1] : [1, 1, rest || RUN, 1]))),
      full("stsz", 0, 0, u32(0, samples.length, ...samples.map((s) => s.data.length))),
      full("stco", 0, 0, u32(starts.length, ...starts)),
    );
    const minf = box("minf", full("vmhd", 0, 1, new Uint8Array(8)), box("dinf", full("dref", 0, 0, u32(1), full("url ", 0, 1))), stbl);
    const mdia = box(
      "mdia",
      full("mdhd", 0, 0, u32(0, 0, TICKS, long), u16(0x55c4, 0)), // no language
      full("hdlr", 0, 0, u32(0), text("vide"), new Uint8Array(12), text("Video"), u8(0)),
      minf,
    );
    const tkhd = full("tkhd", 0, 3, u32(0, 0, 1, 0, long), new Uint8Array(8), u16(0, 0, 0, 0), STRAIGHT, u32(wide * 0x10000, high * 0x10000));
    const edts = turned ? [box("edts", full("elst", 0, 0, u32(1, long, early * each, 0x10000)))] : [];
    return box(
      "moov",
      full("mvhd", 0, 0, u32(0, 0, TICKS, long, 0x10000), u16(0x100, 0), new Uint8Array(8), STRAIGHT, new Uint8Array(24), u32(2)),
      box("trak", tkhd, ...edts, mdia),
    );
  };
  const ftyp = box("ftyp", text("isom"), u32(0x200), text("isomiso2avc1mp41"));
  const head = ftyp.length + moov(0).length + 8;
  return joined([ftyp, moov(head), u32(8 + samples.reduce((n, s) => n + s.data.length, 0)), text("mdat"), ...samples.map((s) => s.data)]);
}
