// A recording made into an ordinary video file. Safari and Chrome both write one in pieces while it's being made, with no
// length in it or the wrong one, and some players then show no length, can't be scrubbed or stop early. This reads the
// pieces' own lists and writes one index at the front, as a phone's camera would. The pictures and the sound aren't
// touched or copied, so it takes no time and no memory. It also adds up how long the pictures and the sound really last,
// which is how the page knows when a phone has lost the end (WebKit bugs 299164 and 315091).
//
// Anything it doesn't recognise is left as it was: a file that plays most places beats none. No React and no browser
// calls but Blob, so whole.test.ts can run it.

type Box = { type: string; start: number; body: number; end: number };
/** One picture, or one moment of sound: how long it lasts and when it shows, in the track's own ticks. */
type Sample = { size: number; long: number; late: number; key: boolean };
/** Samples that lie side by side in the file. */
type Run = { from: number; samples: Sample[]; bytes: number };
type Track = {
  id: number;
  picture: boolean;
  /** Ticks a second. */
  ticks: number;
  /** Where its sound or picture starts inside its first sample, ticks: an AAC encoder's run-in, to be skipped. */
  skip: number;
  /** Boxes that say what it holds, kept as they are. */
  tkhd: Uint8Array;
  mdhd: Uint8Array;
  hdlr: Uint8Array;
  head: Uint8Array;
  stsd: Uint8Array;
  runs: Run[];
  /** When the first sample starts, ticks, and where the next would. */
  start: number | null;
  next: number;
};

export type Whole = {
  file: Blob;
  /** How long the pictures and the sound last, ms. Null where the file wasn't one this can read. */
  picture: number | null;
  sound: number | null;
};

const kind = (v: DataView, at: number) => String.fromCharCode(v.getUint8(at), v.getUint8(at + 1), v.getUint8(at + 2), v.getUint8(at + 3));
const big = (v: DataView, at: number) => v.getUint32(at) * 2 ** 32 + v.getUint32(at + 4);

function boxAt(v: DataView, at: number, end: number): Box {
  if (at + 8 > end) throw new Error("cut short");
  const small = v.getUint32(at);
  const body = at + (small === 1 ? 16 : 8);
  const size = small === 1 ? big(v, at + 8) : small || end - at; // 0 = to the end
  if (size < body - at) throw new Error("not a box");
  return { type: kind(v, at + 4), start: at, body, end: at + size };
}
function boxes(v: DataView, from: number, to: number): Box[] {
  const out: Box[] = [];
  for (let at = from; at < to; at = out[out.length - 1].end) out.push(boxAt(v, at, to));
  return out;
}
const only = (v: DataView, inside: Box, type: string) => boxes(v, inside.body, inside.end).filter((b) => b.type === type);
const one = (v: DataView, inside: Box, ...path: string[]): Box => {
  let at = inside;
  for (const type of path) {
    const [next] = only(v, at, type);
    if (!next) throw new Error(`no ${type}`);
    at = next;
  }
  return at;
};

/** What the front of the file says each track is, and what its pieces take for granted. */
function tracksOf(v: DataView, moov: Box): { tracks: Map<number, Track>; usual: Map<number, { long: number; size: number; flags: number }> } {
  const whole = (b: Box) => new Uint8Array(v.buffer, v.byteOffset + b.start, b.end - b.start).slice();
  const tracks = new Map<number, Track>();
  for (const trak of only(v, moov, "trak")) {
    const [tkhd, mdia] = [one(v, trak, "tkhd"), one(v, trak, "mdia")];
    const [mdhd, minf] = [one(v, mdia, "mdhd"), one(v, mdia, "minf")];
    const id = v.getUint32(tkhd.body + (v.getUint8(tkhd.body) ? 20 : 12));
    const picture = only(v, minf, "vmhd").length > 0;
    const edits = only(v, trak, "edts").flatMap((e) => only(v, e, "elst"));
    let skip = 0;
    for (const e of edits) {
      const wide = v.getUint8(e.body) === 1;
      const media = wide ? v.getInt32(e.body + 16) * 2 ** 32 + v.getUint32(e.body + 20) : v.getInt32(e.body + 12);
      if (v.getUint32(e.body + 4) === 1 && media > 0) skip = media;
    }
    tracks.set(id, {
      id, picture, skip,
      ticks: v.getUint32(mdhd.body + (v.getUint8(mdhd.body) ? 20 : 12)),
      tkhd: whole(tkhd), mdhd: whole(mdhd), hdlr: whole(one(v, mdia, "hdlr")), head: whole(one(v, minf, picture ? "vmhd" : "smhd")), stsd: whole(one(v, minf, "stbl", "stsd")),
      runs: [], start: null, next: 0,
    });
  }
  const usual = new Map<number, { long: number; size: number; flags: number }>();
  for (const trex of only(v, one(v, moov, "mvex"), "trex")) usual.set(v.getUint32(trex.body + 4), { long: v.getUint32(trex.body + 12), size: v.getUint32(trex.body + 16), flags: v.getUint32(trex.body + 20) });
  return { tracks, usual };
}

/** One piece's list of samples, added to its tracks. `base` is where the piece starts in the file. */
function addPiece(v: DataView, moof: Box, base: number, { tracks, usual }: ReturnType<typeof tracksOf>) {
  for (const traf of only(v, moof, "traf")) {
    const tfhd = one(v, traf, "tfhd");
    const flags = v.getUint32(tfhd.body) & 0xffffff;
    const track = tracks.get(v.getUint32(tfhd.body + 4));
    if (!track) continue;
    const set = usual.get(track.id) ?? { long: 0, size: 0, flags: 0 };
    let at = tfhd.body + 8;
    const read = (bit: number, was: number) => (flags & bit ? v.getUint32((at += 4) - 4) : was);
    const from = flags & 1 ? big(v, (at += 8) - 8) : base;
    if (flags & 2) at += 4;
    const [long, size, how] = [read(8, set.long), read(16, set.size), read(32, set.flags)];
    const [tfdt] = only(v, traf, "tfdt");
    if (tfdt) {
      const begins = v.getUint8(tfdt.body) ? big(v, tfdt.body + 4) : v.getUint32(tfdt.body + 4);
      // A gap in the sound, or in the pictures, is given to the sample before it, so the two never come apart.
      const last = track.runs.at(-1)?.samples.at(-1);
      if (last && begins !== track.next) last.long = Math.max(0, last.long + begins - track.next);
      if (track.start === null) track.start = begins;
      track.next = begins;
    }
    let after = from;
    for (const trun of only(v, traf, "trun")) {
      const has = v.getUint32(trun.body) & 0xffffff;
      const later = v.getUint8(trun.body) ? (n: number) => v.getInt32(n) : (n: number) => v.getUint32(n);
      const count = v.getUint32(trun.body + 4);
      let p = trun.body + 8;
      const start = has & 1 ? from + v.getInt32((p += 4) - 4) : after;
      const first = has & 4 ? v.getUint32((p += 4) - 4) : null;
      const run: Run = { from: start, samples: [], bytes: 0 };
      for (let i = 0; i < count; i += 1) {
        const s: Sample = { long, size, late: 0, key: true };
        if (has & 0x100) s.long = v.getUint32((p += 4) - 4);
        if (has & 0x200) s.size = v.getUint32((p += 4) - 4);
        const f = has & 0x400 ? v.getUint32((p += 4) - 4) : i === 0 && first !== null ? first : how;
        if (has & 0x800) s.late = later((p += 4) - 4);
        s.key = !(f & 0x10000);
        run.samples.push(s);
        run.bytes += s.size;
        track.next += s.long;
      }
      after = start + run.bytes;
      if (count) track.runs.push(run);
    }
  }
}

// ---- writing ------------------------------------------------------------------------------------------------------

const u32 = (...n: number[]) => {
  const out = new Uint8Array(n.length * 4);
  const v = new DataView(out.buffer);
  n.forEach((x, i) => v.setUint32(i * 4, x >>> 0));
  return out;
};
const box = (type: string, ...inside: Uint8Array[]) => {
  const out = new Uint8Array(8 + inside.reduce((n, b) => n + b.length, 0));
  out.set(u32(out.length));
  for (let i = 0; i < 4; i += 1) out[4 + i] = type.charCodeAt(i);
  let at = 8;
  for (const b of inside) {
    out.set(b, at);
    at += b.length;
  }
  return out;
};
/** The same number many times over is written once, with how many. */
const pairs = (n: readonly number[]) => {
  const out: number[] = [];
  for (const x of n) {
    if (out.length && out[out.length - 1] === x) out[out.length - 2] += 1;
    else out.push(1, x);
  }
  return out;
};
/** A header with its length put in: 32 or 64 bits, by the header's own version. */
const lasting = (header: Uint8Array, at32: number, at64: number, long: number) => {
  const out = header.slice();
  const v = new DataView(out.buffer);
  if (out[8]) {
    v.setUint32(at64, Math.floor(long / 2 ** 32));
    v.setUint32(at64 + 4, long % 2 ** 32);
  } else v.setUint32(at32, long);
  return out;
};

/** ms, which is what the whole file is timed in. */
const MS = 1000;

function trackBox(t: Track, places: number[]): { trak: Uint8Array; ms: number } {
  const samples = t.runs.flatMap((r) => r.samples);
  const long = samples.reduce((n, s) => n + s.long, 0);
  const waits = Math.round(((t.start ?? 0) / t.ticks) * MS);
  // A picture can be shown later than it is read, so the last to show isn't always the last in the list.
  let [from, end] = [0, 0];
  for (const s of samples) {
    end = Math.max(end, from + s.late + s.long);
    from += s.long;
  }
  const ms = Math.round(((end - t.skip) / t.ticks) * MS);
  const edits = [...(waits > 0 ? [[waits, 0xffffffff]] : []), [ms, t.skip]];
  const keys = samples.flatMap((s, i) => (s.key ? [i + 1] : []));
  // How many samples are in each run, said only where it changes.
  const runs = t.runs.flatMap((r, i) => (i && t.runs[i - 1].samples.length === r.samples.length ? [] : [i + 1, r.samples.length, 1]));
  const late = samples.some((s) => s.late !== 0);
  const table = box("stbl",
    t.stsd,
    ((p) => box("stts", u32(0, p.length / 2, ...p)))(pairs(samples.map((s) => s.long))),
    ...(late ? [((p) => box("ctts", u32(0x01000000, p.length / 2, ...p)))(pairs(samples.map((s) => s.late)))] : []),
    ...(keys.length < samples.length ? [box("stss", u32(0, keys.length), numbers(keys))] : []),
    box("stsc", u32(0, runs.length / 3, ...runs)),
    box("stsz", u32(0, 0, samples.length), numbers(samples.map((s) => s.size))),
    box("stco", u32(0, places.length), numbers(places)),
  );
  const self = box("dinf", box("dref", u32(0, 1), box("url ", u32(1))));
  const trak = box("trak",
    lasting(t.tkhd, 28, 36, waits + ms),
    box("edts", box("elst", u32(0, edits.length, ...edits.flatMap(([d, m]) => [d, m, 0x10000])))),
    box("mdia", lasting(t.mdhd, 24, 32, long), t.hdlr, box("minf", t.head, self, table)),
  );
  return { trak, ms: waits + ms };
}
/** Thousands of numbers, too many to hand to a function one by one. */
function numbers(n: readonly number[]): Uint8Array {
  const out = new Uint8Array(n.length * 4);
  const v = new DataView(out.buffer);
  n.forEach((x, i) => v.setUint32(i * 4, x));
  return out;
}

export async function whole(file: Blob): Promise<Whole> {
  try {
    return await made(file);
  } catch {
    return { file, picture: null, sound: null };
  }
}

async function made(file: Blob): Promise<Whole> {
  // Only the lists are read into memory: the pictures and the sound in between are skipped.
  const at = async (from: number, to: number) => new DataView(await file.slice(from, to).arrayBuffer());
  let known: ReturnType<typeof tracksOf> | null = null;
  let mvhd: Uint8Array | null = null;
  for (let p = 0; p + 8 <= file.size; ) {
    const head = boxAt(await at(p, Math.min(p + 16, file.size)), 0, Infinity);
    const size = Math.min(head.end, file.size - p);
    if (head.type === "moov" || head.type === "moof") {
      if (head.end > file.size - p) break; // the last piece never finished
      const v = await at(p, p + size);
      const box0 = boxAt(v, 0, v.byteLength);
      if (head.type === "moov") {
        known = tracksOf(v, box0);
        const m = one(v, box0, "mvhd");
        mvhd = new Uint8Array(v.buffer.slice(m.start, m.end));
      } else if (known) addPiece(v, box0, p, known);
    }
    p += size;
  }
  if (!known || !mvhd) throw new Error("no index");
  const tracks = [...known.tracks.values()].filter((t) => t.runs.length > 0 && t.ticks > 0);
  if (!tracks.some((t) => t.picture)) throw new Error("no pictures");

  // Every run in the order it was written, which keeps a moment's sound beside its pictures.
  const runs = tracks.flatMap((t) => t.runs.map((run) => ({ t, run }))).sort((a, b) => a.run.from - b.run.from);
  if (runs.some(({ run }) => run.from + run.bytes > file.size)) throw new Error("a run is missing");
  // The two start together where the first of them does.
  const least = Math.min(...tracks.map((t) => (t.start ?? 0) / t.ticks));
  for (const t of tracks) t.start = Math.round((t.start ?? 0) - least * t.ticks);

  const ftyp = box("ftyp", new TextEncoder().encode("isom"), u32(0x200), new TextEncoder().encode("isomiso2avc1mp41"));
  const index = (from: number) => {
    const places = new Map(tracks.map((t) => [t, [] as number[]]));
    let p = from;
    for (const { t, run } of runs) {
      places.get(t)?.push(p);
      p += run.bytes;
    }
    const each = tracks.map((t) => ({ t, ...trackBox(t, places.get(t) ?? []) }));
    const header = lasting(mvhd as Uint8Array, 24, 32, Math.max(...each.map((e) => e.ms)));
    new DataView(header.buffer).setUint32(header[8] ? 28 : 20, MS);
    return { moov: box("moov", header, ...each.map((e) => e.trak)), each };
  };
  // The index has to be written to know how long it is, and then again to say where everything after it lies.
  const start = ftyp.length + index(0).moov.length + 8;
  const { moov, each } = index(start);
  const bytes = runs.reduce((n, { run }) => n + run.bytes, 0);
  const parts = [ftyp, moov, u32(bytes + 8), new TextEncoder().encode("mdat")] as BlobPart[];
  const last = (picture: boolean) => each.find((e) => e.t.picture === picture)?.ms ?? null;
  return { file: new Blob([...parts, ...runs.map(({ run }) => file.slice(run.from, run.from + run.bytes))], { type: "video/mp4" }), picture: last(true), sound: last(false) };
}
