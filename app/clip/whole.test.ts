// A recording made the way a phone hands one over: in pieces, with no length in it. The pieces here are made by hand,
// so what each sample holds is known and can be looked for in the file that comes out.

import assert from "node:assert/strict";
import { test } from "node:test";
import { readMovie } from "../film/mp4";
import { whole } from "./whole";

const u32 = (...n: number[]) => n.flatMap((x) => [(x >>> 24) & 255, (x >>> 16) & 255, (x >>> 8) & 255, x & 255]);
const box = (type: string, ...inside: number[][]): number[] => {
  const body = inside.flat();
  return [...u32(body.length + 8), ...[...type].map((c) => c.charCodeAt(0)), ...body];
};
const zeros = (n: number) => Array<number>(n).fill(0);

const [PICTURE, SOUND] = [1, 2];
type Track = { id: number; ticks: number; skip?: number };
const trak = ({ id, ticks, skip }: Track) =>
  box("trak",
    box("tkhd", u32(7, 0, 0, id, 0, 0), zeros(60)),
    ...(skip ? [box("edts", box("elst", u32(0, 1, 0, skip, 0x10000)))] : []),
    box("mdia",
      box("mdhd", u32(0, 0, 0, ticks, 0, 0)),
      box("hdlr", u32(0, 0), [...(id === PICTURE ? "vide" : "soun")].map((c) => c.charCodeAt(0)), zeros(13)),
      box("minf", id === PICTURE ? box("vmhd", u32(1, 0, 0)) : box("smhd", u32(0, 0)), box("stbl", box("stsd", u32(0, 1), box(id === PICTURE ? "avc1" : "mp4a", zeros(id === PICTURE ? 78 : 28))))),
    ),
  );
const front = (...tracks: Track[]) => [
  ...box("ftyp", u32(0x69736f35, 0)),
  ...box("moov", box("mvhd", u32(0, 0, 0, 1000, 0), zeros(80)), ...tracks.map(trak), box("mvex", ...tracks.map((t) => box("trex", u32(0, t.id, 1, 0, 0, 0x10000))))),
];
/** One piece: for each track, when it starts and its samples, each as [how long, the byte it's filled with, how many]. */
type Part = { id: number; at: number; samples: [number, number, number][]; key?: boolean };
const piece = (...parts: Part[]) => {
  const build = (places: number[]) =>
    box("moof", box("mfhd", u32(0, 1)), ...parts.map((p, i) =>
      box("traf",
        box("tfhd", u32(0x020000, p.id)),
        box("tfdt", u32(0, p.at)),
        box("trun", u32(0x000705, p.samples.length, places[i], p.key === false ? 0x10000 : 0x2000000), p.samples.flatMap(([long, , size], n) => u32(long, size, n || p.key === false ? 0x10000 : 0x2000000))),
      )));
  const data = parts.map((p) => p.samples.flatMap(([, fill, size]) => Array<number>(size).fill(fill)));
  const head = build(parts.map(() => 0)).length + 8;
  let at = head;
  const places = data.map((d) => (at += d.length) - d.length);
  return [...build(places), ...box("mdat", ...data)];
};
const file = (...bytes: number[][]) => new Blob([new Uint8Array(bytes.flat())], { type: "video/mp4" });
const bytesOf = async (b: Blob) => Buffer.from(await b.arrayBuffer());
/** What the new file's own index says is in it, track by track, checked against the bytes it points at. */
function tables(b: Buffer) {
  const inside = (from: number, to: number): { type: string; at: number; end: number }[] => {
    const out = [];
    for (let p = from; p < to; ) {
      const size = b.readUInt32BE(p);
      out.push({ type: b.toString("latin1", p + 4, p + 8), at: p + 8, end: p + size });
      p += size;
    }
    return out;
  };
  const find = (from: number, to: number, ...path: string[]): { at: number; end: number } => {
    const hit = inside(from, to).find((x) => x.type === path[0]);
    assert.ok(hit, `no ${path[0]}`);
    return path.length > 1 ? find(hit.at, hit.end, ...path.slice(1)) : hit;
  };
  const moov = find(0, b.length, "moov");
  return inside(moov.at, moov.end).filter((x) => x.type === "trak").map((t) => {
    const stbl = find(t.at, t.end, "mdia", "minf", "stbl");
    const table = (type: string, wide: number) => {
      const s = find(stbl.at, stbl.end, type);
      const from = s.at + (type === "stsz" ? 12 : 8), n = b.readUInt32BE(from - 4);
      return Array.from({ length: n }, (_, i) => Array.from({ length: wide }, (_, k) => b.readUInt32BE(from + 4 * (i * wide + k))));
    };
    const elst = find(t.at, t.end, "edts", "elst");
    const sizes = table("stsz", 1).flat(), places = table("stco", 1).flat(), stsc = table("stsc", 3);
    const fills: number[] = [];
    let n = 0;
    places.forEach((from, chunk) => {
      const per = stsc.filter(([first]) => first <= chunk + 1).at(-1)?.[1] ?? 0;
      for (let i = 0, p = from; i < per; i += 1, n += 1) {
        const got = new Set(b.subarray(p, p + sizes[n]));
        assert.equal(got.size, 1, "a sample is all its own bytes");
        fills.push([...got][0]);
        p += sizes[n];
      }
    });
    assert.equal(n, sizes.length);
    return { fills, stts: table("stts", 2), edits: Array.from({ length: b.readUInt32BE(elst.at + 4) }, (_, i) => [b.readUInt32BE(elst.at + 8 + 12 * i), b.readInt32BE(elst.at + 12 + 12 * i)]) };
  });
}

const both = [{ id: PICTURE, ticks: 1000 }, { id: SOUND, ticks: 1000 }];
test("the pieces become one file, with every sample where it says it is and the length in it", async () => {
  const made = await whole(file(
    front(...both),
    piece({ id: PICTURE, at: 0, samples: [[500, 11, 40], [500, 12, 7]] }, { id: SOUND, at: 0, samples: [[1000, 21, 9]] }),
    piece({ id: PICTURE, at: 1000, samples: [[500, 13, 33]], key: true }, { id: SOUND, at: 1000, samples: [[250, 22, 5], [250, 23, 6]] }),
  ));
  assert.equal(made.picture, 1500);
  assert.equal(made.sound, 1500);
  const out = await bytesOf(made.file);
  assert.equal(out.includes("moof"), false);
  const [picture, sound] = tables(out);
  assert.deepEqual(picture.fills, [11, 12, 13]);
  assert.deepEqual(sound.fills, [21, 22, 23]);
  assert.deepEqual(picture.stts, [[3, 500]]);
  assert.ok(await readMovie(made.file), "and the page's own reader can open it");
});

test("sound that starts later than the picture waits for it, and an encoder's run-in is skipped", async () => {
  const made = await whole(file(
    front({ id: PICTURE, ticks: 1000 }, { id: SOUND, ticks: 48_000, skip: 1024 }),
    piece({ id: PICTURE, at: 5000, samples: [[1000, 1, 8]] }, { id: SOUND, at: 48_000 * 5.2, samples: [[24_000, 2, 8]] }),
  ));
  const [picture, sound] = tables(await bytesOf(made.file));
  assert.deepEqual(picture.edits, [[1000, 0]]);
  assert.deepEqual(sound.edits, [[200, -1], [479, 1024]], "0.2 s of nothing, then from after the run-in");
});

test("a gap in the pictures is filled by the one before it, so the voice stays with them", async () => {
  const made = await whole(file(
    front(...both),
    piece({ id: PICTURE, at: 0, samples: [[33, 1, 4], [33, 2, 4]] }, { id: SOUND, at: 0, samples: [[1000, 9, 4]] }),
    piece({ id: PICTURE, at: 1000, samples: [[33, 3, 4]] }, { id: SOUND, at: 1000, samples: [[33, 8, 4]] }),
  ));
  assert.equal(made.picture, 1033);
  assert.deepEqual(tables(await bytesOf(made.file))[0].stts, [[1, 33], [1, 967], [1, 33]]);
});

test("a last piece that was never finished is left out, and the rest is kept", async () => {
  const good = [front(...both), piece({ id: PICTURE, at: 0, samples: [[500, 1, 8]] }, { id: SOUND, at: 0, samples: [[500, 2, 8]] })];
  const made = await whole(file(...good, piece({ id: PICTURE, at: 500, samples: [[500, 3, 8]] }).slice(0, 60)));
  assert.equal(made.picture, 500);
});

test("anything else is handed back as it was", async () => {
  for (const b of [new Blob([]), new Blob(["not a video"]), file(box("ftyp", zeros(8)), box("moov", zeros(4))), file(front(...both))]) {
    const made = await whole(b);
    assert.equal(made.file, b);
    assert.equal(made.picture, null);
  }
});
