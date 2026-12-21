// Opening a .zip on the phone: just enough to take one named file out of the kind a phone's share sheet makes. No
// passwords and no archives over 4 GB. Uses the browser's own inflater.

const LIST = 0x02014b50;
const END = 0x06054b50;
const LOCAL = 0x04034b50;

type Entry = { name: string; method: number; packed: number; size: number; at: number };

async function entries(file: Blob): Promise<Entry[]> {
  const from = Math.max(0, file.size - 66_000); // the list's own address is in the last bytes, before a comment
  const tail = new DataView(await file.slice(from).arrayBuffer());
  let end = tail.byteLength - 22;
  while (end >= 0 && tail.getUint32(end, true) !== END) end -= 1;
  if (end < 0) throw new Error("not a zip");
  const [count, size, at] = [tail.getUint16(end + 10, true), tail.getUint32(end + 12, true), tail.getUint32(end + 16, true)];
  const list = new DataView(await file.slice(at, at + size).arrayBuffer());
  const text = new TextDecoder();
  const out: Entry[] = [];
  let p = 0;
  for (let i = 0; i < count && p + 46 <= list.byteLength && list.getUint32(p, true) === LIST; i += 1) {
    const [name, extra, note] = [list.getUint16(p + 28, true), list.getUint16(p + 30, true), list.getUint16(p + 32, true)];
    out.push({ name: text.decode(new Uint8Array(list.buffer, p + 46, name)), method: list.getUint16(p + 10, true), packed: list.getUint32(p + 20, true), size: list.getUint32(p + 24, true), at: list.getUint32(p + 42, true) });
    p += 46 + name + extra + note;
  }
  return out;
}

/** The text of every file in the zip whose own name (no folders) `want` says yes to. */
export async function unzip(file: Blob, want: (name: string) => boolean, max = 200_000_000): Promise<{ name: string; text: string }[]> {
  const out: { name: string; text: string }[] = [];
  for (const e of await entries(file)) {
    const name = e.name.split("/").at(-1) ?? "";
    if (!name || name.startsWith("._") || e.name.startsWith("__MACOSX") || !want(name)) continue;
    if (e.size > max || (e.method !== 0 && e.method !== 8)) throw new Error("can't open");
    const head = new DataView(await file.slice(e.at, e.at + 30).arrayBuffer());
    if (head.getUint32(0, true) !== LOCAL) throw new Error("not a zip");
    const start = e.at + 30 + head.getUint16(26, true) + head.getUint16(28, true);
    const packed = file.slice(start, start + e.packed);
    const stream = e.method === 8 ? packed.stream().pipeThrough(new DecompressionStream("deflate-raw")) : packed.stream();
    out.push({ name, text: await new Response(stream).text() });
  }
  return out;
}
