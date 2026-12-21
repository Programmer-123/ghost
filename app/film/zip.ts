// Opening a .zip on the phone: just enough to take one named file out of the kind an app shares. Small files can still
// be written the 64-bit way (Sensor Logger's are), so the real sizes are looked for where that puts them. No passwords.
// Uses the browser's own inflater.

const LIST = 0x02014b50;
const END = 0x06054b50;
const LOCAL = 0x04034b50;
const END64 = 0x06064b50;
const END64_AT = 0x07064b50;
/** What a 32-bit field says when the real number is somewhere else. */
const ELSEWHERE = 0xffffffff;

type Entry = { name: string; method: number; packed: number; size: number; at: number };

const long = (v: DataView, at: number) => Number(v.getBigUint64(at, true));
/** The 64-bit numbers in an entry's extra field, or none. */
function extras(v: DataView, from: number, length: number): number[] {
  const end = Math.min(from + length, v.byteLength);
  for (let p = from; p + 4 <= end; p += 4 + v.getUint16(p + 2, true)) {
    if (v.getUint16(p, true) !== 1) continue;
    const n = Math.floor(Math.min(v.getUint16(p + 2, true), end - p - 4) / 8);
    return Array.from({ length: Math.min(3, n) }, (_, i) => long(v, p + 4 + 8 * i));
  }
  return [];
}

async function entries(file: Blob): Promise<Entry[]> {
  const from = Math.max(0, file.size - 66_000); // the list's own address is in the last bytes, before a comment
  const tail = new DataView(await file.slice(from).arrayBuffer());
  let end = tail.byteLength - 22;
  while (end >= 0 && tail.getUint32(end, true) !== END) end -= 1;
  if (end < 0) throw new Error("not a zip");
  let [count, size, at] = [tail.getUint16(end + 10, true), tail.getUint32(end + 12, true), tail.getUint32(end + 16, true)];
  if ((count === 0xffff || size === ELSEWHERE || at === ELSEWHERE) && end >= 20 && tail.getUint32(end - 20, true) === END64_AT) {
    const big = long(tail, end - 12);
    const wide = new DataView(await file.slice(big, big + 56).arrayBuffer());
    if (wide.byteLength < 56 || wide.getUint32(0, true) !== END64) throw new Error("not a zip");
    [count, size, at] = [long(wide, 32), long(wide, 40), long(wide, 48)];
  }
  const list = new DataView(await file.slice(at, at + size).arrayBuffer());
  const text = new TextDecoder();
  const out: Entry[] = [];
  let p = 0;
  for (let i = 0; i < count && p + 46 <= list.byteLength && list.getUint32(p, true) === LIST; i += 1) {
    const [name, extra, note] = [list.getUint16(p + 28, true), list.getUint16(p + 30, true), list.getUint16(p + 32, true)];
    const wide = extras(list, p + 46 + name, extra);
    // The 64-bit numbers come in this order, and only the ones the 32-bit fields left out.
    const next = (v: number) => (v === ELSEWHERE && wide.length ? wide.shift()! : v);
    const full = next(list.getUint32(p + 24, true));
    const packed = next(list.getUint32(p + 20, true));
    out.push({ name: text.decode(new Uint8Array(list.buffer, p + 46, name)), method: list.getUint16(p + 10, true), packed, size: full, at: next(list.getUint32(p + 42, true)) });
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
