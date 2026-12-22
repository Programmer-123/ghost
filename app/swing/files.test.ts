// node --import jiti/register --test app/swing/*.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { LOADER, MODEL, WASM, fetchAll, piecesOf, type Net, type Piece } from "./files";
import { ClipError, Stopped } from "./trouble";

const PIECES: Piece[] = [0, 1, 2, 3].map((i) => ({ url: `tracker/p.${i}.bin`, bytes: 1000 + i, sent: 1000 + i, type: "application/octet-stream" }));
const body = (p: Piece) => new Uint8Array(p.bytes).fill(PIECES.indexOf(p) + 1);

/** A site and a browser that keeps what it's given. `answer` may stand in for the site; undefined means it answers properly. */
function net(answer: (p: Piece, time: number, stop: AbortSignal) => Response | Promise<Response> | undefined = () => undefined, keeps = true) {
  const store = new Map<string, Blob>(), asked: string[] = [], rests: number[] = [];
  const kept = {
    match: async (url: string) => (store.has(url) ? new Response(store.get(url)) : undefined),
    put: async (url: string, r: Response) => void store.set(url, await r.blob()),
    delete: async (url: string) => store.delete(url),
  } as unknown as Net["kept"];
  const made: Net = {
    kept: keeps ? kept : null,
    rest: async (ms) => void rests.push(ms),
    get: async (url, stop) => {
      asked.push(url);
      const p = PIECES.find((x) => x.url === url)!;
      return (await answer(p, asked.filter((u) => u === url).length, stop)) ?? new Response(body(p));
    },
  };
  return { net: made, store, asked, rests };
}
/** A connection that sends half and then breaks. */
const half = (p: Piece) => new Response(new ReadableStream({ start: (c) => c.enqueue(body(p).subarray(0, 500)), pull: (c) => c.error(new TypeError("network error")) }));
const right = async ({ files: blobs }: { files: Blob[] }) => {
  assert.equal(blobs.length, PIECES.length);
  for (const [i, b] of blobs.entries()) assert.deepEqual(new Uint8Array(await b.arrayBuffer()), body(PIECES[i]));
};

test("the first time downloads every piece, in order, and the second time downloads nothing and says nothing", async () => {
  const s = net(), said: [number, number][] = [];
  await right(await fetchAll(PIECES, s.net, (got, of) => said.push([got, of])));
  assert.equal(s.asked.length, 4);
  assert.deepEqual(said.at(-1), [4006, 4006]);
  assert.ok(said.every(([got], i) => !i || got >= said[i - 1][0]), "it never goes backwards when nothing fails");
  await right(await fetchAll(PIECES, s.net, () => assert.fail("nothing to say when it's all kept")));
  assert.equal(s.asked.length, 4);
});

test("a dropped connection is tried again, and only for the piece it was on", async () => {
  const s = net((p, time) => (p === PIECES[2] && time < 3 ? half(p) : undefined));
  await right(await fetchAll(PIECES, s.net, () => {}));
  assert.equal(s.asked.filter((u) => u === PIECES[2].url).length, 3);
  assert.equal(s.asked.length, 6);
  assert.deepEqual(s.rests, [1000, 2000]);
});

test("a connection that goes quiet is dropped and tried again", async () => {
  const s = net((p, time, stop) => (p === PIECES[0] && time === 1 ? new Response(new ReadableStream({ start: (c) => { c.enqueue(body(p).subarray(0, 10)); stop.addEventListener("abort", () => c.error(new Error("aborted"))); } })) : undefined));
  await right(await fetchAll(PIECES, s.net, () => {}, undefined, 30));
  assert.equal(s.asked.filter((u) => u === PIECES[0].url).length, 2);
});

test("with no connection it gives up, says so, and keeps the pieces that came", async () => {
  const s = net((p) => { if (p === PIECES[3]) throw new TypeError("Failed to fetch"); return undefined; });
  await assert.rejects(fetchAll(PIECES, s.net, () => {}), (e: ClipError) => e.why === "offline");
  assert.equal(s.store.size, 3);
  const again = net();
  for (const [k, v] of s.store) again.store.set(k, v);
  const said: number[] = [];
  await right(await fetchAll(PIECES, again.net, (got) => said.push(got)));
  assert.deepEqual(again.asked, [PIECES[3].url]);
  assert.ok(Math.max(...said) === 4006);
});

test("a sign-in page in the way, or a piece cut short, is never taken for the tracker", async () => {
  const s = net((p, time) => (p === PIECES[1] && time === 1 ? new Response("<html>Join our Wi-Fi</html>") : undefined));
  await right(await fetchAll(PIECES, s.net, () => {}));
  s.store.set(PIECES[1].url, new Blob(["short"]));
  await right(await fetchAll(PIECES, s.net, () => {}));
  assert.equal(s.asked.length, 6);
});

test("a page older than the site is told to reload, without trying again", async () => {
  const s = net((p) => (p === PIECES[0] ? new Response("", { status: 404 }) : undefined));
  await assert.rejects(fetchAll(PIECES, s.net, () => {}), (e: ClipError) => e.why === "outdated");
  assert.deepEqual(s.rests, []);
});

test("stopping ends it at once, and asking again carries on", async () => {
  const stop = new AbortController();
  const s = net((p, time, signal) => (p === PIECES[2] && time === 1 ? new Promise((_, no) => signal.addEventListener("abort", () => no(new Error("aborted")))) : undefined));
  const going = fetchAll(PIECES, s.net, () => {}, stop.signal);
  setTimeout(() => stop.abort(), 20);
  await assert.rejects(going, Stopped);
  assert.ok(!s.store.has(PIECES[2].url));
  const before = s.asked.length;
  await right(await fetchAll(PIECES, s.net, () => {}));
  assert.ok(s.asked.length - before <= 2);
});

test("a phone with no room gets the tracker anyway, and says it wasn't kept", async () => {
  const s = net(), put = s.net.kept!.put;
  s.net.kept!.put = async (url, r) => { if (String(url) === PIECES[2].url) throw new DOMException("full", "QuotaExceededError"); return put(url, r); };
  const got = await fetchAll(PIECES, s.net, () => {});
  await right(got);
  assert.equal(got.kept, "no-room");
  assert.deepEqual(s.rests, [], "no room isn't a bad connection, so it isn't downloaded again");
  // Next time only the piece there was no room for is missing, and with room for it everything is kept.
  s.net.kept!.put = put;
  assert.equal((await fetchAll(PIECES, s.net, () => {})).kept, "kept");
  assert.equal(s.asked.length, 5);
});

test("every file is kept with its own type, so it can be answered with as it is", async () => {
  const s = net(), types: Record<string, string | null> = {};
  s.net.get = async (url) => new Response(new Uint8Array([LOADER, WASM, MODEL[0]].find((p) => p.url === url)!.bytes), { headers: { "content-type": "text/plain" } });
  s.net.kept!.put = async (url, r) => void (types[String(url)] = r.headers.get("content-type"));
  await fetchAll([LOADER, WASM, MODEL[0]], s.net, () => {});
  assert.deepEqual(types, { [LOADER.url]: "text/javascript", [WASM.url]: "application/wasm", [MODEL[0].url]: "application/octet-stream" });
});

test("a browser that keeps nothing still gets the tracker, and says so", async () => {
  const s = net(undefined, false);
  assert.equal((await fetchAll(PIECES, s.net, () => {})).kept, "not-allowed");
  await right(await fetchAll(PIECES, s.net, () => {}));
  assert.equal(s.asked.length, 8);
});

test("the pieces add up to the whole model, and none is too big for the host", () => {
  assert.equal(MODEL.reduce((n, p) => n + p.bytes, 0), 30_664_242);
  assert.ok([WASM, ...MODEL].every((p) => p.bytes > 0 && p.bytes < 25 * 2 ** 20));
  assert.deepEqual(piecesOf({ file: "a", bytes: 10, pieces: 4 }).map((p) => p.bytes), [3, 3, 3, 1]);
});
