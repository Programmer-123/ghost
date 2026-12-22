// The locks on a coach's saved players. Everything is locked here, on the coach's own device, before it is sent, so the
// server only ever holds something it can't open (site/keep/README.md).
//
// One random key, made on the first device, does it all: from it come the token that finds the box, and the keys its
// book and its pictures are locked with. A way in is that key locked again with another secret: what the coach's passkey
// gives this page, or the secret in a spare key or a ten-minute link. The browser's own cryptography throughout
// (AES-256-GCM, HKDF, HMAC and SHA-256). No React, so lock.test.ts can run it.

type Bytes = Uint8Array<ArrayBuffer>;
const text = new TextEncoder();
const VERSION = 1;
const ZIPPED = 1;
const HEAD = 14; // version, flags, then 12 random bytes

export const toText = (bytes: Uint8Array): string => {
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
};
export const fromText = (s: string): Bytes => Uint8Array.from(atob(s.replace(/-/g, "+").replace(/_/g, "/")), (c) => c.charCodeAt(0));
export const random = (n: number): Bytes => crypto.getRandomValues(new Uint8Array(n));

const fingerprint = async (s: string) => Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", text.encode(s))), (b) => b.toString(16).padStart(2, "0")).join("");

/** Different keys for different uses, all from one secret. */
async function from(secret: Bytes) {
  const root = await crypto.subtle.importKey("raw", secret, "HKDF", false, ["deriveBits", "deriveKey"]);
  const how = (use: string) => ({ name: "HKDF", hash: "SHA-256", salt: new Uint8Array(0), info: text.encode(`regroove keep v1 ${use}`) });
  return {
    token: async (use: string) => toText(new Uint8Array(await crypto.subtle.deriveBits(how(use), root, 256))),
    lock: (use: string) => crypto.subtle.deriveKey(how(use), root, { name: "AES-GCM", length: 256 }, false, ["encrypt", "decrypt"]),
    names: (use: string) => crypto.subtle.deriveKey(how(use), root, { name: "HMAC", hash: "SHA-256", length: 256 }, false, ["sign"]),
  };
}

/** What a signed-in device works with. */
export type Keys = { /** Finds the box, and shows it may be opened. */ token: string; book: CryptoKey; picture: CryptoKey; names: CryptoKey; /** For the key that opens their letterbox. */ post: CryptoKey };
export const newMaster = () => random(32);
export async function keysOf(master: Bytes): Promise<Keys> {
  const k = await from(master);
  const [token, book, picture, names, post] = await Promise.all([k.token("box"), k.lock("book"), k.lock("picture"), k.names("picture names"), k.lock("post")]);
  return { token, book, picture, names, post };
}
/** Only the token: which coach this is. */
export const tokenOf = async (master: Bytes) => (await from(master)).token("box");

/** A way in: the token that asks for it, the name the server knows it by, and the key the master is locked with. */
export type Door = { token: string; name: string; key: CryptoKey };
export async function doorOf(secret: Bytes): Promise<Door> {
  const k = await from(secret);
  const [token, key] = await Promise.all([k.token("door"), k.lock("door key")]);
  return { token, name: await fingerprint(token), key };
}

const through = async (bytes: Bytes, how: GenericTransformStream): Promise<Bytes> => new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(how)).arrayBuffer());

/** Locked, for one purpose only: something locked as one thing can't be passed off as another. */
export async function seal(key: CryptoKey, purpose: string, plain: Bytes, zip = false): Promise<Bytes> {
  const zipped = zip && typeof CompressionStream === "function";
  const head = new Uint8Array(HEAD);
  head.set([VERSION, zipped ? ZIPPED : 0]);
  head.set(random(12), 2);
  const body = zipped ? await through(plain, new CompressionStream("gzip")) : plain;
  const locked = new Uint8Array(await crypto.subtle.encrypt({ name: "AES-GCM", iv: head.subarray(2), additionalData: text.encode(`${purpose} ${head[0]} ${head[1]}`) }, key, body));
  const out = new Uint8Array(HEAD + locked.length);
  out.set(head);
  out.set(locked, HEAD);
  return out;
}

/** What was locked, or an error when the key, the purpose or a single bit isn't right. */
export async function open(key: CryptoKey, purpose: string, sealed: Bytes): Promise<Bytes> {
  if (sealed.length < HEAD + 16 || sealed[0] !== VERSION) throw new Error("not something this page locked");
  const plain = new Uint8Array(await crypto.subtle.decrypt({ name: "AES-GCM", iv: sealed.subarray(2, HEAD), additionalData: text.encode(`${purpose} ${sealed[0]} ${sealed[1]}`) }, key, sealed.subarray(HEAD)));
  return sealed[1] & ZIPPED ? through(plain, new DecompressionStream("gzip")) : plain;
}

export const lockMaster = async (door: Door, master: Bytes) => toText(await seal(door.key, "door", master));
export const openMaster = async (door: Door, body: string) => open(door.key, "door", fromText(body));

export const lockJson = async (key: CryptoKey, purpose: string, v: unknown) => toText(await seal(key, purpose, text.encode(JSON.stringify(v)), true));
export const openJson = async (key: CryptoKey, purpose: string, body: string): Promise<unknown> => JSON.parse(new TextDecoder().decode(await open(key, purpose, fromText(body))));

/** A picture's name comes from what is in it, so the same one is never sent twice. Only the coach's key can work it out,
 *  so the server can't tell whether it has a picture somebody shows it. */
export const nameOfPicture = async (names: CryptoKey, payload: Bytes) => toText(new Uint8Array(await crypto.subtle.sign("HMAC", names, payload))).slice(0, 22);

/** A picture as it is sent: what is known about it, then its JPEG. */
export function pack(about: unknown, jpeg: Uint8Array): Bytes {
  const words = text.encode(JSON.stringify(about));
  const out = new Uint8Array(4 + words.length + jpeg.length);
  new DataView(out.buffer).setUint32(0, words.length);
  out.set(words, 4);
  out.set(jpeg, 4 + words.length);
  return out;
}
export function unpack(payload: Bytes): { about: unknown; jpeg: Bytes } {
  const n = new DataView(payload.buffer, payload.byteOffset).getUint32(0);
  if (4 + n > payload.length) throw new Error("not a picture");
  return { about: JSON.parse(new TextDecoder().decode(payload.subarray(4, 4 + n))), jpeg: payload.slice(4 + n) };
}

// ---- the secret in a link ------------------------------------------------------------------------------------------

/** A spare key and a ten-minute link both carry a whole secret, after the "#", which is never sent to a server. */
export const secretText = (secret: Uint8Array) => toText(secret);
export function readSecret(s: string): Bytes | null {
  if (!/^[\w-]{43}$/.test(s)) return null;
  const secret = fromText(s);
  return secret.length === 32 ? secret : null;
}
