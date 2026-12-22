// A player's count on its way to their coach. The player's phone locks it so that only the coach's own devices can open
// it, and puts it in the coach's letterbox on the server (site/keep/post.mjs), which can't.
//
// The letterbox has a pair of keys (ECDH on P-256, in the browser's own cryptography). One is for anybody: it locks. The
// other only the coach has, saved with everything else of theirs. A link the coach sends carries the address, which is
// the start of the first key's fingerprint, so a server that gave out a key of its own would be found out. Each letter
// gets a new pair as well, so two never have the same lock. No React, so letter.test.ts can run it.

import { fromText, open, seal, toText } from "./lock";

type Bytes = Uint8Array<ArrayBuffer>;
const CURVE = { name: "ECDH", namedCurve: "P-256" };
/** A key for anybody, as it is written out. */
const PUBLIC = 65;
const PURPOSE = "letter";

/** Where a letterbox is, from the key it gives out. */
export const addressOf = async (key: string) => toText(new Uint8Array(await crypto.subtle.digest("SHA-256", fromText(key)))).slice(0, 22);

/** A new letterbox: the key it gives out, and the one that opens what is in it. */
export async function newBox(): Promise<{ key: string; opens: Bytes }> {
  const pair = await crypto.subtle.generateKey(CURVE, true, ["deriveBits"]);
  const [key, opens] = await Promise.all([crypto.subtle.exportKey("raw", pair.publicKey), crypto.subtle.exportKey("pkcs8", pair.privateKey)]);
  return { key: toText(new Uint8Array(key)), opens: new Uint8Array(opens) };
}

/** The lock two keys make between them, for this letter to this letterbox and nothing else. */
async function lockOf(mine: CryptoKey, theirs: Bytes, letter: Bytes, box: Bytes): Promise<CryptoKey> {
  const shared = await crypto.subtle.deriveBits({ name: "ECDH", public: await crypto.subtle.importKey("raw", theirs, CURVE, false, []) }, mine, 256);
  const root = await crypto.subtle.importKey("raw", shared, "HKDF", false, ["deriveKey"]);
  const info = new Uint8Array([...new TextEncoder().encode("regroove post v1 "), ...letter, ...box]);
  return crypto.subtle.deriveKey({ name: "HKDF", hash: "SHA-256", salt: new Uint8Array(0), info }, root, { name: "AES-GCM", length: 256 }, false, ["encrypt", "decrypt"]);
}

/** Words locked for the letterbox with this key. */
export async function lockLetter(key: string, words: string): Promise<string> {
  const pair = await crypto.subtle.generateKey(CURVE, false, ["deriveBits"]);
  const mine = new Uint8Array(await crypto.subtle.exportKey("raw", pair.publicKey));
  const box = fromText(key);
  const sealed = await seal(await lockOf(pair.privateKey, box, mine, box), PURPOSE, new TextEncoder().encode(words) as Bytes, true);
  const out = new Uint8Array(PUBLIC + sealed.length);
  out.set(mine);
  out.set(sealed, PUBLIC);
  return toText(out);
}

/** What was in a letter, or an error when it wasn't locked for this letterbox. */
export async function openLetter(box: { key: string; opens: Bytes }, body: string): Promise<string> {
  const all = fromText(body);
  const theirs = all.slice(0, PUBLIC);
  const opens = await crypto.subtle.importKey("pkcs8", box.opens, CURVE, false, ["deriveBits"]);
  return new TextDecoder("utf-8", { fatal: true }).decode(await open(await lockOf(opens, theirs, theirs, fromText(box.key)), PURPOSE, all.slice(PUBLIC)));
}
