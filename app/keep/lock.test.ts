import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { test } from "node:test";
import { doorOf, fromText, keysOf, lockJson, lockMaster, nameOfPicture, newMaster, open, openJson, openMaster, pack, random, readSecret, seal, secretText, toText, unpack } from "./lock";

const seven = new Uint8Array(32).fill(7);

test("the same key gives the same box on every device, and another key another", async () => {
  const [a, b, c] = await Promise.all([keysOf(seven), keysOf(seven.slice()), keysOf(newMaster())]);
  assert.equal(a.token, b.token);
  assert.notEqual(a.token, c.token);
  assert.match(a.token, /^[\w-]{43}$/);
  // Worked out separately with Node's own hkdf and hmac, and held still: a change here would lock every coach out of what they have saved.
  assert.equal(a.token, "nfZuOfn2BSTJ1bK8O6pYQmJrLSxnsK8RF5Vr887UqlM");
  assert.equal((await doorOf(seven)).token, "i_yPiFONBJO0IrDCQ7Fme0G_w9ZZWKQcZQY70cf2plk");
  assert.equal(await nameOfPicture(a.names, new Uint8Array([1, 2, 3])), "YEfWqTPq9Rvb8yosnnHoqp");
});

test("the server knows a door by the fingerprint of its token", async () => {
  const d = await doorOf(seven);
  assert.equal(d.name, createHash("sha256").update(d.token).digest("hex"));
});

test("a book comes back as it was, small, and different every time it's locked", async () => {
  const { book } = await keysOf(seven);
  const v = { plans: Array.from({ length: 200 }, (_, i) => ({ id: `p${i}`, player: "Zoë", counts: [] })) };
  const [one, two] = [await lockJson(book, "book", v), await lockJson(book, "book", v)];
  assert.deepEqual(await openJson(book, "book", one), v);
  assert.notEqual(one, two);
  assert.ok(one.length < JSON.stringify(v).length / 3);
});

test("nothing opens with the wrong key, for the wrong purpose, or with a bit changed", async () => {
  const { book, picture } = await keysOf(seven);
  const sealed = await seal(book, "book", new Uint8Array([1, 2, 3]));
  assert.deepEqual(await open(book, "book", sealed), new Uint8Array([1, 2, 3]));
  await assert.rejects(open(picture, "book", sealed));
  await assert.rejects(open(book, "picture x", sealed));
  for (const i of [1, 5, 14, sealed.length - 1]) {
    const bad = sealed.slice();
    bad[i] ^= 1;
    await assert.rejects(open(book, "book", bad), `byte ${i}`);
  }
  await assert.rejects(open(book, "book", sealed.slice(0, 20)));
});

test("a way in gives back the coach's key, and only to its own secret", async () => {
  const master = newMaster();
  const [mine, other] = [await doorOf(random(32)), await doorOf(random(32))];
  const body = await lockMaster(mine, master);
  assert.ok(body.length <= 200); // the most the server takes
  assert.deepEqual(await openMaster(mine, body), master);
  await assert.rejects(openMaster(other, body));
});

test("a picture and what is known about it travel together", () => {
  const jpeg = random(500);
  const { about, jpeg: back } = unpack(pack({ w: 3, marks: [["é", 1]] }, jpeg));
  assert.deepEqual(about, { w: 3, marks: [["é", 1]] });
  assert.deepEqual(back, jpeg);
  assert.throws(() => unpack(new Uint8Array([255, 0, 0, 0, 1])));
});

test("text and bytes, and the secret in a link", () => {
  for (const n of [0, 1, 2, 3, 100_000]) {
    const b = random(n > 65_536 ? 65_536 : n);
    assert.deepEqual(fromText(toText(b)), b);
  }
  assert.deepEqual(readSecret(secretText(seven)), seven);
  for (const s of ["", "short", `${secretText(seven)}x`, secretText(seven).replace(/.$/, "!")]) assert.equal(readSecret(s), null);
});
