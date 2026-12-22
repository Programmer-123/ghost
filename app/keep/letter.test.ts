import assert from "node:assert/strict";
import { test } from "node:test";
import { addressOf as serverAddressOf } from "../../site/keep/keep.mjs";
import { addressOf, lockLetter, newBox, openLetter } from "./letter";
import { fromText, toText } from "./lock";

test("only the coach's own key opens a letter, and no two are locked alike", async () => {
  const [coach, other] = await Promise.all([newBox(), newBox()]);
  const words = "Zoë 14 of 40";
  const [one, two] = await Promise.all([lockLetter(coach.key, words), lockLetter(coach.key, words)]);
  assert.equal(await openLetter(coach, one), words);
  assert.equal(await openLetter(coach, two), words);
  assert.notEqual(one, two);
  assert.notEqual(one.slice(0, 80), two.slice(0, 80));
  await assert.rejects(openLetter(other, one));
  await assert.rejects(openLetter({ ...coach, key: other.key }, one));
});

test("a letter that was changed anywhere doesn't open", async () => {
  const coach = await newBox();
  const letter = fromText(await lockLetter(coach.key, "14 of 40"));
  for (let i = 0; i < letter.length; i += 1) {
    const bad = letter.slice();
    bad[i] ^= 1;
    await assert.rejects(openLetter(coach, toText(bad)), `byte ${i}`);
  }
  for (const n of [0, 10, 65, 80]) await assert.rejects(openLetter(coach, toText(letter.slice(0, n))));
});

test("the address in a link is the key's own, and the server works it out the same way", async () => {
  const { key } = await newBox();
  assert.match(key, /^[\w-]{87}$/);
  assert.match(await addressOf(key), /^[\w-]{22}$/);
  assert.equal(await addressOf(key), await serverAddressOf(key));
});

test("an address and a letter from today still work in any later version", async () => {
  // Made once, for nobody, and held still: a change here would lose what is waiting in every coach's letterbox.
  const key = "BCYwdhHNFZu2TBHF6EitulfFECYOU9q09ul-h-AK5Gnf38RgSZT2GISNnjzm6eNlfjwmAR9FARQ5wSvpbD4yBso";
  const opens = fromText("MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQg2ZDqidCpnsBiRQihufGzLjwS0M23fngagzYAH3uQ9SShRANCAAQmMHYRzRWbtkwRxehIrbpXxRAmDlPatPbpfofgCuRp39_EYEmU9hiEjZ485unjZX48JgEfRQEUOcEr6Ww-MgbK");
  const letter = "BLwY_iXNpYMV2_4wpcmrlQteRlqPYpIJq3K3Ei7gj2kNK1_vQcK6piALNIGLsdPvF9NpMIGtx1qm10p3FJKrMTYBAdhP7kjXPWVXulZeZXqWKa-2m56Dz2zKgWcG6RSzDEGtMQiIltN1RmOn1UYT4cjA1ukV86R8CIGYozturOc";
  assert.equal(await addressOf(key), "JeoXd4kjL1ZWZhBjcWC7sJ");
  assert.equal(await openLetter({ key, opens }, letter), "Zoë 14 of 40");
});
