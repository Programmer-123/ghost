import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { test } from "node:test";
import { qrOf, qrPath } from "./qr";

const print = (text: string) => createHash("sha256").update(qrOf(text)!.map((r) => r.map(Number).join("")).join("\n")).digest("hex").slice(0, 16);

test("the codes are the ones ZXing and python-qrcode agreed on", () => {
  assert.deepEqual([14, 60, 300, 800, 2953].map((n) => print("https://ghost.example/#team=".padEnd(n, "aZ09-_").slice(0, n))), ["435ee0b279dc8f8d", "59229c54b04f3a2b", "c54dad3d6599fc2b", "c9d57e1700503555", "df445ce6150b4c8c"]);
});

test("a code grows with its text, and stops where codes do", () => {
  assert.equal(qrOf("x".repeat(17))!.length, 21);
  assert.equal(qrOf("x".repeat(18))!.length, 25);
  assert.equal(qrOf("x".repeat(2953))!.length, 177);
  assert.equal(qrOf("x".repeat(2954)), null);
  assert.equal(qrPath([[true, false], [false, true]]), "M0 0h1v1h-1zM1 1h1v1h-1z");
});
