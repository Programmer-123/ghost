// The PDF a lesson report goes as. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/coach/pdf.test.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import { pdfOf, type PdfPage } from "./pdf";

const page = (over: Partial<PdfPage> = {}): PdfPage => ({ jpeg: new Uint8Array([0xff, 0xd8, 1, 2, 3, 0xff, 0xd9]), px: [2160, 3840], size: [1080, 1920], words: [{ text: "35% → 63%", x: 84, y: 200, size: 40 }], links: [], ...over });
const read = (bytes: Uint8Array) => Buffer.from(bytes).toString("latin1");

test("every object is where the table at the end says it is", () => {
  const pdf = read(pdfOf([page(), page({ links: [{ url: "https://example.com/#plan=a", x: 84, y: 100, w: 900, h: 104 }] })], { title: "Zoë - lesson", author: "Sam" }));
  assert.ok(pdf.startsWith("%PDF-1.4\n") && pdf.endsWith("%%EOF\n"));
  const table = Number(/startxref\n(\d+)\n/.exec(pdf)![1]);
  assert.equal(pdf.slice(table, table + 5), "xref\n");
  const rows = [...pdf.slice(table).matchAll(/^(\d{10}) 00000 n $/gm)];
  assert.equal(rows.length, Number(/\/Size (\d+)/.exec(pdf)![1]) - 1);
  rows.forEach((r, i) => assert.ok(pdf.startsWith(`${i + 1} 0 obj\n`, Number(r[1]))));
});

test("every stream is as long as it says", () => {
  const pdf = read(pdfOf([page()], { title: "a", author: "b" }));
  const streams = [...pdf.matchAll(/\/Length (\d+) >>\nstream\n/g)];
  assert.equal(streams.length, 2);
  for (const s of streams) assert.equal(pdf.substr(s.index + s[0].length + Number(s[1]), 11), "\nendstream\n");
});

test("a page keeps its own height, and a button is measured from the bottom", () => {
  const pdf = read(pdfOf([page({ size: [1080, 1400], links: [{ url: "https://example.com/a(b)", x: 80, y: 1000, w: 920, h: 100 }] })], { title: "a", author: "b" }));
  assert.match(pdf, /\/MediaBox \[0 0 540 700\]/);
  assert.match(pdf, /\/Rect \[40 150 500 200\]/);
  assert.match(pdf, /\/URI \(https:\/\/example\.com\/a\\\(b\\\)\)/);
});

test("names in any letters are in the title, and a word can't break out of the page", () => {
  const pdf = read(pdfOf([page({ words: [{ text: "a) Tj ET (Zoë 李 \\", x: 0, y: 0, size: 20 }] })], { title: "李", author: "Sam" }));
  assert.match(pdf, /\/Title <FEFF674e>/);
  assert.ok(pdf.includes("(a\\) Tj ET \\(Zo\\353 ? \\\\) Tj ET"));
});
