// The Monday reminder's file. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/coach/ics.test.ts

import assert from "node:assert/strict";
import { test } from "node:test";
import { mondayFile, nextMonday } from "./ics";

const inZone = (zone: string, check: () => void) => {
  const was = process.env.TZ;
  process.env.TZ = zone;
  try { check(); } finally { if (was === undefined) delete process.env.TZ; else process.env.TZ = was; }
};
const at = { url: "https://getregroove.com/coach/#/week", title: "Your players, this week", host: "getregroove.com" };

test("it starts on the next Monday at nine, wherever the phone is", () => {
  for (const zone of ["Europe/London", "Pacific/Auckland", "America/Los_Angeles"]) {
    inZone(zone, () => {
      const on = (d: number, h: number, m = 0) => { const n = nextMonday(new Date(2026, 11, d, h, m).getTime()); return [n.getDate(), n.getHours(), n.getDay()]; };
      assert.deepEqual(on(22, 20), [28, 9, 1], `${zone}: a Tuesday`);
      assert.deepEqual(on(27, 23, 59), [28, 9, 1], `${zone}: the night before`);
      assert.deepEqual(on(21, 8, 59), [21, 9, 1], `${zone}: that morning`);
      assert.deepEqual(on(21, 9), [28, 9, 1], `${zone}: too late for today`);
      const spring = nextMonday(new Date(2026, 2, 28, 12).getTime()); // the clocks change in between, in London
      assert.deepEqual([spring.getMonth(), spring.getDate(), spring.getHours()], [2, 30, 9]);
    });
  }
});

test("the file is one a calendar can read", () => inZone("Europe/London", () => {
  const file = mondayFile(at, new Date(2026, 11, 22, 20, 5).getTime());
  const lines = file.split("\r\n");
  assert.ok(!/[^\r]\n/.test(file), "every line ends as the standard says");
  for (const l of lines) assert.ok(new TextEncoder().encode(l).length <= 75, l);
  const whole = file.replace(/\r\n /g, "");
  for (const l of ["BEGIN:VCALENDAR", "DTSTART:20261228T090000", "DTSTAMP:20261222T200500Z", "RRULE:FREQ=WEEKLY;BYDAY=MO", "UID:week@getregroove.com", "SUMMARY:Your players\\, this week", "URL:https://getregroove.com/coach/#/week", "END:VCALENDAR"]) {
    assert.ok(whole.split("\r\n").includes(l), l);
  }
  assert.equal(lines.at(-1), "", "it ends with a line end");
}));

test("a long address is folded between letters, not through one", () => {
  const url = `https://example.test/${"é".repeat(120)}`;
  const file = mondayFile({ ...at, url }, 0);
  assert.ok(file.replace(/\r\n /g, "").includes(`URL:${url}`));
  assert.ok(!file.includes("\ufffd"));
});
