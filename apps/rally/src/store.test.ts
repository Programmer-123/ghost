import assert from "node:assert/strict";
import { test } from "node:test";
import { dayNumber, Store } from "./store";

const box = (text: string | null = null) => { const b = { text, getItem: () => b.text, setItem: (_: string, v: string) => { b.text = v; } }; return b; };

test("days, wins and the week's best are kept, and a report says who came back", () => {
  const b = box(), s = new Store(b), day = dayNumber(new Date(2026, 11, 22)); assert.equal(s.report(), null);
  s.played(day); s.played(day); s.played(day + 8); s.beat("steady"); s.beat("steady"); assert.ok(s.week(2948, 31)); assert.ok(!s.week(2948, 30)); assert.ok(s.week(2948, 40));
  const again = new Store(b); assert.equal(again.data.games, 3); assert.deepEqual(again.data.beaten, ["steady"]); assert.equal(again.best(2948), 40);
  assert.equal(again.report(), "Ghost Rally: first played 22 Dec. Came back on 1 other day: 30 Dec. A week or more after the first go: yes, 1 day. 3 games.");
});

test("an older version's notes, nonsense and no storage at all are all fine", () => {
  const old = new Store(box('{"days":["2026-12-21","x"],"rounds":3,"pace":"club","best":{"1:club":{"score":5}},"sound":false}')); assert.deepEqual(old.data.days, ["2026-12-21"]); assert.equal(old.data.level, "steady"); assert.equal(old.data.sound, false);
  for (const text of ["", "null", "[1]", '{"weeks":7,"offset":"a","level":"boss"}']) { const s = new Store(box(text)); assert.equal(s.data.offset, 40); s.played(); }
  const none = new Store(null); none.played(); assert.equal(none.data.games, 1);
});
