import assert from "node:assert/strict";
import { test } from "node:test";
import { spend } from "../game/costs";
import { decodeMatch, encodeMatch } from "../game/match";
import { ballAt, landings, matchOf, pointOf, readFilm, scoreAt, serveZones, unsure, type Film, type Say, type Seen } from "./film";

const seen = (o: Partial<Seen> = {}): Seen => ({ from: 10, to: 16, by: "near", shots: 4, last: "near", stroke: "backhand", end: "miss", where: "long", won: "far", sure: 0.9, flights: [], landed: [], ...o });
const film = (...points: Seen[]): Film => ({ points });
const who = { player: "Jo", against: "Sam", us: "near" as const, at: Date.UTC(2026, 11, 23) };

test("a miss is told as the player's own, with the shot and where it went", () => {
  assert.deepEqual(pointOf(seen(), "near"), { by: "us", won: false, end: "miss", stroke: "backhand", where: "long", secs: 6 });
});
test("the same point from the other end is one they were given, and the other player's shot isn't said", () => {
  assert.deepEqual(pointOf(seen(), "far"), { by: "them", won: true, end: "miss", secs: 6 });
});
test("a second serve and a double fault come through", () => {
  assert.deepEqual(pointOf(seen({ shots: 1, stroke: "serve", end: "double", second: true, where: "net" }), "near"), { by: "us", won: false, end: "double", second: true });
});
test("somebody saying it was good turns a miss into a winner with the same shot", () => {
  assert.deepEqual(pointOf(seen(), "near", "near"), { by: "us", won: true, end: "winner", stroke: "backhand", secs: 6 });
});
test("somebody saying a winner was lost leaves a miss with nothing made up about where", () => {
  const p = pointOf(seen({ end: "winner", won: "near", where: undefined }), "near", "far");
  assert.deepEqual(p, { by: "us", won: false, end: "miss", stroke: "backhand", secs: 6 });
});
test("a return somebody says didn't come back is a point to the serve", () => {
  const p = pointOf(seen({ by: "far", shots: 2, end: "winner", won: "near", where: undefined }), "near", "far");
  assert.equal(p.end, "serve");
  assert.equal(p.won, false);
});
test("a serve somebody says was lost is a double fault, and one that wasn't is an ace", () => {
  assert.equal(pointOf(seen({ shots: 1, stroke: "serve", end: "serve", won: "near", where: undefined }), "near", "far").end, "double");
  assert.equal(pointOf(seen({ shots: 1, stroke: "serve", end: "double", won: "far", where: "net" }), "near", "near").end, "serve");
});
test("saying what it already said changes nothing", () => {
  assert.deepEqual(pointOf(seen(), "near", "far"), pointOf(seen(), "near"));
});

test("it asks about the least sure first, and not again once it's told", () => {
  const f = film(seen({ sure: 0.7 }), seen(), seen({ sure: 0.55 }));
  assert.deepEqual(unsure(f), [2, 0]);
  assert.deepEqual(unsure(f, new Map([[2, "near" as const]])), [0]);
});

test("the match counts every point, keeps no games, and says it came from a video even through a link", () => {
  const m = matchOf(film(seen(), seen({ end: "winner", won: "near", where: undefined })), who);
  assert.equal(m.format.games, 0);
  assert.equal(spend([m]).played, 2);
  assert.equal(spend([m]).parts[0].part, "backhand");
  assert.equal(decodeMatch(encodeMatch(m))?.filmed, true);
  assert.equal(decodeMatch(encodeMatch({ ...m, filmed: undefined }))?.filmed, undefined);
});

test("the ball goes through the places it was seen, and is nowhere in between flights", () => {
  const flights = [{ hit: true, near: true, from: 1, to: 2, at: [[0, 0, 1], [0, 10, 3], [0, 20, 0]] as [number, number, number][] }];
  assert.deepEqual(ballAt({ flights }, 1), [0, 0, 1]);
  assert.deepEqual(ballAt({ flights }, 1.5), [0, 10, 3]);
  assert.deepEqual(ballAt({ flights }, 2), [0, 20, 0]);
  assert.equal(ballAt({ flights }, 2.5), null);
});
test("landings are turned to face up the page from either end, and a ball that fell off the net isn't one", () => {
  const f = film(seen({ landed: [{ by: "near", x: 2, y: 20 }, { by: "far", x: 2, y: 3.77 }, { by: "near", x: 0, y: 12 }] }));
  assert.deepEqual(landings(f, "near", false).map((l) => [l.x, Math.round(l.y * 100)]), [[2, 812]]);
  assert.deepEqual(landings(f, "far", false).map((l) => [l.x, Math.round(l.y * 100)]), [[-2, 812]]);
});

test("a file is only read as far as it makes sense", () => {
  assert.equal(readFilm(null), null);
  assert.equal(readFilm({ v: 2, points: [seen()] }), null);
  assert.equal(readFilm({ v: 1, points: [{ from: 1 }, null, "x"] }), null);
  const f = readFilm({ v: 1, points: [{ ...seen(), sure: 7, stroke: "lob", flights: [{ from: 1, to: 1, at: [] }, { hit: true, near: true, from: 1, to: 2, at: [[0, 0, 1], ["a"], [0, 1, 1]] }] }] });
  assert.equal(f?.points[0].sure, 1);
  assert.equal(f?.points[0].stroke, undefined);
  assert.equal(f?.points[0].flights.length, 1);
  assert.equal(f?.points[0].flights[0].at.length, 2);
});

test("after they change ends the same player's points and landings are still theirs", () => {
  const p = seen({ turned: true, by: "far", last: "far", won: "near" });
  assert.deepEqual(pointOf(p, "near"), pointOf(seen(), "near"));
  const f = film(seen({ turned: true, landed: [{ by: "far", x: 2, y: 3.77 }] }));
  assert.equal(landings(f, "near", false).length, 1);
  assert.equal(landings(f, "far", false).length, 0);
});
test("something that wasn't a point isn't counted, and the rest are", () => {
  const f = film(seen(), seen({ end: "winner", won: "near", where: undefined }));
  assert.equal(matchOf(f, who, new Map<number, Say>([[0, "none"]])).points.length, 1);
  assert.equal(matchOf(f, who, new Map<number, Say>([[0, "none"]])).points[0].won, true);
});
test("it asks when it isn't sure something was a point at all", () => {
  assert.deepEqual(unsure(film(seen({ real: 0.6 }), seen({ real: 0.95 }), seen({ sure: 0.55 }))), [2, 0]);
});
test("the score is told from the player's side, and dropped for the rest of a game once a point in it is put right", () => {
  const f = film(seen({ score: ["0", "0"] }), seen({ score: ["0", "15"] }), seen({ by: "far", score: ["15", "0"] }));
  assert.equal(scoreAt(f, 1, "near"), "0-15");
  assert.equal(scoreAt(f, 1, "far"), "15-0");
  assert.equal(scoreAt(f, 2, "near"), "0-15");
  assert.equal(scoreAt(f, 1, "near", new Map([[0, "far" as const]])), "0-15");
  assert.equal(scoreAt(f, 1, "near", new Map([[0, "near" as const]])), null);
  assert.equal(scoreAt(f, 2, "near", new Map([[0, "near" as const]])), "0-15");
  assert.equal(readFilm({ v: 1, points: [{ ...seen(), score: ["<b>", "15"] }] })?.points[0].score, undefined);
});

test("serves are counted by the third of the box they land in, with the points they won, from either end", () => {
  const f = film(
    seen({ won: "near", landed: [{ by: "near", x: -4, y: 16, serve: true }] }),
    seen({ won: "far", landed: [{ by: "near", x: -0.5, y: 17, serve: true }] }),
    seen({ turned: true, by: "far", won: "far", landed: [{ by: "far", x: 3.8, y: 7, serve: true }] }),
    seen({ won: "near", landed: [{ by: "near", x: 2, y: 16, serve: true }] }),
  );
  const at = (z: ReturnType<typeof serveZones>, box: string, zone: string) => { const q = z.find((k) => k.box === box && k.zone === zone)!; return [q.won, q.n]; };
  const z = serveZones(f, "near");
  assert.deepEqual(at(z, "left", "wide"), [2, 2]);
  assert.deepEqual(at(z, "left", "T"), [0, 1]);
  assert.deepEqual(at(z, "right", "body"), [1, 1]);
  assert.deepEqual(at(serveZones(f, "near", new Map<number, Say>([[0, "far"], [2, "none"]])), "left", "wide"), [0, 1]);
  assert.equal(serveZones(f, "far").reduce((n, k) => n + k.n, 0), 0);
});
