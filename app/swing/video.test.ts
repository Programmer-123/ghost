import assert from "node:assert/strict";
import { test, type TestContext } from "node:test";
import { ClipError } from "./trouble";
import { covers, openFilm } from "./video";

test("the picture showing is told apart from the one before it and the one after, at 30, 60 and 240 a second", () => {
  for (const fps of [30, 59.94, 240]) {
    const each = 1 / fps, start = (k: number) => k * each, middle = (k: number) => (k + 0.5) * each;
    for (const k of [0, 1, 919, 20_000]) {
      assert.ok(covers(start(k), middle(k), each), `${fps} a second, picture ${k}`);
      assert.ok(!covers(start(k - 1), middle(k), each), "the one before");
      assert.ok(!covers(start(k + 1), middle(k), each), "the one after");
    }
  }
});

/** What the made-up video does when asked to jump: lands late, lands at once, never lands, or fails. */
type Jump = { lands: number; shows: number } | "never" | "error";
/** And when it is opened: "asleep" says nothing until it's asked to play, "stalled" opens but never starts playing. */
type Opens = "well" | "asleep" | "never" | "stalled" | "error";
const EACH = 1000 / 30;

/**
 * A browser with just enough of a video in it, and a clock that is wound by hand so nothing here really waits. Its
 * pictures last `lasts` ms. A `silent` one says nothing when a jump lands on the picture already showing.
 */
function browser(t: TestContext, jumps: Jump[], opens: Opens = "well", { lasts = EACH, silent = false } = {}) {
  t.mock.timers.enable({ apis: ["setTimeout", "setInterval", "Date"] });
  t.mock.method(performance, "now", () => Date.now());
  const seen = { opened: 0, on: 0, showing: -1 };
  class Video extends EventTarget {
    style = {}; error: { message: string } | null = null; videoWidth = 640; videoHeight = 360; duration = 60; src = "";
    asked: ((now: number, about: { mediaTime: number }) => void) | null = null;
    at = 0;
    setAttribute() {}
    removeAttribute() { this.src = ""; }
    remove() { seen.on -= 1; }
    async play() {
      if (opens === "asleep") this.awake();
      if (opens === "stalled") await new Promise(() => {});
    }
    pause() {}
    load() {
      if (!this.src) return;
      seen.opened += 1;
      if (opens === "error") setTimeout(() => this.dispatchEvent(new Event("error")), 10);
      if (opens === "well" || opens === "stalled") this.awake();
    }
    awake() { setTimeout(() => this.dispatchEvent(new Event("loadedmetadata")), 10); }
    requestVideoFrameCallback(f: NonNullable<Video["asked"]>) { this.asked = f; return 1; }
    cancelVideoFrameCallback() {}
    get currentTime() { return this.at; }
    set currentTime(s: number) {
      this.at = s;
      const jump = jumps.shift() ?? { lands: 20, shows: 0 };
      if (jump === "never") return;
      if (jump === "error") {
        setTimeout(() => { this.error = { message: "gave up" }; this.dispatchEvent(new Event("error")); }, 20);
        return;
      }
      setTimeout(() => this.dispatchEvent(new Event("seeked")), jump.lands);
      setTimeout(() => {
        const k = Math.floor((s * 1000) / lasts), f = this.asked, same = k === seen.showing;
        seen.showing = k;
        if (silent && same) return;
        this.asked = null;
        f?.(0, { mediaTime: (k * lasts) / 1000 });
      }, jump.lands + jump.shows);
    }
  }
  const document = Object.assign(new EventTarget(), { hidden: false, createElement: () => new Video(), body: { append: () => { seen.on += 1; } } });
  Object.assign(globalThis, { document, HTMLVideoElement: Video });
  /** Winds the clock until `p` has ended. */
  const until = async <T>(p: Promise<T>): Promise<T> => {
    let ended = false;
    p.catch(() => {}).finally(() => { ended = true; });
    for (let i = 0; !ended; i += 1) {
      assert.ok(i < 5000, "still waiting after 20 minutes");
      await new Promise((ok) => setImmediate(ok));
      if (!ended) t.mock.timers.tick(250);
    }
    return p;
  };
  return { seen, until };
}
const middle = (k: number) => (k + 0.5) * EACH;
const file = new Blob(["a video, for all this knows"]);

test("opening: asked to play at once, because an iPhone may load nothing until it is", async (t) => {
  const { seen, until } = browser(t, [], "asleep");
  await until(openFilm(file));
  assert.equal(seen.on, 1);
});

for (const [opens, why] of [["never", "stopped"], ["stalled", "stopped"], ["error", "video"]] as const) {
  test(`opening that ends in "${opens}" is "${why}", and the video is off the page`, async (t) => {
    const { seen, until } = browser(t, [], opens);
    await assert.rejects(until(openFilm(file)), (e) => e instanceof ClipError && e.why === why);
    assert.equal(seen.on, 0);
  });
}

test("a file the phone can't hand over is said to be that, not a video it can't play", async (t) => {
  const { until } = browser(t, [], "error");
  const away = new Blob(["still in iCloud"]);
  away.slice = () => Object.assign(new Blob(), { arrayBuffer: () => new Promise<ArrayBuffer>((_, no) => { setTimeout(() => no(new Error("not here")), 500); }) });
  await assert.rejects(until(openFilm(away)), (e) => e instanceof ClipError && e.why === "file");
});

test("a jump that says it has landed before the new picture is there is waited for", async (t) => {
  const { seen, until } = browser(t, [{ lands: 20, shows: 0 }, { lands: 20, shows: 1500 }]);
  const film = await until(openFilm(file));
  await until(film.goTo(middle(100), EACH));
  assert.equal(seen.showing, 100);
  await until(film.goTo(middle(101), EACH));
  assert.equal(seen.showing, 101, "not the picture before");
  assert.equal(seen.opened, 1);
});

for (const rate of [24, 10]) {
  for (const silent of [false, true]) {
    test(`a clip said to be 30 a second that shows ${rate}: the right pictures, without seconds of waiting${silent ? ", in a browser that says nothing about the same picture" : ""}`, async (t) => {
      const lasts = 1000 / rate, { seen, until } = browser(t, [], "well", { lasts, silent });
      const film = await until(openFilm(file)), from = Date.now(), n = 36;
      for (let k = 100; k < 100 + n; k += 1) {
        await until(film.goTo(middle(k), EACH));
        assert.equal(seen.showing, Math.floor(middle(k) / lasts));
      }
      // The clock here is wound 250 ms at a time, so every jump takes at least that.
      assert.ok(Date.now() - from < (silent ? 20_000 : 12_000), `${Date.now() - from} ms for ${n} jumps`);
    });
  }
}

test("a video that keeps failing is opened again three times in a clip, then that's the end of it", async (t) => {
  const well = { lands: 20, shows: 0 }, { seen, until } = browser(t, ["error", well, "error", well, "error", well, "error", well]);
  const film = await until(openFilm(file));
  for (const k of [100, 101, 102]) await until(film.goTo(middle(k), EACH));
  assert.equal(seen.opened, 4);
  await assert.rejects(until(film.goTo(middle(103), EACH)), (e) => e instanceof ClipError && e.why === "stuck");
  assert.equal(seen.opened, 4);
});

for (const [name, bad] of [["a jump that never lands", "never"], ["a video that fails part-way through a jump", "error"]] as const) {
  test(`${name}: the video is opened again and the same picture asked for once more`, async (t) => {
    const { seen, until } = browser(t, [bad]);
    const film = await until(openFilm(file));
    await until(film.goTo(middle(100), EACH));
    assert.equal(seen.showing, 100);
    assert.equal(seen.opened, 2);
  });

  test(`${name}, twice: ends with "stopped part-way", never "can't play that video" and never a wait for ever`, async (t) => {
    const { seen, until } = browser(t, [bad, bad]);
    const film = await until(openFilm(file));
    await assert.rejects(until(film.goTo(middle(100), EACH)), (e) => e instanceof ClipError && e.why === "stuck");
    film.close();
    assert.equal(seen.on, 0, "and it's off the page");
  });
}
