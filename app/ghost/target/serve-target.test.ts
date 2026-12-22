// Serve target mode's plain logic. Run from the repo root:
//   JITI_JSX=1 JITI_ALIAS="{\"@/\":\"$PWD/\"}" node --import jiti/register --test app/ghost/target/*.test.ts
// The zones here are made-up settings for the tests, not results. services/serve/tests/test_targets.py parses the
// same snippet and checks the same words, so the page and the serve package can't drift apart.

import assert from "node:assert/strict";
import { test } from "node:test";
import {
  BOX,
  SERVE_EMPTY,
  SERVE_PRESETS,
  TIGHT_ZONE,
  drawnZone,
  inBox,
  nextCall,
  parseServeSaved,
  presetTarget,
  serveWords,
  serveYaml,
  type ServeTarget,
} from "./serve-target";

const wide = presetTarget("wide");
const T: ServeTarget = { ...presetTarget("T"), ...TIGHT_ZONE };

/** The snippet services/serve/tests/test_targets.py parses (keep the two copies the same). */
const SNIPPET =
  "targets:\n" +
  "  wide:\n    side: deuce\n    from_centre_m: 3.60\n    from_net_m: 5.40\n    half_width_m: 0.50\n    half_depth_m: 0.75\n" +
  "  T:\n    side: deuce\n    from_centre_m: 0.50\n    from_net_m: 5.40\n    half_width_m: 0.30\n    half_depth_m: 0.50\n";

test("the snippet is the targets: map services/serve/targets.py reads", () => {
  assert.equal(serveYaml([wide, T], "deuce"), SNIPPET);
  assert.equal(serveYaml([], "ad"), "");
  assert.match(serveYaml([wide], "ad"), /side: ad\n/);
});

test("the words are the ones python -m serve targets prints", () => {
  assert.equal(
    serveWords(wide, "deuce"),
    "3.60 m from the centre line, 5.40 m beyond the net (1.00 m short of the service line), deuce box; the zone reaches 0.50 m " +
      "either side and 0.75 m nearer the net and deeper (Ghost's standard zone)",
  );
  assert.equal(
    serveWords({ ...T, from_centre_m: 0.1, from_net_m: 6.0 }, "ad"),
    "0.10 m from the centre line, 6.00 m beyond the net (0.40 m short of the service line), ad box; the zone reaches 0.30 m " +
      "either side and 0.50 m nearer the net and deeper, cut off at the centre line and the service line",
  );
  assert.match(serveWords({ ...wide, from_net_m: 6.4 }, "deuce"), /\(on the service line\)/);
});

test("a zone stays in its box and is drawn cut off at the lines", () => {
  const t = inBox({ ...wide, from_centre_m: 9, from_net_m: -2, half_width_m: 0.001 });
  assert.equal(t.from_centre_m, 4.11);
  assert.equal(t.from_net_m, 0.05);
  assert.equal(t.half_width_m, 0.05);
  const z = drawnZone({ ...wide, from_centre_m: 4.0, from_net_m: 6.2 });
  assert.equal(z.side_hi_m, BOX.width_m);
  assert.equal(z.depth_hi_m, BOX.service_from_net_m);
  assert.equal(drawnZone({ ...T, from_centre_m: 0 }).side_lo_m, -BOX.centre_line_half_m);
});

test("the presets are wide, body and T, all a metre short of the service line", () => {
  assert.deepEqual(
    SERVE_PRESETS.map((p) => [p.id, p.key]),
    [
      ["wide", "w"],
      ["body", "y"],
      ["T", "t"],
    ],
  );
  for (const p of SERVE_PRESETS) assert.equal(p.from_net_m, BOX.service_from_net_m - 1);
});

test("the remembered state is read back safely, one block per target", () => {
  assert.deepEqual(parseServeSaved(null), SERVE_EMPTY);
  assert.deepEqual(parseServeSaved("not json"), SERVE_EMPTY);
  assert.deepEqual(parseServeSaved('{"blocks":[{"name":"lob"}]}'), SERVE_EMPTY);
  const s = parseServeSaved(JSON.stringify({ side: "ad", blocks: [wide, T, { ...wide, from_centre_m: 1 }], current: 9 }));
  assert.equal(s.side, "ad");
  assert.deepEqual(
    s.blocks.map((b) => [b.name, b.from_centre_m]),
    [
      ["wide", 3.6],
      ["T", 0.5],
    ],
  );
  assert.equal(s.current, 1);
  assert.equal(parseServeSaved(JSON.stringify({ side: "left", blocks: [wide] })).side, "deuce");
  assert.equal(nextCall([wide]), "body");
  assert.equal(nextCall([wide, T, presetTarget("body")]), null);
});
