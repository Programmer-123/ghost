"""mapclick: a local page where a person clicks the front wall and floor marks for one phone spot of a session.

The clicks become pilot_eye.yaml's wall_px block (read by measure.fixes.wall_map and measure.wall_point) and its
floor_px block (read by bounce), with provenance source: hand-clicked and clicked_by: <the person>. While clicking,
the page fits both maps with measure's and bounce's own functions and shows each click's error, so a mis-click is
obvious. mapclick cannot verify who clicked, or that a click that agrees with the map is on the right mark.

Run: python -m mapclick <session> --spot A --video <clip> --by <name> [--apply | --marks bounce | --marks wall].
Modules: points, maps, floormap (the only bounce import), io, session, page, synth (MOCK court); marks, markpage
(bounce marks); wallmarks, wallpage, walltest (wall marks and the wall court test, 15 Dec). Nothing imports it.
"""
