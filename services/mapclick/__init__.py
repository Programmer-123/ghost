"""mapclick: a local page where a person clicks the front wall and floor marks for one phone spot of a session.

The clicks become pilot_eye.yaml's wall_px block (read by measure.fixes.wall_map and measure.wall_point) and its
floor_px block (read by bounce), with provenance source: hand-clicked and clicked_by: <the person>. While clicking,
the page fits both maps with measure's and bounce's own functions and shows each click's error, so a mis-click is
obvious. mapclick cannot verify who clicked, or that a click that agrees with the map is on the right mark.

Run: python -m mapclick <session> --spot A --video <clip> --by <name> [--apply]. Nothing imports mapclick.
Modules: points (the marks), maps (the check, the blocks), floormap (the only bounce import), io (files and
guards), session (one page's work), page (HTML and the local server), synth (a drawn court for the tests, MOCK).
"""
