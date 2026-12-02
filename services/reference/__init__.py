"""The reference layer: another player's swings, measured with the same rig, shown next to yours. Owner: aryan.

Left-hand support, for a left-handed reference player on Sat 5 Dec (a bonus):

- hands.py: which hand hit each block, from session.yaml (`hand` for the session, `hands:` for
  single blocks), and the geometry a left-hander's blocks are measured with when the phone stays put.
- mirror.py: a left-hander's skeleton, ball path, landing spot and hit row put into right-hand space,
  so they overlay a right-hander's.
- watch.py: the sign of forearm roll on either wrist (the SHOWCASE contract's either-wrist rule).

The reference template and comparison (Prompt 14):

- rows.py: a reference player's rows (blocks named REF...), found per session and player, put into
  right-hand space; exclude_reference() for anything that reads hits.parquet itself (Prompt 10's model).
- normalise.py: one swing right-handed, on the court's axes, hip-centred, time zero at contact, with the
  PRO SHAPE phase marks and a piecewise-linear time warp between them.
- features.py: the fixed list of numbers compared, each with its source (watch, video or sound) and unit,
  all read from the measuring code that already exists.
- template.py: the reference's medians and 10-90% bands from at least 15 clean hits, and the reference
  skeleton drawn at your size on your timing.
- virtual_watch.py: what a watch on the skeleton's wrist would have read, and its check against the real
  watch (scripts/virtual_watch_check.py writes c3.virtual_watch).
- speed_split.py: how much of a ball-speed gap goes with the forearm's turn rate.
- compare.py: your hits beside the template, feature by feature, and whether a fix moves you toward it.
- contact_sheet.py: your five phase frames above the reference's, orange over violet, for Claude to look at.
- difference.py: check_difference's verdicts: what Claude saw on a sheet, measured on the same hits.
- synth.py: made-up forehands and the MOCK reference set, for the tests and the MOCK demo.

The coach reaches this package through one door, coach/reference_tools.py (the agent's tools), which it
imports only when the reference tools are on; coach/watch_both.py is the watch-both mode.

Nothing in the right-hand path imports this package, and a right-hander's swings, rows and geometry
come back from every function here unchanged (the tests check both).
"""
