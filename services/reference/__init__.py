"""The reference layer: another player's swings, measured with the same rig, shown next to yours. Owner: aryan.

Today it holds left-hand support, for a left-handed reference player on Sat 5 Dec (a bonus):

- hands.py: which hand hit each block, from session.yaml (`hand` for the session, `hands:` for
  single blocks), and the geometry a left-hander's blocks are measured with when the phone stays put.
- mirror.py: a left-hander's skeleton, ball path, landing spot and hit row put into right-hand space,
  so they overlay a right-hander's.
- watch.py: the sign of forearm roll on either wrist (the SHOWCASE contract's either-wrist rule).

Nothing in the right-hand path imports this package, and a right-hander's swings, rows and geometry
come back from every function here unchanged (the tests check it). Prompt 14 adds the reference
template and comparison tool next to these, and its normalise.py mirrors with mirror.py.
"""
