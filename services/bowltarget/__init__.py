"""bowltarget: a target on the pitch for each block of a cricket net session, and what came of it. Owner: aryan.

A seam bowler in the nets picks a target for each block: a length band (how far from the batter's stumps the ball
should pitch) and a line zone (how far to the off or leg side of the middle-stump line). The web page
/ghost/target/bowling draws it top down, shows it full screen while they bowl, and writes the `bowling:` snippet for
session.yaml. Afterwards each delivery's pitching point is clicked on a local label page and mapped onto the pitch
through a homography solved from clicked crease corners (the method of services/serve, copied with credit). Each
delivery is then judged against its block's zone: in, a miss (too full, too short, wide of off, down leg), too close
to call, or no pitching point. The report says how many hit the zone, where the rest went, what the in-zone
deliveries did differently (targetmode's statistics and minimum), and which target was hit most reliably.

Report only: nothing in the coach, the trial runner, the measuring code or the trial model imports this package.
`python -m bowltarget --help` lists the commands; docs/frontier/BOWLTARGET.md explains it.
"""
