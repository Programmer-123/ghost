"""groundtarget: a target on the tennis court for each block of groundstrokes, and what came of it. Owner: aryan.

Before each block the player picks a target in the half court beyond the net: a forehand or backhand, cross-court or
down the line, deep (past the service line, or a depth band) or a short angle, or a rectangle of their own. The web
page /ghost/target/groundstrokes draws it on a court, shows it full screen while they play, and writes the
`groundstrokes:` snippet for session.yaml. The ball comes from services/rallytrack, read only through the JSON it
writes (never imported). Each of the wearer's shots is judged against its block's zone with serve's 2 SD rule (in,
a miss and which way, too close to call, no bounce), and the report says per block how many hit the zone (with a
95% interval), shows where they landed, says what the in-zone shots did differently on rallytrack's own fields
behind fixpolicy's shot gate, and gives a plain verdict. Rows rallytrack labels PREDICTED are counted apart.

Report only: nothing in the coach, the trial runner, the measuring code or the pipeline imports this package.
`python -m groundtarget --help` lists the commands; docs/frontier/GROUNDTARGET.md explains it.
"""
