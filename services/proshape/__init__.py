"""Pro shape: posture references from a curated list of public pro clips.

Rules this package keeps (see docs/showcase/PROSHAPE.md):
- Same ruler: pro clips go through the same MediaPipe pose code as the player
  (pipeline.pose.extract_raw) and the same phase and feature code.
- Shape only. Pro clips are compared on posture at four phase marks. Never on
  speed, timing or ball flight. Each number carries a frame-rate band, and a
  feature whose band is too wide at the clip's real frame rate is not compared.
- Footage stays on the Mac that fetched it (data/raw/pro_clips/, git-ignored).
  Only derived skeletons, numbers and source links are shown. Nothing here
  rehosts, uploads or commits a clip.
- The pro template informs the coach. It never picks the fix: the smallest fix
  still comes from the player's own hits.
"""

LABEL = "PRO SHAPE · shape only"
PHASES = ("top", "forward", "contact", "finish")
