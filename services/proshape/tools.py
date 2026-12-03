"""Agent tools for the coach (register them next to Prompt 14's reference tools).

Every result carries the SHAPE ONLY label and the source links, so the coach
can quote pro posture numbers without ever presenting them as speed, timing or
a prediction. The coach must still pick the fix from find_smallest_fix.
"""

from __future__ import annotations

import json
from pathlib import Path

from proshape import LABEL, PHASES
from proshape.compare import DEFAULT_TEMPLATE, compare
from proshape.shape import FEATURES, load_sensitivity
from proshape.skeleton import load
from proshape.template import GROUPS, choose, status

_GROUP = {"type": "string", "enum": list(GROUPS),
          "description": "all pros, men's pros or women's pros (the player's choice in settings)"}

TOOL_SPECS = [
    {
        "name": "list_pro_sources",
        "description": "List the public pro clips behind the PRO SHAPE template, with links and credits. "
                       "Use when the player asks which pros the shape comes from.",
        "input_schema": {"type": "object", "properties": {"group": _GROUP}, "additionalProperties": False},
    },
    {
        "name": "get_pro_shape",
        "description": "Pro posture at one phase: median and 10-90% range of each shape feature that is "
                       "measurable from the pro clips. Shape only: never speed, timing or ball flight.",
        "input_schema": {"type": "object", "properties": {"phase": {"type": "string", "enum": list(PHASES)},
                                                          "group": _GROUP},
                         "required": ["phase"], "additionalProperties": False},
    },
    {
        "name": "compare_to_pro_shape",
        "description": "Compare one of the player's swings with the PRO SHAPE template at four phases. "
                       "Returns per-feature verdicts (inside, above or below the pro range, or not measured). "
                       "Informs the explanation only; the fix still comes from find_smallest_fix.",
        "input_schema": {"type": "object", "properties": {"swing_path": {"type": "string"}, "group": _GROUP},
                         "required": ["swing_path"], "additionalProperties": False},
    },
]


class ProShapeTools:
    def __init__(self, template_path: str | Path = DEFAULT_TEMPLATE, swing_root: str | Path | None = None):
        self.template_path = Path(template_path)
        self.template = json.loads(self.template_path.read_text())
        self.sens = load_sensitivity()
        self.swing_root = Path(swing_root).resolve() if swing_root else None

    def _pick(self, group: str) -> tuple[dict, str] | dict:
        if group not in GROUPS:
            return {"error": f"group must be one of {list(GROUPS)}"}
        return choose(self.template_path, group)

    def list_pro_sources(self, group: str = "all") -> dict:
        picked = self._pick(group)
        if isinstance(picked, dict):
            return picked
        t, note = picked
        return {"label": LABEL, "group": t.get("group", "all"), "note": note, "status": status(t),
                "what": t.get("what"), "sources": t["sources"], "n_swings": t["n_swings"]}

    def get_pro_shape(self, phase: str, group: str = "all") -> dict:
        if phase not in PHASES:
            return {"error": f"phase must be one of {list(PHASES)}"}
        picked = self._pick(group)
        if isinstance(picked, dict):
            return picked
        t, note = picked
        feats = t["phases"][phase]["features"]
        return {"label": LABEL, "phase": phase, "group": t.get("group", "all"), "note": note, "status": status(t),
                "features": {f: dict(v, label=FEATURES[f]["label"], note=FEATURES[f]["note"],
                                     **({} if v.get("measurable") else {"shown_as": "not measured"}))
                             for f, v in feats.items()}}

    def compare_to_pro_shape(self, swing_path: str, group: str = "all") -> dict:
        path = Path(swing_path).resolve()
        if self.swing_root and self.swing_root not in path.parents:
            return {"error": "swing_path must be inside the processed swings folder"}
        if not path.exists():
            return {"error": f"no swing at {swing_path}"}
        picked = self._pick(group)
        if isinstance(picked, dict):
            return picked
        t, note = picked
        result = compare(load(path), t, self.sens, note=note)
        result.pop("overlay_mediapipe_axes")
        return result

    def run(self, name: str, args: dict) -> dict:
        group = str(args.get("group", "all"))
        if name == "list_pro_sources":
            return self.list_pro_sources(group)
        if name == "get_pro_shape":
            return self.get_pro_shape(str(args.get("phase", "")), group)
        if name == "compare_to_pro_shape":
            return self.compare_to_pro_shape(str(args.get("swing_path", "")), group)
        return {"error": f"unknown tool {name}"}
