"""The whole pro shape pipeline in one command, from services/:

    python -m proshape.run                       # fetch, pose, swings, template, report
    python -m proshape.run --skip-fetch          # use clips already on disk
    python -m proshape.run --player ../data/processed/hit_0012.json   # also compare one of your swings
    python -m proshape.court <id>                # once per match clip, before its pose (shots=mixed)
    python -m proshape.run --skip-fetch --no-template   # swings and report only, no template written
    python -m proshape.run --skip-fetch --dedupe        # also mark strokes found twice (dupes.py; off until measured)

A hand-checked template on file (one with a hand_checked record, docs/showcase/PROSHAPE.md) is never replaced by an
automatic one unless --replace-hand-checked is given: the run then writes swings.json and report.md only.

Only straight forehand drives go into the template: from clips whose source says
so (shots=straight-drive), or from match play where the next ball says so
(rally.py). --intent any keeps every forehand, for comparison only.

Forehand or backhand comes from strokes.py: the classifier trained on this
computer (python -m proshape.strokes --train) when there is one, else the side rule.

Outputs, all in data/processed/pro_shape/ (git-ignored):
  pro_template.json   the PRO SHAPE template for all pros (derived skeletons and numbers, source links)
  pro_template_men.json, pro_template_women.json   the same for men's and women's pros
  swings.json         every swing found, accepted or not, with reasons
  report.md           the curation report: what each clip gave and why swings were dropped
  compare.json/.png   with --player: you over the pro shape
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from proshape import LABEL
from proshape import court as court_mod
from proshape import dupes, hits, players, shots, strokes
from proshape.extract import OUT_DIR, RAW_DIR, court_path, extract_clip, raw_path
from proshape.fetch import CLIP_DIR, RISK, fetch, local_file
from proshape.manifest import MANIFEST_PATH, Clip, load
from proshape.shape import load_sensitivity
from proshape.skeleton import load_raw
from proshape.match import analyse_match, set_intent, wanted
from proshape.pose2 import is_two
from proshape.rally import DRIVE
from proshape.swings import analyse
from proshape.template import MIN_GROUP_SWINGS, MIN_SAFE, build, hand_checked_on_file, swing_record, template_path

SHOT = "forehand"


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def match_hands(clip: Clip, raw2: dict, raw_file: Path, out_dir: Path = OUT_DIR, video_for=None):
    """(hand, hand_at, note) for a match clip. Only hand R+L needs to know who hits: by shirt colour, once you have
    said on the label page which colour is the left-hander (players.py)."""
    if clip.hand != "R+L":
        return clip.hand, None, ""
    answer = players.read_answers(out_dir).get(clip.id, {})
    if answer.get("hands") in ("R", "L"):
        return answer["hands"], None, f"both players play {answer['hands']} (your answer on the label page)"
    if "left_colour" not in answer:
        return "R+L", None, ("mixed-hand match: say which shirt is the left-hander on the label page "
                             "(python -m proshape.labelpage)")
    video = (video_for or (lambda c: local_file(c, CLIP_DIR)))(clip)
    if video is None:
        return "R+L", None, "mixed-hand match: the clip is not on disk, so the shirts cannot be read"
    samples = players.cached_samples(out_dir, clip.id, video, raw2, raw_file)
    return "R+L", players.hand_at(samples, answer, raw2), "who hits: by shirt colour"


def process(clips: list[Clip], sens: dict, raw_dir: Path = RAW_DIR, intent: str = DRIVE,
            court_for=court_path, labels: dict[str, str] | None = None, model: dict | None = None,
            out_dir: Path = OUT_DIR, video_for=None, hit_model: dict | None = None,
            dedupe: bool = False, shot_model: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Analyse every clip with saved pose. Returns (clip summaries, accepted template records).
    labels: your hand labels (label.py), which override the clip list and the rule.
    model: the stroke classifier (strokes.load_model); None means the side rule.
    hit_model: the hit check (hits.load_model); None means no swing is flagged as not a real shot.
    dedupe: mark a follow-through found as its own swing (dupes.py); off until measured.
    shot_model: the shot model (shots.load_model); None means the clip list and the next ball alone decide the shot."""
    summaries, records = [], []
    labels = labels or {}
    for clip in clips:
        path = raw_dir / f"{clip.id}.npz"
        if not path.exists():
            summaries.append({"clip": clip.id, "player": clip.player, "status": "no pose yet", "swings": []})
            continue
        raw = load_raw(path)
        meta = raw.get("meta", {})
        fps_unique = (meta.get("frames") or {}).get("fps_unique")
        try:
            if is_two(raw):
                cp = court_for(clip.id)
                if not Path(cp).exists():
                    raise ValueError(f"no court corners (python -m proshape.court {clip.id})")
                hand, hand_at, who = match_hands(clip, raw, path, out_dir, video_for)
                res = analyse_match(raw, sens, court_mod.load(cp), clip.id, fps_unique=fps_unique, hand=hand,
                                    hand_at=hand_at, model=model, dedupe=dedupe)
                res["note"] = "; ".join(x for x in (res.get("note"), who) if x)
            else:
                res = analyse(raw, sens, hand=clip.hand, slowdown=clip.slowdown, fps_unique=fps_unique,
                              clip_id=clip.id, view=clip.view, model=model)
                if dedupe:   # a solo clip has no rally chain; match clips are marked in analyse_match
                    dupes.mark(res["swings"])
        except ValueError as exc:
            summaries.append({"clip": clip.id, "player": clip.player, "status": f"failed: {exc}", "swings": []})
            continue
        hits.mark(res["swings"], hit_model)
        res["dedupe"] = dedupe
        res["shot_check"] = shots.mark(res["swings"], shot_model, raw, clip, court_for(clip.id))
        source = dict(meta.get("source") or {}, id=clip.id, url=clip.url, player=clip.player, group=clip.group,
                      credit=clip.credit or (meta.get("source") or {}).get("channel"))
        accepted, played = 0, {}
        for s in res["swings"]:
            set_intent(s, clip.shots)
            if s["id"] in labels:
                s["intent"], s["intent_from"] = labels[s["id"]], "your label"
            if s.get("ok") and s.get("shot") == SHOT:
                played[s["intent"]] = played.get(s["intent"], 0) + 1
            keep, why = wanted(s, intent)
            s["accepted"] = keep
            if keep:
                records.append(swing_record(s, source))
                accepted += 1
            elif why:
                s.setdefault("reasons", []).append(why)
        what = "straight forehand drives" if intent == DRIVE else f"{SHOT}s"
        strokes_found = {k: sum(1 for s in res["swings"] if s.get("shot") == k)
                         for k in ("forehand", "backhand", "unknown")}
        res.update(player=clip.player, view=clip.view, people=clip.people, url=clip.url, group=clip.group,
                   shots=clip.shots, played=played, licence=(meta.get("source") or {}).get("license"),
                   strokes=strokes_found, stroke_from="model" if model else "rule",
                   not_real=sum(1 for s in res["swings"] if s.get("real_shot") is False),
                   hit_check="model" if hit_model else "none",
                   status=f"{accepted} {what} accepted of {len(res['swings'])} swings")
        summaries.append(res)
    return summaries, records


def report(summaries: list[dict], template: dict | None, groups: dict[str, int] | None = None) -> str:
    out = ["# Pro shape curation report", "",
           f"{LABEL}. Derived skeletons only; clips stay on this computer.", ""]
    if template:
        out.append(f"Template: {template['n_swings']} {template.get('intent', 'forehand')} swings from "
                   f"{template['n_clips']} clips. "
                   f"Distinct frames per real second: {', '.join(f'{f:g}' for f in template['fps_real'])}.")
        if groups:
            out.append("By group: " + ", ".join(
                f"{g} {n}" + ("" if n >= MIN_GROUP_SWINGS else f" (below {MIN_GROUP_SWINGS}: falls back to all)")
                for g, n in groups.items()) + ". Clips with group unknown count only towards all.")
        out.append("")
        out.append("| Phase | Measurable features (n swings) | Not measurable from these clips |")
        out.append("|---|---|---|")
        for p, d in template["phases"].items():
            yes = [f"{f} ({v['n']})" for f, v in d["features"].items() if v["measurable"]]
            no = [f for f, v in d["features"].items() if not v["measurable"]]
            out.append(f"| {p} | {', '.join(yes) or 'none'} | {', '.join(no) or 'none'} |")
        out.append("")
    out += ["| Clip | Player | Group | fps file / distinct | Slowdown | Hand | Forehand / backhand / unknown | Result |",
            "|---|---|---|---|---|---|---|---|"]
    for s in summaries:
        fps = (f"{s['fps_file']:g} / {s['fps_unique']:.0f}" if "fps_file" in s else "-")
        slow = (f"{s['slowdown']:g}" + (" guessed" if s.get("slowdown_guessed") else "")) if "slowdown" in s else "-"
        st = s.get("strokes") or {}
        fbu = f"{st.get('forehand', 0)} / {st.get('backhand', 0)} / {st.get('unknown', 0)}" if st else "-"
        hand = s.get("hand", "") + (f" ({s['hand_from']})" if s.get("hand_from") not in (None, "clip list") else "")
        out.append(f"| {s['clip']} | {s.get('player', '')} | {s.get('group', '')} | {fps} | {slow} | {hand} | {fbu} | "
                   f"{s['status']} |")
    out.append("")
    deciders = {s.get("stroke_from") for s in summaries if s.get("stroke_from")}
    if deciders:
        out.append("Forehand or backhand: " + ("the classifier trained on this computer (stroke_report.md)"
                                               if deciders == {"model"} else "the side rule (no classifier trained yet)")
                   + "; a call under " + f"{(1 + strokes.MIN_CONFIDENCE) / 2:.0%} either way is unknown.")
        out.append("")
    checked = [s for s in summaries if s.get("hit_check")]
    if checked:
        if any(s["hit_check"] == "model" for s in checked):
            n_all = sum(len(s.get("swings", [])) for s in checked)
            out.append(f"Hit check (hits.py, hit_report.md): {sum(s.get('not_real', 0) for s in checked)} of {n_all} "
                       "swings do not look like a real shot. They stay in swings.json with real_shot false and the "
                       "reason, and are left out of the template and the label page.")
        else:
            out.append("Hit check: no model trained yet (python -m proshape.hits --train), so no swing is flagged.")
        out.append("")
    dup_line = dupes.report_line(summaries)
    if dup_line:
        out += [dup_line, ""]
    out += shots.report_lines(summaries)
    played: dict[str, int] = {}
    for s in summaries:
        for k, v in (s.get("played") or {}).items():
            played[k] = played.get(k, 0) + v
    score_path = OUT_DIR / "label_score.json"
    if score_path.exists():
        sc = json.loads(score_path.read_text())
        if sc.get("drive_precision") is not None:
            out.append(f"Hand-label check: of {sc['rule_called_drive']} swings the rule called a straight drive, "
                       f"you agreed on {sc['drive_precision']:.0%} "
                       + ("(trusted)." if sc.get("trusted") else f"(not trusted yet: need {sc['trust_min']:.0%} on 20 or more)."))
            out.append("")
    elif any(s.get("shots") == "mixed" for s in summaries):
        out.append("Shot labels from match play are not hand-checked yet: run python -m proshape.label --n 50, "
                   "then --score.")
        out.append("")
    if played:
        out.append("Usable forehands by the shot actually played (how we know: the clip list, or the next "
                   "ball in match play): " + ", ".join(f"{k} {v}" for k, v in sorted(played.items(), key=lambda kv: -kv[1]))
                   + ". Only straight drives go into the template.")
        out.append("")
    for s in summaries:
        if "main_view_share" in s:
            why: dict[str, int] = {}
            for w in s.get("swings", []):
                o = w.get("outcome") or {}
                if o.get("label") == "unknown":
                    key = "next hit too soon or too late" if o.get("why", "").startswith("next hit") else o.get("why", "")
                    why[key] = why.get(key, 0) + 1
            out.append(f"- {s['clip']}: main camera {s['main_view_share']:.0%} of frames, "
                       f"{s.get('replays_dropped', 0)} replays dropped; shot unknown for "
                       + (", ".join(f"{v} ({k})" for k, v in sorted(why.items(), key=lambda kv: -kv[1])) or "none"))
    for s in summaries:
        for w in s.get("swings", []):
            why = "accepted" if w.get("accepted") else "; ".join(w.get("reasons") or ["rejected"])
            shot = w.get("shot", "?") + (f", {w['intent']}" if w.get("intent") not in (None, "unknown") else "")
            out.append(f"- {w['id']} at {w['t_clip']:.2f} s: {shot}, {w['fps_real']:.0f} fps real, {why}")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(MANIFEST_PATH))
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--skip-fetch", action="store_true")
    ap.add_argument("--model", default=None, help="pose_landmarker_heavy.task path")
    ap.add_argument("--min-safe", type=int, default=MIN_SAFE)
    ap.add_argument("--player", help="also compare this swing of yours")
    ap.add_argument("--group", default="all", choices=("all", "men", "women"),
                    help="compare --player with all pros, men's pros or women's pros")
    ap.add_argument("--intent", default=DRIVE, choices=(DRIVE, "any"),
                    help="which pro swings form the template (any = every forehand, for comparison only)")
    ap.add_argument("--no-template", action="store_true",
                    help="write swings.json and report.md only (the template stays as it is)")
    ap.add_argument("--dedupe", action="store_true",
                    help="mark a follow-through found as its own swing (dupes.py; off until measured)")
    ap.add_argument("--replace-hand-checked", action="store_true",
                    help="write an automatic template even over a hand-checked one")
    a = ap.parse_args()
    clips = [c for c in load(a.manifest) if not a.ids or c.id in a.ids]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not a.skip_fetch:
        print(RISK)
        for cid, s in fetch(clips).items():
            print(f"fetch   {cid:28s} {s}")
    for clip in clips:
        video = local_file(clip, CLIP_DIR)
        if video and clip.shots == "mixed" and not court_path(clip.id).exists():
            print(f"pose    {clip.id:28s} waiting: click the court corners first "
                  f"(python -m proshape.court {clip.id})")
            continue
        if video and not raw_path(clip).exists():
            try:
                kwargs = {"model_path": a.model} if a.model else {}
                extract_clip(clip, video, **kwargs)
                print(f"pose    {clip.id:28s} saved")
            except Exception as exc:  # keep going: one bad clip must not stop the batch
                print(f"pose    {clip.id:28s} failed: {exc}")
    sens = load_sensitivity()
    from proshape.label import hand_labels
    model = strokes.load_model(strokes.model_path(OUT_DIR))
    print("strokes: " + ("classifier trained " + model["report"]["trained_at"] if model else "side rule (no classifier yet)"))
    hit_model = hits.load_model(hits.model_path(OUT_DIR))
    print("hit check: " + ("model trained " + hit_model["report"]["trained_at"] if hit_model
                           else "none (python -m proshape.hits --train)"))
    print("strokes found twice: " + ("marked (--dedupe, not measured yet)" if a.dedupe else "not checked (off)"))
    shot_model = shots.load_model(shots.model_path(OUT_DIR))
    print("shot model: " + (f"trained {shot_model['trained_at']}, {shots.mode_from_env()}" if shot_model
                            else "none (python -m proshape.shots --train)"))
    summaries, records = process(clips, sens, intent=a.intent, labels=hand_labels(OUT_DIR / "labels.csv"), model=model,
                                 hit_model=hit_model, dedupe=a.dedupe, shot_model=shot_model)
    (OUT_DIR / "swings.json").write_text(json.dumps(_clean(summaries), indent=1))
    template, groups = None, {}
    all_path = OUT_DIR / "pro_template.json"
    keep = hand_checked_on_file(all_path) and not a.replace_hand_checked
    if keep and not a.no_template:
        print("pro_template.json is hand-checked: kept as it is (--replace-hand-checked writes an automatic one)")
    if records and not a.no_template and not keep:
        template = build(records, min_safe=a.min_safe, sens=sens, intent=a.intent)
        all_path.write_text(json.dumps(_clean(template), indent=1))
        for g in ("men", "women"):
            mine = [r for r in records if r.get("group") == g]
            groups[g] = len(mine)
            path = template_path(all_path, g)
            if mine:
                path.write_text(json.dumps(_clean(build(mine, min_safe=a.min_safe, group=g, sens=sens, intent=a.intent)), indent=1))
            elif path.exists():
                path.unlink()   # stale from an earlier run
    (OUT_DIR / "report.md").write_text(report(summaries, template, groups))
    print(f"\n{len(records)} pro swings accepted ({a.intent})"
          + (", template not written" if a.no_template or keep else "")
          + ". Report: data/processed/pro_shape/report.md")
    if a.player and (template or keep):
        from proshape.compare import compare, table
        from proshape.render import draw
        from proshape.skeleton import load as load_track
        from proshape.template import choose
        track = load_track(a.player)
        chosen, note = choose(all_path, a.group)
        result = compare(track, chosen, sens, note=note)
        template = chosen
        (OUT_DIR / "compare.json").write_text(json.dumps(_clean(result), indent=1))
        draw(track, template, result, str(OUT_DIR / "compare.png"))
        print(table(result))


if __name__ == "__main__":
    main()
