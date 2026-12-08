"""The Mac runner: run a body mesh model on a data session's hits and write the contract files. Owner: aryan.

    python -m bodymesh.run_model --session 2026-12-05-data1 --model sam3d_body [--every 8] [--out-dir DIR]

Written here, never run here: PyTorch is allowed only on aryan's Mac, after the Thu 10 Dec submission. torch and
the model's own package are imported inside run(), never at the top of a module, so `import bodymesh` (and
`import bodymesh.run_model`) never imports them. Without torch it exits 2 with a plain message. It writes only
to data/processed/frontier/bodymesh/outputs/<session>/ (git-ignored) or --out-dir, one new file per hit, and
never overwrites. Model weights and body-model files stay where the model's own install puts them; nothing here
downloads them, and none of them, nor any output, is ever committed.

What each model gives and how it becomes the contract (contract.py): SAM 3D Body, named 3D keypoints per frame
in the camera frame and the camera it assumed (from_named_keypoints); GVHMR, SMPL-X or SMPL parameters, turned
into joints by the body model (from_smpl_joints). The model calls in _infer are NOT CHECKED against the released
code (it was never run here): SAM 3D Body follows its README's entry point (notebook.utils.setup_sam_3d_body, then
estimator.process_one_image), run with the Hugging Face hub offline so that only checkpoints aryan downloaded
himself are used; GVHMR's call is a placeholder. Check both against each model's README on the Mac first. When
the model answers in another shape the runner stops with exit 2. No swing file carries a focal length today, so
the runner ASSUMES the repo's own guess, 1400 px at 1920 px wide (pipeline/process.py), and the contract says so
(intrinsics_source). Exit codes: 0 written, 2 cannot run (no torch, no model package, a bad session, a path it
must not write, a model answer in an unexpected shape).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from bodymesh.core import MODELS, PREDICTED, REPORT_ONLY_LINE, BodymeshError, Intrinsics

MODEL_PACKAGES = {"sam3d_body": "sam_3d_body", "gvhmr": "hmr4d"}  # NOT CHECKED: the import names on the Mac
SAM3D_HUB_ID = "facebook/sam-3d-body-dinov3"  # the README's checkpoint name; used offline, from the local cache only
FOCAL_PX_AT_1920 = 1400.0  # the repo's own focal guess for a 1920 px wide phone frame (pipeline/process.py), ASSUMED


class RunnerUnavailable(BodymeshError):
    """The runner can't run here: no torch, or no model package."""


def _require(module: str, why: str) -> Any:
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as err:
        raise RunnerUnavailable(f"{module} is not installed ({err}). {why}") from err


def plan(session: str, sessions_dir: Path | None, out_dir: Path | None, every: int) -> list[tuple[str, Path, Path]]:
    """(hit_id, swing file, the output file to create) for every hit of the session, checked before any work."""
    from bodymesh import io

    if every < 1:
        raise BodymeshError("--every must be 1 or more")
    out = io.outputs_folder(session, out_dir)
    jobs = []
    for hit_id, swing, _ in io.session_clips(session, sessions_dir, out_dir):
        target = out / f"{hit_id}.json"
        io.check_out_path(target)
        jobs.append((hit_id, swing, target))
    if not jobs:
        raise BodymeshError(f"session {session} has no swing files (swings/<hit_id>.json): run measure.build first")
    return jobs


def _infer(model: str, frames: list[np.ndarray], intrinsics: Intrinsics) -> tuple[np.ndarray, np.ndarray]:
    """The model on some video frames: ((F, N_JOINTS, 3) camera-frame joints, (F, N_JOINTS) confidence).
    NOT CHECKED against the released code; written from the contract. Runs only on the Mac."""
    from bodymesh.contract import from_named_keypoints, from_smpl_joints

    torch = _require("torch", "Install PyTorch on the Mac (allowed after the Thu 10 Dec submission).")
    pkg = _require(MODEL_PACKAGES[model], f"Install {model} on the Mac from its official repository.")
    with torch.no_grad():
        if model == "sam3d_body":
            os.environ["HF_HUB_OFFLINE"] = "1"  # never download: only checkpoints already in the local cache
            setup = getattr(_require("notebook.utils", "Run from the SAM 3D Body repository folder (README)."),
                            "setup_sam_3d_body")  # the README's entry point, NOT CHECKED
            estimator = setup(hf_repo_id=SAM3D_HUB_ID)  # NOT CHECKED
            names, kps, scores = [], [], []
            for img in frames:
                res = estimator.process_one_image(img, cam_int=intrinsics.as_dict())  # NOT CHECKED: cam_int
                res = res[0] if isinstance(res, list) else res  # NOT CHECKED: one result per person
                names = list(res["keypoint_names"])
                kps.append(np.asarray(res["pred_keypoints_3d"], float))
                scores.append(np.asarray(res.get("keypoint_scores", np.ones(len(names))), float))
            return from_named_keypoints(names, np.stack(kps), np.stack(scores))
        runner = pkg.build_demo_runner()  # NOT CHECKED
        res = runner.run(frames, intrinsics.as_dict())  # NOT CHECKED: SMPL-X joints in the camera frame
        joints = from_smpl_joints(np.asarray(res["joints_incam"], float), res.get("extra_points"))
        return joints, np.ones(joints.shape[:2])


def infer_checked(model: str, frames: list[np.ndarray], intrinsics: Intrinsics) -> tuple[np.ndarray, np.ndarray]:
    """_infer, with an answer in an unexpected shape (the calls are NOT CHECKED) turned into a plain BodymeshError,
    so the runner exits 2 with a message instead of a traceback."""
    try:
        return _infer(model, frames, intrinsics)
    except (AttributeError, KeyError, TypeError, IndexError) as err:
        raise BodymeshError(f"{model} did not answer as the runner expects ({type(err).__name__}: {err}). The model "
                            "calls in run_model._infer are NOT CHECKED: fix them against the model's README") from err


def run(session: str, model: str, sessions_dir: Path | None = None, out_dir: Path | None = None,
        every: int = 8) -> list[Path]:
    """Run the model on every `every`-th full-rate frame of each hit and write one contract file per hit."""
    if model not in MODELS:
        raise BodymeshError(f"--model must be one of {', '.join(MODELS)}, not {model!r}")
    jobs = plan(session, sessions_dir, out_dir, every)  # every path checked before any work starts
    _require("torch", "PyTorch runs only on aryan's Mac, after the Thu 10 Dec submission.")
    _require(MODEL_PACKAGES[model], f"Install {model} on the Mac from its official repository.")
    import cv2

    from bodymesh import io
    from bodymesh.contract import MeshOutput, to_json

    written = []
    for hit_id, swing_path, target in jobs:
        swing, _ = io.read_swing(swing_path)
        meta = swing.swing.get("metadata") or {}
        clip = meta.get("clip") or swing.swing.get("clip")
        if not clip:
            raise BodymeshError(f"{swing_path}: the swing file names no clip")
        frames_meta = swing.swing["frames"]
        lo, hi = swing.full_rate or (0, len(frames_meta) - 1)
        pick = list(range(lo, hi + 1, every))
        cap = cv2.VideoCapture(str(clip))
        images, times, clip_frames = [], [], []
        for i in pick:
            n = int(frames_meta[i].get("clipFrame", -1))
            cap.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, img = cap.read()
            if ok:
                images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                times.append(float(swing.times[i]))
                clip_frames.append(n)
        cap.release()
        if len(images) < 2:
            raise BodymeshError(f"{clip}: fewer than 2 frames could be read for hit {hit_id}")
        h, w = images[0].shape[:2]
        given = meta.get("focal_px")
        focal = float(given) if given is not None else FOCAL_PX_AT_1920 * w / 1920.0
        K = Intrinsics(fx=focal, fy=focal, cx=w / 2.0, cy=h / 2.0, width=w, height=h)
        joints, conf = infer_checked(model, images, K)
        out = MeshOutput(session=session, hit_id=hit_id, model=model, model_version="", label=PREDICTED,
                         intrinsics=K, times=np.array(times), clip_frames=np.array(clip_frames), joints=joints,
                         confidence=conf, intrinsics_source="given" if given is not None else "ASSUMED")
        written.append(io.write_json_new(target, {**to_json(out)}))
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bodymesh.run_model", description="Run a body mesh model (Mac only).")
    ap.add_argument("--session", required=True, help="a data session, for example 2026-12-05-data1")
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--every", type=int, default=8, help="run on every Nth full-rate frame (default 8)")
    ap.add_argument("--sessions-dir", type=Path)
    ap.add_argument("--out-dir", type=Path, help="default data/processed/frontier/bodymesh/outputs")
    args = ap.parse_args(argv)
    try:
        written = run(args.session, args.model, args.sessions_dir, args.out_dir, args.every)
    except RunnerUnavailable as exc:
        print(f"Can't run the body mesh model here: {exc}\nNothing was written. {REPORT_ONLY_LINE}", file=sys.stderr)
        return 2
    except BodymeshError as exc:
        print(f"Can't run: {exc}\nNothing more was written. {REPORT_ONLY_LINE}", file=sys.stderr)
        return 2
    where = written[0].parent if written else "-"
    print(f"wrote {len(written)} model output files (PREDICTED, report only) to {where}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
