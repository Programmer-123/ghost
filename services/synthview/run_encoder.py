"""The Mac runner: a real frozen video encoder writes the same feature contract as the STAND-IN. Owner: aryan.

    python -m synthview.run_encoder --clip PATH --model NAME [--start N] [--frames 32] [--stem NAME]
    python -m synthview.run_encoder --synthetic-train N --model NAME
    python -m synthview.run_encoder --court SESSION [--court SESSION ...] --model NAME

Written here, never run here: PyTorch and model weights are allowed only on aryan's Mac after the Thu 10 Dec
submission. torch and the model are imported inside run(), so importing synthview never imports torch. With no
torch it exits 2 with a plain message. It writes only to data/processed/frontier/synthview/features/<model>/,
through the package's write guard, and checks every output path before any work starts.

--synthetic-train N renders the first N registered training clips of seed set 0 in memory and encodes them, so
validate --real can train the heads on that encoder's own features of MOCK renders (the C2 row). --court encodes
the same 32-frame windows of the same clean drives that validate --real's C1 row reads (validate.court_windows),
so C2 compares like with like; validate refuses a feature file whose frames are not its window's.

NOT CHECKED: every model call below (the hub names, the input sizes, the token layouts) was written from memory
and has not been checked against the released code or weights. Expect to fix them on the Mac.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Any

import numpy as np

from synthview import STAND_IN
from synthview.encoder import FeatureSet, check_contract, make_meta
from synthview.io import REPO_ROOT, SynthviewInputError, check_out_path, own_folder, safe_file, write_features

MODELS: dict[str, dict[str, Any]] = {  # NOT CHECKED against the released code
    "dinov2": {"hub": ("facebookresearch/dinov2", "dinov2_vits14"), "size": (448, 252), "patch": 14},
    "vjepa2": {"hub": ("facebookresearch/vjepa2", "vjepa2_vit_large"), "size": (256, 256), "patch": 16},
    "videomae2": {"hub": None, "size": (224, 224), "patch": 16},
}


class RunnerError(ValueError):
    """The runner can't go on; the message says why in plain words."""


def features_folder(model: str, sub: str = "", root: Path = REPO_ROOT) -> Path:
    return own_folder(root) / "features" / model / sub if sub else own_folder(root) / "features" / model


def _require_torch() -> Any:
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise RunnerError("torch is not installed. The real encoder runs only on aryan's Mac after Thu 10 Dec; the "
                          "cloud build uses the STAND-IN encoder (python -m synthview.validate --synthetic)") from exc


def check_clip(path: Path | str) -> Path:
    """The resolved clip, refused when it is a symlink, leads into a trials folder, or sits under data/ anywhere
    other than a data session's phone/ folder."""
    from synthview.io import session_folder

    p = Path(path)
    if p.is_symlink():
        raise SynthviewInputError(f"refusing {p}: the clip is a symlink")
    rp = p.resolve()
    if any(part.casefold() == "trials" for part in rp.parts):
        raise SynthviewInputError(f"refusing {p}: it is inside a trials folder")
    data = (REPO_ROOT / "data").resolve()
    if rp.is_relative_to(data):
        rel = rp.relative_to(data).parts
        if len(rel) != 5 or rel[:2] != ("raw", "sessions") or rel[3] != "phone":
            raise SynthviewInputError(f"refusing {p}: under data/ only data/raw/sessions/<data session>/phone/ clips")
        rp = safe_file(session_folder(data / "raw" / "sessions", rel[2]), f"phone/{rel[4]}")
    if not rp.is_file():
        raise SynthviewInputError(f"no clip at {p}")
    return rp


def load_model(torch: Any, model: str) -> Any:
    """NOT CHECKED: the frozen encoder in eval mode. The released V-JEPA 2 hub entry returns (encoder, predictor);
    only the encoder is kept. Any failure here is a RunnerError (exit 2), never a traceback."""
    spec = MODELS[model]
    if spec["hub"] is None:
        raise RunnerError(f"{model}: no loader written yet (NOT CHECKED)")
    try:
        net = torch.hub.load(*spec["hub"])
        if isinstance(net, tuple):
            net = net[0]
        return net.eval()
    except Exception as exc:  # the model calls are NOT CHECKED, so any error is reported plainly
        raise RunnerError(f"model call failed (NOT CHECKED): loading {model}: {type(exc).__name__}: {exc}") from exc


def _encode(torch: Any, model: str, net: Any, frames: np.ndarray,
            frame_ids: list[int] | None = None) -> FeatureSet:  # pragma: no cover - needs torch
    """NOT CHECKED: one clip's frames (n, H, W, 3) uint8 BGR to the contract, patch tokens on a grid per frame."""
    import cv2

    spec = MODELS[model]
    w, h = spec["size"]
    gh, gw = h // spec["patch"], w // spec["patch"]
    try:
        rgb = np.stack([cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)[..., ::-1] for f in frames])
        x = torch.from_numpy(np.ascontiguousarray(rgb)).float().div(255.0)
        mean, std = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
        x = ((x - mean) / std).permute(0, 3, 1, 2)
        with torch.no_grad():
            if model == "dinov2":
                out = net.forward_features(x)["x_norm_patchtokens"]  # (n, gh * gw, c)
                tokens = out.reshape(len(frames), gh, gw, -1)
            else:  # vjepa2: tubelets of 2 frames; each tubelet's tokens are given to both of its frames
                out = net(x.permute(1, 0, 2, 3).unsqueeze(0))
                t = out.reshape(1, len(frames) // 2, gh, gw, -1)[0]
                tokens = t.repeat_interleave(2, dim=0)
        feats = tokens.reshape(len(frames), -1).cpu().numpy().astype(np.float16)
    except Exception as exc:  # the model calls are NOT CHECKED, so any error is reported plainly
        raise RunnerError(f"model call failed (NOT CHECKED): {model} forward: {type(exc).__name__}: {exc}") from exc
    ids = frame_ids if frame_ids is not None else list(range(len(frames)))
    meta = make_meta(model, "NOT CHECKED", "REAL ENCODER (NOT CHECKED)", ids, (gh, gw),
                     int(tokens.shape[-1]), (frames.shape[2], frames.shape[1]))
    return check_contract(FeatureSet(features=feats, meta=meta))


def run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Encode a clip with a real frozen video encoder (aryan's Mac only).")
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--clip", help="a clip to encode")
    src.add_argument("--synthetic-train", type=int, metavar="N", help="encode the first N registered MOCK clips")
    src.add_argument("--court", action="append", metavar="SESSION", help="encode C1's windows of a data session")
    ap.add_argument("--sessions-dir", default=None, help="--court: the processed sessions folder")
    ap.add_argument("--raw-dir", default=None, help="--court: the raw sessions folder")
    ap.add_argument("--start", type=int, default=0, help="--clip: first frame")
    ap.add_argument("--frames", type=int, default=32, help="--clip: number of frames")
    ap.add_argument("--stem", default=None, help="--clip: output file name (default: the clip's name)")
    args = ap.parse_args(argv)
    try:
        if MODELS[args.model]["hub"] is None:
            raise RunnerError(f"{args.model}: no loader written yet (NOT CHECKED)")
        if args.clip:
            clip = check_clip(args.clip)
            stem = args.stem or clip.stem
            folder = features_folder(args.model, "clips")
            jobs = [(stem, None)]
        elif args.court:
            from synthview import io as sio
            from synthview.validate import court_windows

            sdir = Path(args.sessions_dir) if args.sessions_dir else sio.PROCESSED_SESSIONS
            rdir = Path(args.raw_dir) if args.raw_dir else sio.RAW_SESSIONS
            windows, skipped, m = court_windows(list(args.court), sdir, rdir)
            if not windows:
                raise RunnerError(f"0 of {m} hits have a window to encode; skipped: {'; '.join(skipped[:3]) or 'none'}")
            bad = [w.hit_id for w in windows if not w.hit_id or any(c in w.hit_id for c in "/\\") or ".." in w.hit_id]
            if bad:
                raise RunnerError(f"hit ids that can't be file names: {bad[:3]}")
            folder = features_folder(args.model, "court")
            jobs = [(f"{w.session}/{w.hit_id}", w) for w in windows]
        else:
            from synthview.settings import seeds

            n = int(args.synthetic_train)
            if not 1 <= n <= 1000:
                raise RunnerError("--synthetic-train takes 1 to 1000")
            folder = features_folder(args.model, "synthetic")
            jobs = [(str(s), int(s)) for s in seeds(0).groups["train"][:n]]
        for stem, _ in jobs:  # every output path is checked before any work
            check_out_path(folder / f"{stem}.npy")
            check_out_path(folder / f"{stem}.json")
        torch = _require_torch()
        net = load_model(torch, args.model)
        if args.court:  # pragma: no cover - needs torch
            from synthview.validate import court_frames

            for k, frames in court_frames(windows):  # one in-order pass per clip, never a seek
                w = windows[k]
                write_features(folder / w.session, w.hit_id, _encode(torch, args.model, net, frames, w.frames))
                print(f"wrote {folder / w.session / w.hit_id}.npy and .json (NOT CHECKED model calls)")
        for stem, job in ([] if args.court else jobs):  # pragma: no cover - needs torch
            frame_ids = None
            if job is None:
                from synthview.io import read_window

                frames = read_window(clip, args.start, args.frames)
                frame_ids = list(range(args.start, args.start + len(frames)))
            else:
                from synthview.render import render_clip
                from synthview.settings import TRAIN

                frames = render_clip(job, TRAIN).frames
            write_features(folder, stem, _encode(torch, args.model, net, frames, frame_ids))
            print(f"wrote {folder / stem}.npy and .json (not {STAND_IN}; NOT CHECKED model calls)")
    except (RunnerError, SynthviewInputError) as exc:
        print(f"run_encoder: {exc}", file=sys.stderr)
        return 2
    return 0


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()
