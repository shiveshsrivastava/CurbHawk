"""Out-of-the-box demo for CurbHawk pedestrian crossing prediction.

Runs detection, tracking and crossing prediction on every sample clip in demo/
(sample_jaad_0251.mp4: straight road, sample_jaad_0223.mp4: ego vehicle turning)
and writes, per clip, an annotated video and a metrics JSON to results/.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from infer import run_inference  # noqa: E402

# Pre-trained weights are committed in checkpoints/ and downloadable from GitHub (SHA-256 checked).
GH_RAW = "https://github.com/shiveshsrivastava/CurbHawk/raw/master/checkpoints"
WEIGHTS_SHA256 = {
    "trajfusion_pie_jaad_horizon_mbv3.pt": "db27c2471ee7d016f100be3481d4fa78367a8abc562be1e56da01b9e0bd76f6d",
    "yolo26n_jaad.pt": "f1ce6a34ac604c117039b35458188810df423be6cdef48db98038cb71b4a65d1",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_weights(path: Path) -> None:
    """Download a missing pre-trained checkpoint from GitHub and verify its SHA-256."""
    if path.exists():
        return
    if path.name not in WEIGHTS_SHA256:
        raise SystemExit(f"Missing weight file: {path}")
    url = f"{GH_RAW}/{path.name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    try:
        print(f"Downloading {path.name} from {url} ...")
        urllib.request.urlretrieve(url, tmp)
        if _sha256(tmp) != WEIGHTS_SHA256[path.name]:
            raise OSError("checksum mismatch")
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"Could not download {path.name} ({e}). Get it manually from {url} and place it at {path}")
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run CurbHawk crossing-prediction demo on the sample videos.")
    ap.add_argument("--video", type=Path, nargs="+", default=sorted((ROOT / "demo").glob("*.mp4")),
                    help="One or more input videos (default: every .mp4 in demo/)")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "trajfusion_pie_jaad_horizon_mbv3.pt")
    ap.add_argument("--detector", type=Path, default=ROOT / "checkpoints" / "yolo26n_jaad.pt")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results",
                    help="Output folder; writes <video>_pred.mp4 and <video>_pred.json per clip")
    ap.add_argument("--seconds", type=float, default=30.0, help="Max seconds processed per clip")
    ap.add_argument("--no-f05", action="store_true", help="Use F1 threshold (0.34) instead of F0.5 (0.70)")
    args = ap.parse_args()

    for path in (args.ckpt, args.detector):
        ensure_weights(path)
    if not args.video:
        raise SystemExit("No input videos found in demo/. Pass one with --video path/to/clip.mp4")

    summary = []
    for i, video in enumerate(args.video, 1):
        out = args.out_dir / f"{video.stem}_pred.mp4"
        print(f"[{i}/{len(args.video)}] {video.name}")
        stats = run_inference(
            video=video,
            ckpt_path=args.ckpt,
            seconds=args.seconds,
            detector=str(args.detector),
            out_path=out,
            use_f05=not args.no_f05,
        )
        summary.append((video.name, stats, out))

    print("\nDemo complete!")
    for name, s, out in summary:
        print(f"  {name}: {s['frames']} frames, {s['tracks']} tracks, "
              f"{100 * (s['share_above_threshold'] or 0):.1f}% CROSS predictions, {s['streaming_fps']} FPS "
              f"-> {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out} (+ .json)")


if __name__ == "__main__":
    main()
