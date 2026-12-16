"""Out-of-the-box demo for CurbHawk pedestrian crossing prediction."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pcp.infer import run_inference  # noqa: E402

MODEL_URL = "https://github.com/shiveshsrivastava/CurbHawk/raw/master/checkpoints/trajfusion_pie_jaad_horizon_mbv3.pt"
DET_URL = "https://github.com/shiveshsrivastava/CurbHawk/raw/master/checkpoints/yolo26n_jaad.pt"


def main() -> None:
    ap = argparse.ArgumentParser(description="Run CurbHawk crossing-prediction demo on a sample video.")
    ap.add_argument("--video", type=Path, default=ROOT / "demo" / "sample_jaad_0251.mp4")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "trajfusion_pie_jaad_horizon_mbv3.pt")
    ap.add_argument("--detector", type=Path, default=ROOT / "checkpoints" / "yolo26n_jaad.pt")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "demo_infer.mp4")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--no-f05", action="store_true", help="Use F1 threshold (0.34) instead of F0.5 (0.70)")
    args = ap.parse_args()

    for path, url in ((args.ckpt, MODEL_URL), (args.detector, DET_URL)):
        if not path.exists():
            raise SystemExit(f"Missing weight file: {path}\nDownload it from: {url}")

    run_inference(
        video=args.video,
        ckpt_path=args.ckpt,
        seconds=args.seconds,
        detector=str(args.detector),
        out_path=args.out,
        use_f05=not args.no_f05,
    )
    print(f"Demo complete! Annotated video: {args.out} | Metrics JSON: {args.out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
