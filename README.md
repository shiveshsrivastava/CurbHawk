# Pedestrian Crossing Prediction v2 (TrajFusionNet)

Clean, lightweight rebuild inspired by **TrajFusionNet** ([arXiv:2508.19866](https://arxiv.org/abs/2508.19866)):

- **TrajPredictor + SAM (Sequence Attention Module):** Predicts future 30-frame cumulative bounding-box offsets from 16 observed frames, then encodes `[observed + predicted]` trajectories with 14-D scale-invariant & smoothed motion features, ego-motion compensated upper-frame optical flow + crowd neighbor context (`ego_context_features`), and optional PIE OBD speed.
- **VAM (Visual Attention Module, optional `--visual`):** Frozen ImageNet `ResNet18` (`conv1..layer3`) over `96x96` GPU-cropped local pedestrian+curb ROIs fused with exact `6x6` spatial coverage maps of observed/predicted boxes via `LKABlock` + `AttnPool`, added via a zero-initialized residual gate after a 5-epoch SAM warmup.
- **Honest data & splits:**
  - Strict `PIE_SPLITS` (`set03` held out) and `JAAD default` splits.
  - Fixes JAAD crossers missing `crossing_point` using their first annotated `cross == "crossing"` frame.
  - Supports both `tte` (benchmark) and `horizon` (sliding-window across full tracks for live video, avoiding the PIE `last_frame - 2` endpoint shortcut).
- **Calibrated checkpointed inference:** `pcp.train` fits val logit temperature scaling (`cal_temp`, `cal_bias`) and saves self-contained `.pt` checkpoints (with both `thr` and `thr_f05`); `pcp.infer` runs YOLO11m + ByteTrack + per-frame background flow + causal probability EMA (`--ema 0.35`) and `--f05` / `--thr` thresholding.

## Quickstart

```bash
# Run unit & smoke tests (11 tests)
PYTHONPATH=src .venv-track/bin/python tests/test_pipeline.py

# Fast SAM-only benchmark (PIE + JAAD, TTE 30-60)
PYTHONPATH=src .venv-track/bin/python -m pcp.train --datasets pie jaad --sampling tte

# Live-video horizon SAM model (~94s train, 0.919 val AUC, 0.906 test_pie AUC)
PYTHONPATH=src .venv-track/bin/python -m pcp.train --datasets pie jaad --sampling horizon

# Live-video horizon model with frozen ResNet18 VAM (~1.6m warm train via feat_cache; 0.925 val AUC, 0.904 test_pie, 0.928 test_jaad)
PYTHONPATH=src .venv-track/bin/python -m pcp.train --datasets pie jaad --sampling horizon --visual

# PIE-only with real OBD speed
PYTHONPATH=src .venv-track/bin/python -m pcp.train --datasets pie --sampling horizon --speed

# Inference on video using saved checkpoint (--f05 for cleaner live alerts)
PYTHONPATH=src .venv-track/bin/python -m pcp.infer data/video/set03/video_0015.mp4 \
    --ckpt checkpoints/trajfusion_pie_jaad_horizon.pt --start 140 --seconds 30 --f05
```
