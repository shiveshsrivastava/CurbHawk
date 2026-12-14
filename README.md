# Pedestrian Crossing Prediction v2 (TrajFusionNet)

Clean, lightweight rebuild inspired by **TrajFusionNet** ([arXiv:2508.19866](https://arxiv.org/abs/2508.19866)):

- **TrajPredictor + SAM (Sequence Attention Module):** Predicts future 30-frame cumulative bounding-box offsets from 16 observed frames, then encodes `[observed + predicted]` trajectories with 14-D scale-invariant & smoothed motion features, ego-motion compensated upper-frame optical flow + crowd neighbor context (`ego_context_features`), and optional PIE OBD speed.
- **VAM (Visual Attention Module, optional `--visual`):** Frozen ImageNet `ResNet18` (`conv1..layer3`) or mobile **`MobileNetV3-Small`** (`features[:9]`, `190K` params, `--vis-backbone mobilenet_v3_small`) over `96x96` pedestrian+curb ROIs fused with `6x6` spatial coverage maps of observed/predicted boxes via `LKABlock` + `AttnPool`, added via a residual gate after SAM warmup (`forward_mobile` removes `grid_sample` for clean mobile export).
- **Honest data & splits:**
  - Strict `PIE_SPLITS` (`set03` held out) and `JAAD default` splits.
  - Fixes JAAD crossers missing `crossing_point` using their first annotated `cross == "crossing"` frame.
  - Supports both `tte` (benchmark) and `horizon` (sliding-window across full tracks for live video, avoiding the PIE `last_frame - 2` endpoint shortcut).
- **Calibrated single-pass streaming inference:** `pcp.train` fits val logit temperature scaling (`cal_temp`, `cal_bias`) and saves self-contained `.pt` checkpoints (with both `thr` and `thr_f05`); `pcp.infer` runs zero-lookahead single-pass streaming (`OnlinePredictor`: YOLO11m + ByteTrack + causal box smoothing + affine background flow + online neighbor context + `TrajFusionNet` + causal EMA) at **29–33 FPS** on video files, camera indices, or RTSP streams.

## Quickstart

```bash
# Run unit & smoke tests (15 tests)
PYTHONPATH=src .venv-track/bin/python tests/test_pipeline.py

# Fast SAM-only benchmark (PIE + JAAD, TTE 30-60)
PYTHONPATH=src .venv-track/bin/python -m pcp.train --datasets pie jaad --sampling tte

# Live-video horizon SAM model (~96s train, 0.918 val AUC, 11.4-21.3px ADE)
PYTHONPATH=src .venv-track/bin/python -m pcp.train --datasets pie jaad --sampling horizon

# Live-video horizon model with frozen ResNet18 VAM (~2.4m train via feat_cache; 0.924 val AUC, 11.6-21.1px ADE)
PYTHONPATH=src .venv-track/bin/python -m pcp.train --datasets pie jaad --sampling horizon --visual

# PIE-only with real OBD speed
PYTHONPATH=src .venv-track/bin/python -m pcp.train --datasets pie --sampling horizon --speed

# Fine-tune mobile 1-class YOLO26n detector on JAAD pedestrians (~5.4 MB weights, 0.825 mAP50 test)
PYTHONPATH=src .venv-track/bin/python -m pcp.train --det --epochs 20

# Mobile MobileNetV3-Small VAM horizon model (~1.4 MB ckpt, 0.840 JAAD_beh AUC) & ONNX export
PYTHONPATH=src .venv-track/bin/python -m pcp.train --datasets pie jaad --sampling horizon --visual --vis-backbone mobilenet_v3_small
PYTHONPATH=src .venv-track/bin/python -m pcp.infer --export --ckpt checkpoints/trajfusion_pie_jaad_horizon_mbv3.pt --detector checkpoints/yolo26n_jaad.pt

# Streaming inference on video or camera (e.g. "0" / rtsp://) using mobile checkpoints (--f05 for cleaner live alerts)
PYTHONPATH=src .venv-track/bin/python -m pcp.infer data/video/set03/video_0015.mp4 \
    --ckpt checkpoints/trajfusion_pie_jaad_horizon_mbv3.pt --detector checkpoints/yolo26n_jaad.pt --start 140 --seconds 30 --f05
```
