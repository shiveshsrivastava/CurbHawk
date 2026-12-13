# Project Handoff — Pedestrian Crossing Prediction v2

This workspace (`/home/modernmariner/Projects/pedestrian-crossing-prediction-v2`) is a clean, minimal rebuild inspired by **TrajFusionNet** ([arXiv:2508.19866](https://arxiv.org/pdf/2508.19866)), created so you can continue cleanly without any of the flawed code, derived `.npz` caches, or misleading results from `/home/modernmariner/Projects/pedestrian-crossing-prediction`.

---

## 1. Why the Original Project Was Scrapped

An audit of the original repository (`pedestrian-crossing-prediction`) uncovered several critical flaws:
1. **PIE endpoint shortcut:** In the raw PIE XMLs, `crossing=0` ($n=855$) and `crossing=-1` ($n=468$) both have `last_frame - crossing_point` median = **2 frames** (`p10=2, p90=2`), whereas `crossing=1` ($n=519$) has median **237 frames**. Sampling 30–60 frames before `crossing_point` meant non-crossers were almost exclusively seen right before exiting the camera frame, inflating PIE `gru_box` AUC to `0.954` while failing on JAAD (`0.490` AUC) and flagging **50.1%** of NYC sidewalk pedestrian frames (`70.7%` with pose) in external video tests.
2. **JAAD missing `crossing_point`:** 167 of 495 JAAD behaviour crossers have `crossing_point = -1`; the old loader fell back to `last_frame`, sampling positive intent windows at track end instead of crossing onset. All 167 have annotated `cross == "crossing"` frames.
3. **Session leakage in `joint_split`:** Randomly splitting PIE's 53 clips leaked clips from the same 6 continuous driving sessions (`set01`–`set06`) between train and test.
4. **Fake speed mixing:** Mixing real PIE OBD km/h with synthetic `JAAD_ACTION_KMH` (`0, 10, 15, 30`, with missing values turned into `0.0`) corrupted the speed stream.
5. **Over-engineered / broken pipelines:** Slow multi-hour offline extraction (`VGG19`, `VGG16`, `SegFormer`, `MaskFormer`, `RTMPose`, `MediaPipe`) hurt generalization compared to simpler baselines; `scripts/pose_fusion.py` had a syntax error; inference scripts retrained models from scratch every run instead of loading checkpoints.

---

## 2. What Was Built Here (`pedestrian-crossing-prediction-v2`)

### Directory Layout & Symlinks
Large raw assets are symlinked from the original project (no disk duplication, and none of the old `pose*`/`context*`/`crop*`/`vistas*`/`results/` artifacts were copied):
- `data/raw` → `../pedestrian-crossing-prediction/data/raw`
- `data/video` → `../pedestrian-crossing-prediction/data/video`
- `yolo11m.pt` → `../pedestrian-crossing-prediction/yolo11m.pt`
- `.venv-track` → `../pedestrian-crossing-prediction/.venv-track`

### Clean 5-Module Codebase (`src/pcp/`)
1. **`src/pcp/dataset.py`**
   - Parses raw PIE and JAAD XMLs directly (`load_pie`, `load_jaad`, cached to `data/cache/*_tracks_v2.pkl`).
   - Enforces strict `PIE_SPLITS` (`set03` test) and `JAAD default` splits (`split_ids/default/`).
   - Fixes the 167 JAAD crossers missing `crossing_point` by falling back to their first `cross_now == 1` frame.
   - Provides two explicit sampling modes in `build_samples()`:
     - `"tte"`: Standard academic benchmark (`obs_len=16`, `tte=30..60`, `stride=6`).
     - `"horizon"`: Sliding-window across full contiguous tracks for live dashcam video—positives are frames currently crossing or starting within `horizon=60` frames (with a `horizon + 15` buffer), and negatives are sampled across the *entire* non-crossing track.
   - `ensure_frame_cache()` decodes only the unique `end_frame` images needed for `--visual` (resized to `180x320` JPEGs in `data/frame_cache/`), avoiding full-video frame dumps.

2. **`src/pcp/features.py`**
   - `normalize_boxes()` (resolution-independent `[0, 1]` coordinates) and `boxes_to_motion(..., rich=True)` (8-D base `[cx, cy, w, h, dcx, dcy, dw, dh]` plus 6 scale-invariant/smoothed channels: `w/h`, `dcx/h`, `dcy/h`, `dh/h`, and 4-frame smoothed `Δcx/h`, `Δcy/h`; preserves `rich=False` compatibility).

3. **`src/pcp/model.py` (TrajFusionNet-inspired)**
   - **`TrajPredictor`**: Lightweight 1-layer Transformer encoder + MLP head that predicts `pred_len=30` future box offsets from `obs_len=16` observed boxes (+ optional speed).
   - **`SequenceAttentionModule` (SAM)**: 2-layer Transformer encoder over `[observed + predicted]` trajectory sequence with positional & observed/predicted segment embeddings + attention pooling.
   - **`VisualAttentionModule` (VAM, enabled via `--visual`)**: Compact Visual Attention Network (`LKABlock` with `GroupNorm` + `Dropout2d`) over `64x64` GPU-cropped local pedestrian+curb ROIs (`crop_ped_context`) overlaid with observed (green) and predicted (red) boxes, fused via a zero-initialized residual gate (`z_sam + tanh(vis_gate) * z_vam`).
   - **`TrajFusionNet`**: Fuses SAM (and gated VAM when enabled) into a crossing logit + predicted future boxes.

4. **`src/pcp/train.py`**
   - Unified AMP-accelerated training & evaluation loop (`BCEWithLogitsLoss` + `5.0 * SmoothL1` trajectory loss, `CosineAnnealingLR`, random horizontal flip `_random_hflip` on boxes & images, `num_workers=0` and `uint8` image batches to stay low-RAM on 14 GiB hosts).
   - Blocks `--speed` when `jaad` is included so real/fake speeds are never mixed; tunes both `thr` (`--fbeta`, default `1.0`) and `thr_f05` (`beta=0.5`) on `val`.
   - Saves self-contained checkpoints (`checkpoints/<name>.pt` with `state_dict`, `cfg`, `speed_mean`, `speed_std`, `thr`, `thr_f05`) and JSON metrics (`results/<name>.json`).

5. **`src/pcp/infer.py`**
   - Loads a saved `.pt` checkpoint (never retrains at runtime), runs `YOLO11 + ByteTrack` on any video, smooths boxes (`k=5`), runs batched `TrajFusionNet` inference (`uint8` batching on GPU for `--visual`), applies causal per-track probability EMA (`--ema 0.35`) and `--f05` / `--thr` thresholding, and outputs an H.264 `.mp4` + `.json` summary.

6. **`tests/test_pipeline.py`**
   - 10 unit and smoke tests covering `tte` vs `horizon` sampling, frame gaps, 8-D/14-D motion features, SAM + local-crop VAM forward/backward shapes, `_random_hflip`, `_smooth_probs`, `_resolve_threshold`, and `train_model` -> checkpoint save/load roundtrip.

---

## 3. Current Verification Status

- **Unit & smoke tests (`tests/test_pipeline.py`):** 10/10 passing (`PYTHONPATH=src .venv-track/bin/python tests/test_pipeline.py`).
- **Frame cache (`data/frame_cache/`):** Unique `end_frame` JPEGs (`180x320`) extracted for all PIE + JAAD splits (~1.2–1.5 GB), reused in `<0.5s` on subsequent `--visual` runs.
- **Trained Checkpoints & Benchmarks (`results/*.json`):**
  - **TTE SAM-only (`trajfusion_pie_jaad_tte`, 8-D baseline):**
    - `val_auc = 0.859`, `thr = 0.34`, `val_ade = 45.3 px`
    - `test_pie`: `AUC = 0.934`, `F1 = 0.785`, `P = 0.750`, `R = 0.823`, `ADE = 48.9 px`
    - `test_jaad`: `AUC = 0.820`, `F1 = 0.361`, `P = 0.254`, `R = 0.624`, `ADE = 47.1 px`
    - `test_jaad_beh`: `AUC = 0.690`, `F1 = 0.611`, `P = 0.599`, `R = 0.624`, `ADE = 51.9 px`
  - **Horizon SAM-only (`trajfusion_pie_jaad_horizon`, upgraded 14-D + hflip + cosine LR, 79.5s):**
    - `val_auc = 0.921`, `thr = 0.40`, `thr_f05 = 0.64`, `val_ade = 82.0 px`
    - `test_pie`: `AUC = 0.884`, `F1 = 0.778`, `P = 0.784`, `R = 0.771`, `Acc = 0.801`, `ADE = 76.0 px`
    - `test_jaad`: `AUC = 0.925`, `F1 = 0.844`, `P = 0.788`, `R = 0.908`, `Acc = 0.834`, `ADE = 95.3 px`
    - `test_jaad_beh`: `AUC = 0.816`, `F1 = 0.904`, `P = 0.901`, `R = 0.908`, `Acc = 0.835`, `ADE = 99.1 px`
  - **Horizon SAM+VAM (`trajfusion_pie_jaad_horizon_vis`, 64x64 local-crop + gated residual, 425.4s):**
    - `val_auc = 0.908`, `thr = 0.34`, `thr_f05 = 0.64`, `val_ade = 100.5 px`
    - `test_pie`: `AUC = 0.872`, `F1 = 0.769`, `P = 0.756`, `R = 0.783`, `ADE = 98.6 px`
    - `test_jaad`: `AUC = 0.904`, `F1 = 0.809`, `P = 0.732`, `R = 0.905`, `ADE = 107.5 px`
    - `test_jaad_beh`: `AUC = 0.771`, `F1 = 0.897`, `P = 0.889`, `R = 0.905`, `ADE = 118.2 px`
  - **PIE-only Horizon (`--datasets pie`, pre-14D): no speed vs `--speed` (OBD):**
    - Without speed (`trajfusion_pie_horizon`): `test_pie AUC = 0.891`, `F1 = 0.786` (`test_jaad AUC = 0.869`)
    - With OBD speed (`trajfusion_pie_horizon_spd`): `test_pie AUC = 0.904`, `F1 = 0.800` (`test_jaad AUC = 0.857`)
- **Video Inference (`pcp.infer` with `trajfusion_pie_jaad_horizon.pt --ema 0.35 --thr 0.64`):**
  - External NYC sidewalk (`nyc_downtown_1080p.webm`, 30s): **`10.6%`** flagged (down from `26.4%` baseline v2 and `50.1% / 70.7%` in v1)
  - PIE held-out (`set03/video_0015.mp4`, 30s): **`24.6%`** flagged (down from `80.1%` at `thr=0.32`)
  - JAAD straight (`jaad/video_0251.mp4`, 7s): **`14.1%`** flagged (down from `40.1%`)
  - JAAD ego-turning (`jaad/video_0223.mp4`, 14s): **`27.3%`** flagged (down from `94.5%`)

---

## 4. Known Tradeoffs & Next Directions

1. **Restore smooth predicted trajectories (`ADE` `76–99px` → `~35px`):** `14-D` + `CosineAnnealingLR` improved crossing AUC (`0.925` JAAD / `0.816` JAAD_beh) while doubling `ADE`; test constant `lr=1e-3` or cumulative offset prediction (`cumsum`) in `TrajPredictor`.
2. **Higher-res / pretrained VAM:** `crop_ped_context` currently crops from `180x320` JPEGs where distant pedestrians are only ~7px tall; cropping at higher resolution or using frozen pretrained features (e.g., `MobileNetV3`/`ResNet18`) could make VAM beat SAM-only.
3. **Training-time camera-flow compensation:** Computing background optical flow `(bg_dx, bg_dy)` during preprocessing and training `SAM` on `(dcx - bg_dx)` would address ego-turn false positives at the source (inference-only flow subtraction mismatched training distribution).
