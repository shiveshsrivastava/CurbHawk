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
   - `load_bg_flow()` computes & caches per-frame upper-frame 3-DOF similarity optical flow `(tx, ty, bg_scale)` via `cv2.estimateAffinePartial2D` (`RANSAC`) for all unique pedestrian frames (`data/cache/bg_flow_v3.pkl`), and `_track_neighbor_features()` computes 3-D crowd density, nearest-neighbor distance, and group lateral velocity (`obs_nbr`).

2. **`src/pcp/features.py`**
   - `normalize_boxes()`, `boxes_to_motion(..., rich=True)` (14-D scale-invariant & smoothed trajectory features), and `ego_context_features()` (10-D affine looming-compensated flow subtracting `(tx + bg_scale*(cx-0.5), ty + bg_scale*(cy-0.5), bg_scale*h)`, 4-frame smoothed `ec_dx4`, raw `(tx, ty, bg_scale)`, and crowd neighbor features).

3. **`src/pcp/model.py` (TrajFusionNet-inspired)**
   - **`TrajPredictor`**: Lightweight 1-layer Transformer encoder + MLP head (`poly_traj=True`) anchored to a 6-frame smoothed constant-velocity extrapolation plus a 2-term `[t, t^2]` quadratic residual (`8` coeffs instead of `120` unconstrained offsets, preventing S-bends/hooks); preserves `poly_traj=False` compatibility.
   - **`SequenceAttentionModule` (SAM)**: 2-layer Transformer encoder over `[observed + predicted]` trajectory sequence with positional & observed/predicted segment embeddings + attention pooling.
   - **`VisualAttentionModule` (VAM, enabled via `--visual`)**: Frozen ImageNet `ResNet18` (`conv1..layer3`, always `.eval()`) over `96x96` GPU-cropped local pedestrian+curb ROIs (`crop_ped_context`) concatenated with `6x6` spatial coverage maps (`traj_heatmaps`) of observed and predicted boxes, fused via `LKABlock` + `AttnPool` and added via a zero-initialized residual gate (`z_sam + tanh(vis_gate) * z_vam`).
   - **`TrajFusionNet`**: Fuses SAM (and gated VAM when enabled, passing `pred_boxes_norm.detach()` to both SAM and VAM so classification loss never warps trajectories) into a crossing logit + predicted future boxes; `VisualAttentionModule` supports both raw `imgs` (`infer.py`) and precomputed `vis_feats` (`train.py`).

4. **`src/pcp/train.py`**
   - Unified AMP-accelerated training & evaluation loop (`BCEWithLogitsLoss` + `5.0 * SmoothL1` trajectory loss + `2.0` acceleration smoothness regularization, random horizontal flip `_random_hflip` including signed flow/neighbor channels, feature jitter for `--visual`, `num_workers=0` to stay low-RAM on 14 GiB hosts).
   - `ensure_vis_feat_cache()` precomputes frozen `ResNet18` `(256, 6, 6)` `fp16` ROI features once per split into `data/feat_cache/*.f16` memmap files, cutting `--visual` training from `656.7s` (~11 min) to `172.0s` cold / `~99s` warm.
   - Fits bounded logit temperature scaling (`_calibrate_logits` -> `cal_temp`, `cal_bias`) on `val` before tuning `thr` (`--fbeta`, default `1.0`) and `thr_f05`.
   - For `--visual`, trains with an 8-epoch SAM-only warmup (`skip_vam=True`) and separate VAM regularization (`lr * 0.3`, `weight_decay=1e-2`, `Dropout(0.4)`).
   - Blocks `--speed` when `jaad` is included so real/fake speeds are never mixed, and saves self-contained checkpoints (`state_dict`, `cfg`, `speed_mean`, `speed_std`, `thr`, `thr_f05`, `cal_temp`, `cal_bias`).

5. **`src/pcp/infer.py`**
   - Implements `OnlinePredictor` for single-pass, zero-lookahead streaming over video files, camera indices, or RTSP URLs: runs `frame_bg_flow`, YOLO+ByteTrack (`yolo11m.pt` or fine-tuned `checkpoints/yolo26n_jaad.pt`), causal box smoothing (`k=5`), causal per-frame neighbor context (`_frame_neighbors`), `TrajFusionNet` inference, `cal_temp`/`cal_bias`, causal EMA (`--ema 0.35`), and rendering in one pass per frame, logging `streaming_fps` and per-stage latency in the output `.json`.

6. **`src/pcp/train_det.py`**
   - Builds a strided 1-class (`person`) JAAD detection dataset (`data/det_jaad`, excluding `people` crowd frames since PIE omits ~41% of sidewalk pedestrians) and fine-tunes `yolo26n.pt` (`2.39M` params, `5.4 MB` stripped, `5.4 GFLOPs`) into `checkpoints/yolo26n_jaad.pt`, comparing precision/recall/mAP against stock `yolo26n.pt`.

7. **`src/pcp/export_mobile.py`**
   - Exports calibrated `TrajFusionNet` (`forward_mobile` with pre-cropped `96x96` ROIs, zero `grid_sample`) and `yolo26n_jaad` to self-contained ONNX (`export/mobile/`), verifying `< 1e-4` PyTorch vs ONNX Runtime parity and CPU latency.

8. **`tests/test_pipeline.py`**
   - 15 unit and smoke tests covering `tte` vs `horizon` sampling, frame gaps, 8-D/14-D/10-D features, SAM + ResNet18/MobileNetV3-Small VAM + `forward_mobile` parity, `_calibrate_logits`, `_random_hflip`, `_smooth_probs`, `_resolve_threshold`, causal `_smooth_boxes`, `_frame_neighbors` parity, `_boxes_to_yolo_lines`, `export_trajfusion_onnx`, and `train_model` roundtrip.

---

## 3. Current Verification Status

- **Unit & smoke tests (`tests/test_pipeline.py`):** 15/15 passing (`PYTHONPATH=src .venv-track/bin/python tests/test_pipeline.py`).
- **Caches:** `data/frame_cache/` (`end_frame` JPEGs), `data/feat_cache/` (memmapped `fp16` `ResNet18` `(256, 6, 6)` ROI features), and `data/cache/bg_flow_v3.pkl` (370 clips upper-frame `(tx, ty, bg_scale)` flow) built and reused automatically.
- **Trained Checkpoints & Benchmarks (`results/*.json`):**
  - **TTE SAM-only (`trajfusion_pie_jaad_tte`, 8-D baseline):**
    - `val_auc = 0.859`, `thr = 0.34`, `val_ade = 45.3 px`
    - `test_pie`: `AUC = 0.934`, `F1 = 0.785`, `P = 0.750`, `R = 0.823`, `ADE = 48.9 px`
    - `test_jaad`: `AUC = 0.820`, `F1 = 0.361`, `P = 0.254`, `R = 0.624`, `ADE = 47.1 px`
    - `test_jaad_beh`: `AUC = 0.690`, `F1 = 0.611`, `P = 0.599`, `R = 0.624`, `ADE = 51.9 px`
  - **Horizon SAM-only (`trajfusion_pie_jaad_horizon`, 14-D + poly_traj + 10-D affine looming flow + neighbor context + hflip + calibration, 95.5s):**
    - `val_auc = 0.918`, `thr = 0.42`, `thr_f05 = 0.66`, `val_ade = 13.2 px`
    - `test_pie`: `AUC = 0.893`, `F1 = 0.784`, `P = 0.786`, `R = 0.781`, `Acc = 0.805`, `ADE = 11.4 px`
    - `test_jaad`: `AUC = 0.926`, `F1 = 0.839`, `P = 0.782`, `R = 0.906`, `Acc = 0.829`, `ADE = 17.1 px`
    - `test_jaad_beh`: `AUC = 0.816`, `F1 = 0.903`, `P = 0.900`, `R = 0.906`, `Acc = 0.832`, `ADE = 21.3 px`
  - **Horizon SAM+VAM (`trajfusion_pie_jaad_horizon_vis`, memmapped ResNet18 + poly_traj + 8-ep SAM warmup + 10-D affine looming flow + neighbor context + calibration, 142.6s):**
    - `val_auc = 0.924`, `thr = 0.36`, `thr_f05 = 0.72`, `val_ade = 13.4 px`
    - `test_pie`: `AUC = 0.910`, `F1 = 0.809`, `P = 0.779`, `R = 0.840`, `Acc = 0.820`, `ADE = 11.6 px`
    - `test_jaad`: `AUC = 0.939`, `F1 = 0.854`, `P = 0.785`, `R = 0.937`, `Acc = 0.843`, `ADE = 17.1 px`
    - `test_jaad_beh`: `AUC = 0.827`, `F1 = 0.916`, `P = 0.896`, `R = 0.937`, `Acc = 0.852`, `ADE = 21.1 px`
  - **Horizon MobileNetV3-Small VAM (`trajfusion_pie_jaad_horizon_mbv3`, `1.4 MB` ckpt, frozen `mobilenet_v3_small[:9]` `190K` params + affine looming + calibration, 197.4s):**
    - `val_auc = 0.903`, `thr = 0.34`, `thr_f05 = 0.70`, `val_ade = 13.6 px`
    - `test_pie`: `AUC = 0.898`, `F1 = 0.791`, `P = 0.766`, `R = 0.818`, `Acc = 0.804`, `ADE = 11.7 px`
    - `test_jaad`: `AUC = 0.932`, `F1 = 0.827`, `P = 0.734`, `R = 0.947`, `Acc = 0.805`, `ADE = 17.2 px`
    - `test_jaad_beh`: `AUC = 0.840`, `F1 = 0.918`, `P = 0.892`, `R = 0.947`, `Acc = 0.855`, `ADE = 21.0 px`
  - **Mobile ONNX Export (`export/mobile/manifest.json`, `dynamo=True`):**
    - `trajfusion_pie_jaad_horizon_mbv3.onnx`: **`2.23 MB`**, `1.19e-7` max parity diff vs PyTorch, **`1.23 ms`** (`B=1`) / **`1.87 ms`** (`B=4`) on ORT CPU.
    - `yolo26n_jaad_640.onnx`: **`9.35 MB`**, `0.8256` `mAP@50` on `JAAD test` (`0.8255` PT), `13.5–18.1 ms` (`B=1`) on ORT CPU.
  - **PIE-only Horizon (`--datasets pie`, pre-14D): no speed vs `--speed` (OBD):**
    - Without speed (`trajfusion_pie_horizon`): `test_pie AUC = 0.891`, `F1 = 0.786` (`test_jaad AUC = 0.869`)
    - With OBD speed (`trajfusion_pie_horizon_spd`): `test_pie AUC = 0.904`, `F1 = 0.800` (`test_jaad AUC = 0.857`)
- **Fine-Tuned Mobile Detector (`checkpoints/yolo26n_jaad.pt`, `5.4 MB`, `2.39M` params, `5.4 GFLOPs` vs stock `yolo26n.pt` on `JAAD test` `2,357` frames / `10,743` peds):**
  - Stock `yolo26n.pt` (`person`): `P = 0.723`, `R = 0.552`, `mAP@50 = 0.621`, `mAP@50-95 = 0.303`
  - Fine-tuned `yolo26n_jaad.pt`: **`P = 0.881`**, **`R = 0.743`**, **`mAP@50 = 0.825`** (`+0.205`), **`mAP@50-95 = 0.480`** (`+0.177`)
- **Single-Pass Streaming Video Inference (`pcp.infer` with poly_traj + affine looming VAM `--ema 0.35 --f05`, `thr=0.72`):**
  - `yolo11m.pt` (`38.8 MB` + ResNet18): JAAD straight `22.5%` (`29.43 FPS`), JAAD turn `20.6%` (`28.98 FPS`), NYC `16.1%` (`33.35 FPS`)
  - `yolo26n_jaad.pt` (`5.4 MB` + ResNet18): JAAD straight `21.3%` (`922` preds at `29.85 FPS`, recovers dark-SUV crosser `id42 0.92`), JAAD turn `19.5%` (`2,404` preds at `31.24 FPS`), NYC `17.5%` (`1,501` preds at **`36.35 FPS`**, `7.85 ms` track)
  - **All-mobile (`yolo26n_jaad.pt` `5.4 MB` + `horizon_mbv3.pt` `1.4 MB`):** JAAD straight `20.9%` (`922` preds, `27.92 FPS`), JAAD turn `13.4%` (`2,404` preds, `30.10 FPS`), NYC **`15.4%`** (`1,501` preds at **`34.91 FPS`**)

---

## 4. Remaining Directions

1. **Android App Packaging (Pixel 9 Pro XL):** Wrap `export/mobile/yolo26n_jaad_640.onnx` + `trajfusion_pie_jaad_horizon_mbv3.onnx` (via ONNX Runtime Mobile / NNAPI + CameraX + ByteTrack + `160x90` LK flow or device IMU) into a Kotlin/Android Studio app.
2. **Temporal VAM & Stratified Evaluation:** Give VAM lightweight 2-frame crop motion (`[t-8, t]`) and add a `pcp.eval` CLI for stratified driving-regime evaluation.
