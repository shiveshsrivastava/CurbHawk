# CurbHawk — Pedestrian Crossing Prediction

## Project Overview

**CurbHawk** is a lightweight, real-time pedestrian crossing intent and 1-second future trajectory prediction system inspired by **TrajFusionNet** ([arXiv:2508.19866](https://arxiv.org/abs/2508.19866)). Given a single-pass dashcam video stream, CurbHawk detects and tracks pedestrians (`YOLO26n` + `ByteTrack`), removes camera ego-motion and forward looming via upper-frame affine optical flow (`tx, ty, bg_scale`), predicts 30 future bounding boxes (`TrajPredictor`), and fuses trajectory sequence attention (`SAM`) with a `MobileNetV3-Small` Large-Kernel Attention visual branch (`VAM`) to classify crossing risk (`SAFE` / `WATCH` / `CROSS`) at ~30 FPS.

### Repository Structure

```text
├── README.md
├── requirements.txt
├── pyproject.toml
├── src/
│   ├── main.py          # Unified CLI entry point (demo | infer | train)
│   └── pcp/
│       ├── dataset.py   # PIE & JAAD XML parsing, ego-flow, window sampling (tte/pcpa/horizon)
│       ├── model.py     # TrajPredictor, SAM, LKA VisualAttentionModule, TrajFusionNet
│       ├── train.py     # Training, temperature calibration, threshold tuning, YOLO fine-tuning
│       └── infer.py     # Causal streaming inference, overlay rendering, ONNX export
├── demo/
│   ├── demo.py          # Out-of-the-box demo script
│   ├── sample_jaad_0251.mp4
│   └── sample_jaad_0223.mp4
├── data/                # Dataset instructions & cache placeholder (optional for demo)
├── checkpoints/         # Pre-trained weights (trajfusion_pie_jaad_horizon_mbv3.pt, yolo26n_jaad.pt)
├── results/             # Generated annotated video & JSON outputs
├── assets/              # Driving case keyframes & GIFs
└── tests/
    └── test_pipeline.py # 16 unit & smoke tests
```

---

## Results Across Driving Cases

*(Examples below use the mobile stack: fine-tuned `yolo26n_jaad.pt` `5.2 MB` + `MobileNetV3-Small` VAM `1.4 MB`, `--f05`.)*

| Case | Keyframe | Live Prediction Clip |
| :--- | :---: | :---: |
| **1. Straight Road Crossing (`JAAD`)**<br>Crossers flagged (`0.81`, `0.97`); sidewalk pedestrians stay green (`0.15–0.23`). | ![JAAD straight](assets/jaad_straight.jpg) | ![JAAD straight GIF](assets/jaad_straight.gif) |
| **2. Ego Vehicle Turning (`JAAD`)**<br>Turning ego-motion subtracted; crosswalk crossers flagged while curb standers stay low (`0.22–0.34`). | ![JAAD turning](assets/jaad_turning.jpg) | ![JAAD turning GIF](assets/jaad_turning.gif) |
| **3. Forward Acceleration (`Unseen NYC`)**<br>Affine `bg_scale` removes camera looming so static sidewalk pedestrians stay green (`15.4%` flagged at `34.7 FPS`). | ![NYC acceleration](assets/nyc_accel.jpg) | ![NYC acceleration GIF](assets/nyc_accel.gif) |

## Benchmarks

| Stack | Weights | `test_pie` AUC / ADE | `test_jaad` AUC / ADE | `test_jaad_beh` AUC / ADE | Streaming FPS (`NYC` / `JAAD`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Mobile (`YOLO26n_jaad` + `MobileNetV3`)** | `5.2 + 1.4 MB` *(ONNX: `9.4 + 2.2 MB`)* | `0.898` / `11.7 px` | `0.932` / `17.2 px` | **`0.840`** / **`21.0 px`** | `34.7` / `29.0–30.1 FPS` *(CPU ONNX: `~16 ms/frame`)* |
| **Desktop (`YOLO11m` + `ResNet18`)** | `38.8 + 11.3 MB` | **`0.910`** / `11.6 px` | **`0.939`** / **`17.1 px`** | `0.827` / `21.1 px` | `33.4` / `29.0–29.4 FPS` |

- Fine-tuned 1-class `yolo26n_jaad.pt` (`2.39M` params): **`0.825` `mAP@50`** on `JAAD test` (`0.775` stock `yolo11m`, `0.621` stock `yolo26n`).

---

## Setup Instructions

Requires **Python 3.10+** and `ffmpeg` (optional, for H.264 `.mp4` encoding; falls back to raw `mp4v` if absent).

```bash
# 1. Clone the repository
git clone https://github.com/shiveshsrivastava/CurbHawk.git
cd CurbHawk

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

## Pre-trained Model Link

Both lightweight pre-trained checkpoints (`6.6 MB` total) are included in `checkpoints/` and can also be downloaded directly from GitHub:

- **Crossing Predictor (`MobileNetV3-Small` VAM, `1.4 MB`):** [trajfusion_pie_jaad_horizon_mbv3.pt](https://github.com/shiveshsrivastava/CurbHawk/raw/master/checkpoints/trajfusion_pie_jaad_horizon_mbv3.pt)
- **Pedestrian Detector (`YOLO26n` JAAD 1-class, `5.2 MB`):** [yolo26n_jaad.pt](https://github.com/shiveshsrivastava/CurbHawk/raw/master/checkpoints/yolo26n_jaad.pt)

---

## How to Run

### 1. Run the Quick Demo (Out of the Box, No Datasets Required)

Runs person detection, tracking, and crossing prediction on [demo/sample_jaad_0251.mp4](demo/sample_jaad_0251.mp4) (or the turning clip [demo/sample_jaad_0223.mp4](demo/sample_jaad_0223.mp4)) using the pre-trained checkpoints in `checkpoints/`:

```bash
python demo/demo.py
# Try the second sample clip (ego vehicle turning):
python demo/demo.py --video demo/sample_jaad_0223.mp4 --out results/demo_turning.mp4
# Or run via the unified entry point:
python src/main.py demo
```

### 2. Run on Any Video

```bash
python src/main.py infer path/to/video.mp4 \
    --ckpt checkpoints/trajfusion_pie_jaad_horizon_mbv3.pt \
    --detector checkpoints/yolo26n_jaad.pt \
    --f05
```

### 3. Run Unit & Smoke Tests (16 Tests)

```bash
PYTHONPATH=src python tests/test_pipeline.py
```

### 4. Train from Scratch & Export ONNX (Optional — Requires PIE/JAAD)

See [data/README.md](data/README.md) for dataset links (`data/raw/PIE`, `data/raw/JAAD`, `data/video/`):

```bash
# Train crossing predictor (horizon mode with MobileNetV3-Small VAM)
python src/main.py train --datasets pie jaad --sampling horizon --visual --vis-backbone mobilenet_v3_small

# Train on the PCPA benchmark protocol
python src/main.py train --datasets pie --sampling pcpa --visual --vis-backbone mobilenet_v3_small

# Fine-tune 1-class YOLO26n pedestrian detector on JAAD
python src/main.py train --det --epochs 20

# Export mobile ONNX models and verify numerical parity (requires Python <=3.14 + optional ONNX packages)
pip install onnx onnxruntime onnxscript
PYTHONPATH=src python -m pcp.infer --export \
    --ckpt checkpoints/trajfusion_pie_jaad_horizon_mbv3.pt \
    --detector checkpoints/yolo26n_jaad.pt
```

---

## Expected Output

Running `python demo/demo.py` processes all 210 frames of `demo/sample_jaad_0251.mp4` and prints a JSON summary to stdout:

```text
wrote results/demo_infer.mp4: {'tracks': 56, 'predictions': 922, 'frames': 210, 'threshold': 0.7, 'share_above_threshold': 0.2093, 'streaming_fps': ..., 'avg_ms_per_frame': {...}}
Demo complete! Annotated video: results/demo_infer.mp4 | Metrics JSON: results/demo_infer.json
```

Two files are generated in `results/`:
- `results/demo_infer.mp4`: Annotated dashcam clip with color-coded bounding boxes (`SAFE` green for `< 0.65 * thr`, `WATCH` yellow/orange for `0.65 * thr .. thr`, `CROSS` red for `>= thr`), calibrated probability scores, and 1-second predicted trajectory paths.
- `results/demo_infer.json`: Per-clip track count, prediction count, active decision threshold (`0.70` under `--f05`), share of predictions above threshold, streaming FPS, and per-stage latency (`flow`, `track`, `model`, `render`).

---

## Reproducibility: Hyperparameters & Training Setup

All defaults in [src/pcp/train.py](src/pcp/train.py) and [src/pcp/infer.py](src/pcp/infer.py):

- **Window & Horizon:** `obs_len = 16` frames (`~0.53 s` at 30 FPS), `pred_len = 30` future frames (`1.0 s`), `horizon = 60` frames (`2.0 s`), `pos_stride = 4`, `neg_stride = 12`, `min_height = 20 px`.
- **Splits:** Strict session-disjoint `PIE_SPLITS` (`train`: `set01/02/04`, `val`: `set05/06`, `test`: `set03`) and `JAAD default` splits; JAAD crossers missing `crossing_point` fall back to their first annotated `cross == "crossing"` frame.
- **Architecture (`TrajFusionNet`):** `d_model = 64`, `14-D` scale-normalized motion + `10-D` affine ego-flow/neighbor context (`160x90` upper-frame LK similarity RANSAC), polynomial-anchored `TrajPredictor`, 2-layer Transformer `SAM`, frozen `MobileNetV3-Small` (`features[:9]`, `96x96` padded ped+curb ROI) + `LKABlock` `VAM` fused via learned `tanh(vis_gate)`.
- **Optimization:** `AdamW` (`lr = 1e-3` base, `0.3 * lr` for VAM/fusion, weight decay `1e-4` / `1e-2`), `batch_size = 256`, `epochs = 30`, `patience = 10` (`8`-epoch SAM warmup before VAM joins), `BCEWithLogitsLoss(pos_weight)` + `5.0 * SmoothL1` trajectory loss + `2.0 * accel_smooth`, random horizontal flip + exposure jitter, `seed = 0`.
- **Calibration & Inference:** Validation temperature scaling (`cal_temp`, `cal_bias`), validation-tuned thresholds (`thr = 0.34` for F1, `thr_f05 = 0.70` for F0.5), causal `smooth_k = 5` box smoothing, and causal EMA (`ema = 0.35`).

---

## Acknowledgments

- **TrajFusionNet** ([arXiv:2508.19866](https://arxiv.org/abs/2508.19866)) for the trajectory-prediction + SAM + VAM architecture inspiration.
- **PIE Dataset** ([aras62/PIE](https://github.com/aras62/PIE), Rasouli et al., ICCV 2019) and **JAAD Dataset** ([ykotseruba/JAAD](https://github.com/ykotseruba/JAAD), Rasouli et al., ICCVW 2017) for pedestrian crossing annotations and dashcam clips.
- **Ultralytics YOLO & ByteTrack** for real-time pedestrian detection and multi-object tracking.
- **PyTorch / torchvision / ONNX Runtime** for model training and deployment.
