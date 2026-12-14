# Pedestrian Crossing Prediction (`pcp`)

Lightweight, real-time pedestrian crossing intent & future trajectory prediction inspired by **TrajFusionNet** ([arXiv:2508.19866](https://arxiv.org/abs/2508.19866)).

- **4-file codebase (`src/pcp/`):**
  - `dataset.py` — PIE & JAAD XML loader, strict session/clip splits, 3-DOF background optical flow (`tx, ty, bg_scale`), neighbor context.
  - `model.py` — Scale-normalized & looming-compensated features, `TrajPredictor` (smooth quadratic path), `SAM`, `VAM` (`ResNet18` or `MobileNetV3-Small`), `TrajFusionNet`.
  - `train.py` — Trains crossing prediction (`tte` / `horizon` / `--visual`) and 1-class `YOLO26n` dashcam pedestrian detection (`--det`).
  - `infer.py` — Single-pass, zero-lookahead streaming inference (`--f05`, camera/file/RTSP) and ONNX export (`--export`).

---

## Results Across Driving Cases

*(All examples below use the lightweight mobile stack: fine-tuned `yolo26n_jaad.pt` `5.4 MB` + `MobileNetV3-Small` VAM `1.4 MB`, `--f05`.)*

| Case | Keyframe | Live Prediction Clip |
| :--- | :---: | :---: |
| **1. Straight Road Crossing (`JAAD`)**<br>Crossers flagged (`0.81`, `0.97`); sidewalk pedestrians stay green (`0.15–0.23`). | ![JAAD straight](assets/jaad_straight.jpg) | ![JAAD straight GIF](assets/jaad_straight.gif) |
| **2. Ego Vehicle Turning (`JAAD`)**<br>Turning ego-motion subtracted; crosswalk crossers flagged while curb standers stay low (`0.22–0.34`). | ![JAAD turning](assets/jaad_turning.jpg) | ![JAAD turning GIF](assets/jaad_turning.gif) |
| **3. Forward Acceleration (`Unseen NYC`)**<br>Affine `bg_scale` removes camera looming so static sidewalk pedestrians stay green (`15.4%` flagged at `34.7 FPS`). | ![NYC acceleration](assets/nyc_accel.jpg) | ![NYC acceleration GIF](assets/nyc_accel.gif) |

---

## Benchmarks

| Stack | Weights | `test_pie` AUC / ADE | `test_jaad` AUC / ADE | `test_jaad_beh` AUC / ADE | Streaming FPS (`NYC` / `JAAD`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Mobile (`YOLO26n_jaad` + `MobileNetV3`)** | `5.4 + 1.4 MB` *(ONNX: `9.4 + 2.2 MB`)* | `0.898` / `11.7 px` | `0.932` / `17.2 px` | **`0.840`** / **`21.0 px`** | `34.7` / `29.0–30.1 FPS` *(CPU ONNX: `~16 ms/frame`)* |
| **Desktop (`YOLO11m` + `ResNet18`)** | `38.8 + 11.3 MB` | **`0.910`** / `11.6 px` | **`0.939`** / **`17.1 px`** | `0.827` / `21.1 px` | `33.4` / `29.0–29.4 FPS` |

- Fine-tuned 1-class `yolo26n_jaad.pt` (`2.39M` params): **`0.825` `mAP@50`** on `JAAD test` (`0.775` stock `yolo11m`, `0.621` stock `yolo26n`).

---

## Quickstart

```bash
# 1. Run unit & smoke tests (15 tests)
PYTHONPATH=src .venv-track/bin/python tests/test_pipeline.py

# 2. Train crossing prediction (mobile MobileNetV3-Small VAM)
PYTHONPATH=src .venv-track/bin/python -m pcp.train --datasets pie jaad --sampling horizon --visual --vis-backbone mobilenet_v3_small

# 3. Fine-tune 1-class YOLO26n pedestrian detector on JAAD
PYTHONPATH=src .venv-track/bin/python -m pcp.train --det --epochs 20

# 4. Run single-pass streaming inference (--f05 for high precision, or pass camera index "0")
PYTHONPATH=src .venv-track/bin/python -m pcp.infer data/video/jaad/video_0251.mp4 \
    --ckpt checkpoints/trajfusion_pie_jaad_horizon_mbv3.pt --detector checkpoints/yolo26n_jaad.pt --f05

# 5. Export mobile ONNX models & check parity
PYTHONPATH=src .venv-track/bin/python -m pcp.infer --export \
    --ckpt checkpoints/trajfusion_pie_jaad_horizon_mbv3.pt --detector checkpoints/yolo26n_jaad.pt
```
