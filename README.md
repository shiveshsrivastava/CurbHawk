# CurbHawk — Pedestrian Crossing Prediction

## Project Overview

This project explores whether a lightweight model can predict, in real time and from nothing more than a dashcam video, which pedestrians are about to step into the road. Upon seeing a pedestrian for about half a second, the system should be able to track them, predict where they will be over the next second, and decide whether they are safe, worth watching, or about to cross. A pedestrian's intent cannot be read from a single frame, since someone standing at the curb and someone about to step off it can look identical, hence why the model reasons over a short history of motion together with a look at the surrounding scene.

Looking at how quickly a pedestrian can go from standing at the curb to being in front of the car, an early warning of even one or two seconds gives a driver, or a driver-assistance system, valuable time to react. We also wanted the whole pipeline to be small and fast enough to eventually run on a phone mounted on the dashboard, rather than needing a desktop GPU in the car.

Our system takes each video frame and passes it through a fine-tuned YOLO26n pedestrian detector and the ByteTrack tracker, which gives every pedestrian a stable ID across frames. Because the camera itself moves, a pedestrian standing still can appear to move whenever the car turns or accelerates, so we estimate the camera's own motion from optical flow on the upper part of the frame and subtract it from every pedestrian's motion. The model, inspired by TrajFusionNet ([arXiv:2508.19866](https://arxiv.org/abs/2508.19866)), first predicts the next 30 bounding boxes (1 second) of each pedestrian, then reads the observed and predicted path together with a small crop of the pedestrian and the curb, and outputs a calibrated crossing probability. Each pedestrian is then drawn as SAFE (green), WATCH (yellow) or CROSS (red), and the whole pipeline runs at roughly 30 FPS.

### Repository Structure

```text
├── README.md
├── requirements.txt
├── pyproject.toml
├── src/
│   ├── main.py          # Entry point of the program (demo | infer | train)
│   ├── utils.py         # Helper functions: ego-motion flow, box/motion features, ROI crops, risk labels
│   ├── model.py         # Model definition: TrajPredictor, SAM, LKA VisualAttentionModule, TrajFusionNet
│   ├── dataset.py       # PIE & JAAD XML parsing, neighbor context, window sampling (tte/pcpa/horizon)
│   ├── train.py         # Training, temperature calibration, threshold tuning, YOLO fine-tuning
│   └── infer.py         # Causal streaming inference, overlay rendering, ONNX export
├── demo/
│   ├── demo.py          # Out-of-the-box demo script
│   ├── sample_jaad_0251.mp4
│   └── sample_jaad_0223.mp4
├── data/                # Dataset instructions & cache placeholder (optional for demo)
├── checkpoints/         # Pre-trained weights (trajfusion_pie_jaad_horizon_mbv3.pt, yolo26n_jaad.pt)
├── results/             # Generated annotated videos & JSON outputs
├── assets/              # Driving case keyframes & GIFs
└── tests/
    └── test_pipeline.py # 16 unit & smoke tests
```

---

## Results Across Driving Cases

The examples below use our mobile setup, which is the fine-tuned YOLO26n detector (5.2 MB) together with the MobileNetV3-Small crossing predictor (1.4 MB), using the precision-focused F0.5 threshold.

| Case | Keyframe | Live Prediction Clip |
| :--- | :---: | :---: |
| **1. Straight road crossing (JAAD)**<br>The two pedestrians crossing are flagged (0.81 and 0.97), while the pedestrians on the sidewalk stay green (0.15–0.23). | ![JAAD straight](assets/jaad_straight.jpg) | ![JAAD straight GIF](assets/jaad_straight.gif) |
| **2. Ego vehicle turning (JAAD)**<br>The car's turning motion is subtracted, so the pedestrians on the crosswalk are flagged while the ones standing at the curb stay low (0.22–0.34). | ![JAAD turning](assets/jaad_turning.jpg) | ![JAAD turning GIF](assets/jaad_turning.gif) |
| **3. Forward acceleration (unseen NYC footage)**<br>The scale term of the camera motion removes the "zooming in" effect of driving forward, so pedestrians standing on the sidewalk stay green (15.4% flagged, at 34.7 FPS). | ![NYC acceleration](assets/nyc_accel.jpg) | ![NYC acceleration GIF](assets/nyc_accel.gif) |

## Benchmarks

We evaluated two versions of the system. The mobile version is the one shipped in this repository, while the desktop version uses a larger detector (YOLO11m) and visual backbone (ResNet18). AUC measures how well the crossing probability separates crossers from non-crossers, and ADE is the average error of the predicted 1-second trajectory in pixels.

| Setup | Weights | test_pie AUC / ADE | test_jaad AUC / ADE | test_jaad_beh AUC / ADE | Streaming FPS (NYC / JAAD) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Mobile (YOLO26n_jaad + MobileNetV3)** | 5.2 + 1.4 MB *(ONNX: 9.4 + 2.2 MB)* | 0.898 / 11.7 px | 0.932 / 17.2 px | **0.840** / **21.0 px** | 34.7 / 29.0–30.1 FPS *(CPU ONNX: ~16 ms/frame)* |
| **Desktop (YOLO11m + ResNet18)** | 38.8 + 11.3 MB | **0.910** / 11.6 px | **0.939** / **17.1 px** | 0.827 / 21.1 px | 33.4 / 29.0–29.4 FPS |

The mobile version is about 7 times smaller than the desktop version while losing very little accuracy, and it actually does slightly better on test_jaad_beh, the hardest test set. Our fine-tuned single-class YOLO26n detector (2.39M parameters) reaches 0.825 mAP@50 on the JAAD test set, compared to 0.775 for the stock YOLO11m and 0.621 for the stock YOLO26n, which is why we were able to use such a small detector.

---

## Setup Instructions

The project requires Python 3.10 or newer. Installing ffmpeg is optional, but recommended, as it is used to encode the output videos as H.264 so that they play in a browser; without it, the videos are saved in the raw mp4v format instead.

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

Both pre-trained models (6.6 MB in total) are included in the checkpoints/ folder of this repository, and can also be downloaded directly from GitHub:

- **Crossing predictor (TrajFusionNet with MobileNetV3-Small, 1.4 MB):** [trajfusion_pie_jaad_horizon_mbv3.pt](https://github.com/shiveshsrivastava/CurbHawk/raw/master/checkpoints/trajfusion_pie_jaad_horizon_mbv3.pt)
- **Pedestrian detector (YOLO26n fine-tuned on JAAD, 5.2 MB):** [yolo26n_jaad.pt](https://github.com/shiveshsrivastava/CurbHawk/raw/master/checkpoints/yolo26n_jaad.pt)

The demo therefore works right after cloning. However, if either file is missing from checkpoints/, the demo script downloads it from the links above and verifies its SHA-256 checksum before using it.

Following the [PyTorch recommendation](https://pytorch.org/tutorials/beginner/saving_loading_models.html), we save the crossing predictor as a state_dict together with the config needed to rebuild the model and its calibration values, and we load it with `weights_only=True`, which avoids running arbitrary pickled code:

```python
import torch
from model import TrajFusionNet  # with src/ on sys.path

ckpt = torch.load("checkpoints/trajfusion_pie_jaad_horizon_mbv3.pt", map_location="cpu", weights_only=True)
# keys: state_dict, cfg (constructor kwargs), thr, thr_f05, cal_temp, cal_bias, speed_mean, speed_std
model = TrajFusionNet(**ckpt["cfg"], pretrained_vis=False)
model.load_state_dict(ckpt["state_dict"])
model.eval()
```

The detector is a standard Ultralytics checkpoint, and is loaded with `YOLO("checkpoints/yolo26n_jaad.pt")`.

---

## How to Run

### 1. Run the Demo (No Datasets Required)

The demo loads both pre-trained models and runs detection, tracking and crossing prediction on the two sample clips in demo/, which are [sample_jaad_0251.mp4](demo/sample_jaad_0251.mp4) (a straight road) and [sample_jaad_0223.mp4](demo/sample_jaad_0223.mp4) (the car turning). The results for each clip are written to results/.

```bash
python demo/demo.py
# Or through the main entry point:
python src/main.py demo
# To run on only one clip, or on your own video:
python demo/demo.py --video demo/sample_jaad_0223.mp4
```

### 2. Run on Any Video

```bash
python src/main.py infer path/to/video.mp4 \
    --ckpt checkpoints/trajfusion_pie_jaad_horizon_mbv3.pt \
    --detector checkpoints/yolo26n_jaad.pt \
    --f05
```

### 3. Run the Tests

The test suite contains 16 unit and smoke tests covering the data sampling, the model, training, calibration, streaming inference and ONNX export.

```bash
PYTHONPATH=src python tests/test_pipeline.py
```

### 4. Train from Scratch and Export to ONNX (Optional, Requires PIE and JAAD)

Training requires the PIE and JAAD datasets, and [data/README.md](data/README.md) explains where to download them and where to place them (data/raw/PIE, data/raw/JAAD and data/video/).

```bash
# Train the crossing predictor (horizon sampling with the MobileNetV3-Small visual branch)
python src/main.py train --datasets pie jaad --sampling horizon --visual --vis-backbone mobilenet_v3_small

# Train on the PCPA benchmark protocol instead
python src/main.py train --datasets pie --sampling pcpa --visual --vis-backbone mobilenet_v3_small

# Fine-tune the single-class YOLO26n pedestrian detector on JAAD
python src/main.py train --det --epochs 20

# Export both models to ONNX and check that their outputs match PyTorch (requires Python <= 3.14)
pip install onnx onnxruntime onnxscript
python src/infer.py --export \
    --ckpt checkpoints/trajfusion_pie_jaad_horizon_mbv3.pt \
    --detector checkpoints/yolo26n_jaad.pt
```

---

## Expected Output

Running `python demo/demo.py` processes both sample clips, 420 and 210 frames respectively, and prints the statistics of each clip followed by a summary. The FPS will vary depending on the hardware.

```text
[1/2] sample_jaad_0223.mp4
wrote results/sample_jaad_0223_pred.mp4: {'tracks': 65, 'predictions': 2404, 'frames': 420, 'threshold': 0.7, 'share_above_threshold': 0.1344, ...}
[2/2] sample_jaad_0251.mp4
wrote results/sample_jaad_0251_pred.mp4: {'tracks': 56, 'predictions': 922, 'frames': 210, 'threshold': 0.7, 'share_above_threshold': 0.2093, ...}

Demo complete!
  sample_jaad_0223.mp4: 420 frames, 65 tracks, 13.4% CROSS predictions, ~30 FPS -> results/sample_jaad_0223_pred.mp4 (+ .json)
  sample_jaad_0251.mp4: 210 frames, 56 tracks, 20.9% CROSS predictions, ~30 FPS -> results/sample_jaad_0251_pred.mp4 (+ .json)
```

For each clip, two files are created in results/. The first, `<clip>_pred.mp4`, is the annotated dashcam video, where every pedestrian has a colored box with their calibrated crossing probability and their predicted path for the next second. The box is green (SAFE) when the probability is below 0.65 times the threshold, yellow (WATCH) between that and the threshold, and red (CROSS) at or above the threshold. The second, `<clip>_pred.json`, contains the number of tracks and predictions, the decision threshold used (0.70 for F0.5), the share of predictions above that threshold, the streaming FPS, and the average time spent per frame on optical flow, tracking, the model and rendering.

---

## Reproducibility: Hyperparameters and Training Setup

All of the values below are the defaults in [src/train.py](src/train.py), [src/dataset.py](src/dataset.py), [src/model.py](src/model.py) and [src/infer.py](src/infer.py), so running the training commands above without any extra flags reproduces our models. The crossing predictor shipped in this repository, trajfusion_pie_jaad_horizon_mbv3.pt, was trained with:

```bash
python src/main.py train --datasets pie jaad --sampling horizon --visual --vis-backbone mobilenet_v3_small
```

### Data and Splits

We train on the PIE and JAAD datasets combined, since both are dashcam datasets with frame-by-frame crossing labels, and using both gives the model a wider variety of streets, weather and pedestrian behavior. For PIE, we split by recording session, using set01, set02 and set04 for training, set05 and set06 for validation and set03 for testing, so that the same street and the same pedestrians never appear in both training and testing. For JAAD, we use the official default split, which keeps our results comparable with other work. Some JAAD pedestrians who cross are missing a crossing point annotation, in which case we use the first frame they are labeled as crossing. We report results on three test sets, test_pie, test_jaad and test_jaad_beh, the last of which is the harder JAAD subset of pedestrians with behavior annotations. Pedestrians shorter than 20 px are skipped during training, as such distant pedestrians have unreliable boxes and do not matter for the driving decision anyway.

### Sample Windows

Each training sample is a window of 16 observed frames, which is about 0.53 seconds at 30 FPS. This is long enough to estimate a pedestrian's velocity and acceleration, yet short enough that a prediction is ready about half a second after a pedestrian first appears. For each window, the model also predicts the next 30 frames (1 second) of bounding boxes. We use what we call horizon sampling, where a window is labeled positive if the pedestrian is crossing at that moment or will start crossing within the next 60 frames (2 seconds), giving a driver enough time to react. Windows between 2 and 2.5 seconds before a crossing are left out of the negatives, because whether they should count as "about to cross" is ambiguous. Positive windows are sampled every 4 frames and negative windows every 12 frames, since there are far more non-crossing moments than crossing ones, and sampling negatives densely would mostly add near-identical windows. The code also supports the time-to-event (tte) protocol, which samples 30 to 60 frames before the event every 6 frames, and the PCPA benchmark protocol, which uses an overlap of 0.6 for PIE and 0.8 for JAAD, so that our results can be compared with other work.

### Input Features

For every frame of the window, the model receives 14 motion features, which are the box center, width and height, their velocities, the aspect ratio, velocities normalized by the box height, and a smoothed displacement. Dividing by the box height is important, since a pedestrian close to the camera moves many more pixels than a distant one walking at the same speed. The model also receives 7 ego-motion features. To compute these, we run Lucas–Kanade optical flow on the upper part of a 160x90 grayscale version of the frame, which mostly contains buildings and sky rather than pedestrians, and fit a similarity transform with RANSAC to get the camera's horizontal motion, vertical motion and scale change. These three values, together with four pedestrian velocities with the camera motion subtracted, form the ego-motion features. Without them, a pedestrian standing still would appear to move whenever the car turns or drives forward. Finally, three neighbor features describe how many pedestrians are nearby, how far away the closest one is, and how the group is moving horizontally, since people often cross in groups. The visual branch receives a 96x96 crop around the pedestrian and the curb, three times the width and 1.8 times the height of their last box, taken from frames cached at 320x180.

### Architecture

The whole model uses a hidden size of 64, which keeps it small enough to run in real time on a CPU or a phone. It is made up of three parts:

- **TrajPredictor:** A one-layer Transformer encoder (4 attention heads, feed-forward size 128, dropout 0.1) followed by attention pooling. Rather than predicting all 30 future boxes directly, it predicts quadratic polynomial coefficients that are added on top of a constant-velocity extrapolation, which keeps the predicted paths smooth and physically plausible while needing only a handful of outputs.
- **Sequence Attention Module (SAM):** A two-layer Transformer encoder with the same settings, which attends over the 16 observed steps and the 30 predicted steps together. A segment embedding tells it which steps were observed and which were predicted.
- **Visual Attention Module (VAM):** The first nine blocks of an ImageNet-pretrained MobileNetV3-Small, which we freeze, followed by a 1x1 convolution and a Large-Kernel Attention block made of a 5x5 depth-wise convolution and a 5x5 depth-wise convolution with dilation 3. Freezing the backbone prevents it from overfitting on these fairly small datasets and allows its features to be cached, while the Large-Kernel Attention block gives a wide view of the curb and road edge at a low cost. Two extra channels mark where the pedestrian was and where they are predicted to go, so that the visual branch knows which part of the scene matters.

The output of the visual branch is added to the SAM output through a learned gate, as z = SAM + tanh(gate) × Dropout(0.4)(LayerNorm(VAM)). The gate starts at zero, so the model begins as a trajectory-only model and only gives weight to the visual branch if it actually helps. The final crossing probability comes from a linear layer with a dropout of 0.2.

### Optimization

We train with AdamW at a learning rate of 1e-3 and a weight decay of 1e-4. However, because the visual branch overfits much faster than the rest of the model, the visual branch and the fusion gate use 0.3 times the learning rate and a stronger weight decay of 1e-2. We use a batch size of 256 and train for at most 30 epochs, keeping the epoch with the best validation AUC rather than the last one, and stopping early if the validation AUC has not improved for 10 epochs (6 when the visual branch is not used). For the first 8 epochs, the model trains without the visual branch, so that the trajectory branches learn first and the visual branch cannot take over early; the early stopping counter only starts after this warmup.

The loss has three parts. The first is a binary cross-entropy on the crossing label, weighted by the ratio of negative to positive samples to account for the class imbalance. The second is a Smooth L1 loss on the predicted future boxes with a weight of 5.0, which is high because the predicted path is an input to SAM, and a poor trajectory directly hurts the crossing prediction. The third is an acceleration smoothness penalty with a weight of 2.0, which discourages jittery predicted paths. For augmentation, we randomly flip samples horizontally, mirroring the boxes, ego-motion, neighbor features and image crops together, and we randomly change the exposure of the crops (gain 0.8–1.2, offset ±0.08), or add 5% noise when cached visual features are used instead of images. Training uses mixed precision on CUDA, and the seed is fixed to 0 for both PyTorch and NumPy so that runs are repeatable.

### Calibration and Decision Thresholds

A raw neural network probability is often overconfident, so after training we fit a temperature and a bias on the validation set (Adam, learning rate 0.05, 100 steps, with the temperature limited to 0.3–5 and the bias to ±2). For the shipped model, this gives a temperature of 1.94 and a bias of 0.45. We then search for the best decision threshold on the validation set over a grid from 0.10 to 0.90 in steps of 0.02. The threshold that maximizes the F1 score is 0.34, which balances missed crossers against false alarms. The threshold that maximizes the F0.5 score, which weighs precision more heavily, is 0.70, and this is the one used by the demo and by the --f05 flag, since fewer false alarms for pedestrians simply standing at the curb make more sense for a warning shown to a driver. A pedestrian is shown as SAFE below 0.65 times the threshold, WATCH between that and the threshold, and CROSS at or above the threshold, which adds an in-between state before a full alert.

### Streaming Inference

During inference, the detector keeps person detections with a confidence of at least 0.4, and ByteTrack links them across frames so that each pedestrian keeps the same ID through short occlusions. Pedestrians shorter than 45 px are still tracked, but are not scored or drawn. Everything is causal, meaning no future frames are ever used. The boxes are smoothed with a moving average over the last 5 frames to reduce detector jitter, and the crossing probability is smoothed with an exponential moving average (α = 0.35), which stops the label from flickering from one frame to the next.

### Detector Fine-Tuning

We start from the COCO-pretrained YOLO26n, the smallest model in its family, and fine-tune it as a single "pedestrian" class on JAAD training frames resized to 960x540, keeping boxes at least 16 px tall and removing fully occluded ones. Training uses an image size of 640, a batch size of 24, up to 20 epochs with a patience of 6, and mosaic augmentation at 0.5, which is switched off for the last 4 epochs so that training ends on realistic full frames. This raises the mAP@50 on the JAAD test set from 0.621 for the stock model to 0.825.

---

## Acknowledgments

This project is inspired by **TrajFusionNet** ([arXiv:2508.19866](https://arxiv.org/abs/2508.19866)), from which we adapted the idea of combining a trajectory predictor with sequence and visual attention modules. We trained and evaluated on the **PIE dataset** ([aras62/PIE](https://github.com/aras62/PIE), Rasouli et al., ICCV 2019) and the **JAAD dataset** ([ykotseruba/JAAD](https://github.com/ykotseruba/JAAD), Rasouli et al., ICCVW 2017), which provide the pedestrian crossing annotations and dashcam clips, including the two sample clips in demo/. We used **Ultralytics YOLO** and its **ByteTrack** implementation for pedestrian detection and tracking, and **PyTorch**, **torchvision** and **ONNX Runtime** for training and deployment.
