"""Fast dashcam video inference from a saved TrajFusionNet checkpoint.

Never retrains at inference time. Uses YOLO11 + ByteTrack for person tracking and
batched TrajFusionNet inference for crossing probability + predicted future path.

Example:
    PYTHONPATH=src .venv-track/bin/python -m pcp.infer data/video/set03/video_0015.mp4 \
        --ckpt checkpoints/trajfusion_pie_jaad_horizon.pt --start 140 --seconds 30 --f05
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from .dataset import Track, _build_neighbor_lookup, _track_neighbor_features, frame_bg_flow
from .features import normalize_boxes
from .model import TrajFusionNet


def _smooth_boxes(boxes: np.ndarray, k: int = 5) -> np.ndarray:
    if k <= 1 or len(boxes) < 2:
        return boxes
    out = np.empty_like(boxes)
    for j in range(len(boxes)):
        lo, hi = max(0, j - k // 2), min(len(boxes), j + k // 2 + 1)
        out[j] = boxes[lo:hi].mean(0)
    return out


def _track_people(video: Path, start_f: int, n_frames: int, detector: str, conf: float):
    det = YOLO(detector)
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    tracks = defaultdict(lambda: ([], []))
    flow_by_frame: dict[int, tuple[float, float, float]] = {}
    prev_g = None
    for i in range(n_frames):
        ok, img = cap.read()
        if not ok:
            break
        f = start_f + i
        prev_g, tx, ty, sc = frame_bg_flow(prev_g, img)
        flow_by_frame[f] = (tx, ty, sc)
        res = det.track(img, persist=True, classes=[0], conf=conf, tracker="bytetrack.yaml", verbose=False)[0]
        if res.boxes.id is None:
            continue
        for tid, box in zip(res.boxes.id.int().tolist(), res.boxes.xyxy.cpu().numpy()):
            tracks[tid][0].append(f)
            tracks[tid][1].append(box)
    cap.release()
    tr = {k: (np.asarray(fr, np.int32), np.asarray(bx, np.float32)) for k, (fr, bx) in tracks.items()}
    return tr, flow_by_frame


def _smooth_probs(keys: list[tuple[int, int]], raw_probs: np.ndarray, alpha: float = 0.35) -> dict[tuple[int, int], float]:
    """Causal per-track EMA over consecutive-frame probabilities to suppress flicker."""
    out: dict[tuple[int, int], float] = {}
    prev_tid, prev_f, ema = None, -1, 0.0
    for (tid, f), p in zip(keys, raw_probs):
        pf = float(p)
        if alpha >= 1.0 or tid != prev_tid or f != prev_f + 1:
            ema = pf
        else:
            ema = alpha * pf + (1.0 - alpha) * ema
        out[(tid, f)] = ema
        prev_tid, prev_f = tid, f
    return out


def _resolve_threshold(ckpt: dict, thr_override: float | None = None, use_f05: bool = False) -> float:
    if thr_override is not None:
        return float(thr_override)
    if use_f05:
        return float(ckpt.get("thr_f05", ckpt["thr"]))
    return float(ckpt["thr"])


def _color(p: float) -> tuple[int, int, int]:
    return (0, int(255 * min(1.0, 2.0 * (1.0 - p))), int(255 * min(1.0, 2.0 * p)))


@torch.no_grad()
def run_inference(
    video: Path,
    ckpt_path: Path,
    start_s: float = 0.0,
    seconds: float = 30.0,
    detector: str = "yolo11m.pt",
    conf: float = 0.4,
    min_h: float = 45.0,
    out_path: Path | None = None,
    width: int = 1280,
    ema: float = 0.35,
    thr_override: float | None = None,
    use_f05: bool = False,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["cfg"]
    obs_len = cfg["obs_len"]
    thr = _resolve_threshold(ckpt, thr_override=thr_override, use_f05=use_f05)

    model = TrajFusionNet(**cfg).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    start_f = int(start_s * fps)
    n_frames = int(seconds * fps)
    tracks, flow_by_frame = _track_people(video, start_f, n_frames, detector, conf)

    smoothed = {tid: (fr, _smooth_boxes(bx, 5)) for tid, (fr, bx) in tracks.items()}
    use_ctx = bool(cfg.get("use_context", False))
    nbr_by_tid: dict[int, np.ndarray] = {}
    if use_ctx and smoothed:
        tmp_tracks = {
            tid: Track("infer", "test", "vid", "", str(tid), fr, sb,
                       np.zeros(len(fr), np.int8), -1, -1, np.zeros(len(fr), np.int8))
            for tid, (fr, sb) in smoothed.items()
        }
        by_vf = _build_neighbor_lookup(list(tmp_tracks.values()), img_wh=(W, H))
        nbr_by_tid = {tid: _track_neighbor_features(tr, by_vf, img_wh=(W, H)) for tid, tr in tmp_tracks.items()}

    keys, win_boxes, win_flows, win_nbrs = [], [], [], []
    for tid, (fr, sb) in smoothed.items():
        for j in range(obs_len - 1, len(fr)):
            if int(fr[j] - fr[j - obs_len + 1]) == obs_len - 1 and float(sb[j, 3] - sb[j, 1]) >= min_h:
                keys.append((tid, int(fr[j])))
                win_boxes.append(sb[j - obs_len + 1 : j + 1])
                if use_ctx:
                    win_flows.append([flow_by_frame.get(int(f), (0.0, 0.0, 0.0)) for f in fr[j - obs_len + 1 : j + 1]])
                    win_nbrs.append(nbr_by_tid[tid][j - obs_len + 1 : j + 1])

    probs, pred_paths = {}, {}
    if keys:
        obs_t = normalize_boxes(torch.from_numpy(np.stack(win_boxes)), img_w=W, img_h=H).to(device)
        flow_t = torch.from_numpy(np.asarray(win_flows, dtype=np.float32)).to(device) if use_ctx else None
        nbr_t = torch.from_numpy(np.asarray(win_nbrs, dtype=np.float32)).to(device) if use_ctx else None
        cal_temp = float(ckpt.get("cal_temp", 1.0))
        cal_bias = float(ckpt.get("cal_bias", 0.0))
        frame_imgs: dict[int, torch.Tensor] = {}
        if cfg["use_visual"]:
            need_frames = {f for _, f in keys}
            cap = cv2.VideoCapture(str(video))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
            for i in range(n_frames):
                ok, bgr = cap.read()
                if not ok:
                    break
                f = start_f + i
                if f in need_frames:
                    rgb = cv2.cvtColor(cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                    frame_imgs[f] = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
            cap.release()

        p_list, f_list = [], []
        for i in range(0, len(keys), 256):
            im = (
                torch.stack([frame_imgs[f] for _, f in keys[i : i + 256]]).to(device).float() / 255.0
                if cfg["use_visual"] else None
            )
            fl = flow_t[i : i + 256] if flow_t is not None else None
            nb = nbr_t[i : i + 256] if nbr_t is not None else None
            logit, pb = model(obs_t[i : i + 256], None, im, obs_flow=fl, obs_nbr=nb)
            p_list.append(torch.sigmoid(logit / cal_temp + cal_bias).cpu().numpy())
            f_list.append(pb.cpu().numpy())
        p_arr = np.concatenate(p_list)
        pb_arr = np.concatenate(f_list)
        probs = _smooth_probs(keys, p_arr, alpha=ema)
        for k, pbi in zip(keys, pb_arr):
            pred_paths[k] = pbi

    by_frame = defaultdict(list)
    for tid, (fr, sb) in smoothed.items():
        for f, b in zip(fr, sb):
            by_frame[int(f)].append((tid, b))

    out_path = out_path or Path(f"results/{video.stem}_{start_f}_infer.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".raw.mp4")
    out_h = int(round(H * width / W / 2)) * 2
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, out_h))
    sx, sy = width / W, out_h / H

    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    for i in range(n_frames):
        ok, img = cap.read()
        if not ok:
            break
        f = start_f + i
        frame_out = cv2.resize(img, (width, out_h), interpolation=cv2.INTER_AREA)
        for tid, b in by_frame.get(f, []):
            x1, y1, x2, y2 = int(b[0] * sx), int(b[1] * sy), int(b[2] * sx), int(b[3] * sy)
            p = probs.get((tid, f))
            if p is None:
                if b[3] - b[1] >= min_h:
                    cv2.rectangle(frame_out, (x1, y1), (x2, y2), (160, 160, 160), 1)
                continue
            col = _color(p)
            cv2.rectangle(frame_out, (x1, y1), (x2, y2), col, 3 if p >= thr else 2)
            cv2.putText(frame_out, f"id{tid} {p:.2f}", (x1, max(y1 - 6, 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
            # Draw predicted future path centers anchored at current box center
            pb = pred_paths[(tid, f)]
            pts = [(int(0.5 * (x1 + x2)), int(0.5 * (y1 + y2)))] + [
                (int(0.5 * (pb[idx, 0] + pb[idx, 2]) * width), int(0.5 * (pb[idx, 1] + pb[idx, 3]) * out_h))
                for idx in (4, 9, 14, 19, 24, len(pb) - 1) if idx < len(pb)
            ]
            for p0, p1 in zip(pts[:-1], pts[1:]):
                cv2.line(frame_out, p0, p1, col, 2)
            if len(pts) > 1:
                cv2.circle(frame_out, pts[-1], 4, col, -1)
        vw.write(frame_out)
    vw.release()
    cap.release()

    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(out_path)],
        check=True,
    )
    tmp.unlink()

    pv = np.array(list(probs.values())) if probs else np.zeros(0)
    stats = {
        "tracks": len(tracks),
        "predictions": len(probs),
        "threshold": thr,
        "share_above_threshold": float((pv >= thr).mean()) if len(pv) else None,
    }
    out_path.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    print(f"wrote {out_path}: {stats}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--detector", default="yolo11m.pt")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--min-h", type=float, default=45.0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--ema", type=float, default=0.35, help="causal prob EMA alpha (1.0 disables smoothing)")
    ap.add_argument("--thr", type=float, default=None, help="override checkpoint decision threshold")
    ap.add_argument("--f05", action="store_true", help="use checkpoint val F0.5 threshold for higher precision")
    args = ap.parse_args()
    run_inference(
        args.video, args.ckpt, args.start, args.seconds, args.detector,
        args.conf, args.min_h, args.out, ema=args.ema, thr_override=args.thr, use_f05=args.f05,
    )


if __name__ == "__main__":
    main()
