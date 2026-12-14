"""Single-pass zero-lookahead streaming dashcam inference from a TrajFusionNet checkpoint.

Never retrains at inference time. Uses YOLO11 + ByteTrack for person tracking, causal box
smoothing, 3-DOF affine background flow compensation, and TrajFusionNet in a single online
pass (supporting video files, webcams, and RTSP streams).

Example:
    PYTHONPATH=src .venv-track/bin/python -m pcp.infer data/video/set03/video_0015.mp4 \
        --ckpt checkpoints/trajfusion_pie_jaad_horizon_vis.pt --start 140 --seconds 30 --f05
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from .dataset import frame_bg_flow
from .features import normalize_boxes
from .model import TrajFusionNet


def _smooth_boxes(boxes: np.ndarray, k: int = 5, causal: bool = True) -> np.ndarray:
    """Smooth (T, 4) boxes with causal (zero-lookahead) or centered moving average."""
    if k <= 1 or len(boxes) < 2:
        return boxes
    out = np.empty_like(boxes)
    for j in range(len(boxes)):
        if causal:
            lo, hi = max(0, j - k + 1), j + 1
        else:
            lo, hi = max(0, j - k // 2), min(len(boxes), j + k // 2 + 1)
        out[j] = boxes[lo:hi].mean(0)
    return out


def _frame_neighbors(
    boxes_by_tid: dict[int, np.ndarray],
    prev_cx_by_tid: dict[int, tuple[float, int]],
    frame_idx: int,
    img_wh: tuple[int, int],
) -> tuple[dict[int, np.ndarray], dict[int, tuple[float, int]]]:
    """Compute causal per-frame 3-D neighbor context [density, min_dist, group_dx] for active tracks."""
    w, h_img = img_wh
    cur_feats: dict[int, tuple[float, float, float, float]] = {}
    next_prev: dict[int, tuple[float, int]] = {}
    for tid, b in boxes_by_tid.items():
        cx = 0.5 * float(b[0] + b[2]) / w
        cy = 0.5 * float(b[1] + b[3]) / h_img
        h = max(float(b[3] - b[1]) / h_img, 1e-3)
        dcx = 0.0
        if tid in prev_cx_by_tid:
            pcx, pf = prev_cx_by_tid[tid]
            dt = max(frame_idx - pf, 1)
            dcx = (cx - pcx) / (dt * h)
        cur_feats[tid] = (cx, cy, h, dcx)
        next_prev[tid] = (cx, frame_idx)

    out: dict[int, np.ndarray] = {}
    for tid, (cxi, cyi, hi, _) in cur_feats.items():
        vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if len(cur_feats) > 1:
            dists, dxs = [], []
            cnt = 0
            for pid, (px, py, _, pdx) in cur_feats.items():
                if pid == tid:
                    continue
                d = float(np.hypot(px - cxi, py - cyi)) / hi
                dists.append(d)
                if d <= 3.5:
                    cnt += 1
                    dxs.append(pdx)
            if dists:
                vec[0] = min(cnt, 5) / 5.0
                vec[1] = min(min(dists), 5.0) / 5.0
                if dxs:
                    vec[2] = float(np.tanh(np.mean(dxs) * 4.0))
        out[tid] = vec
    return out, next_prev


@dataclass
class _TrackBuffer:
    last_frame: int
    raw_hist: deque[np.ndarray]
    box_hist: deque[np.ndarray]
    flow_hist: deque[tuple[float, float, float]]
    nbr_hist: deque[np.ndarray]
    ema: float | None = None
    prev_cx: tuple[float, int] | None = None


@dataclass
class FrameStepResult:
    frame_idx: int
    boxes: dict[int, np.ndarray] = field(default_factory=dict)
    probs: dict[int, float] = field(default_factory=dict)
    pred_paths: dict[int, np.ndarray] = field(default_factory=dict)
    flow_ms: float = 0.0
    track_ms: float = 0.0
    model_ms: float = 0.0


class OnlinePredictor:
    """Zero-lookahead per-frame tracker + TrajFusionNet predictor."""

    def __init__(
        self,
        ckpt_path: Path,
        detector: str = "yolo11m.pt",
        conf: float = 0.4,
        min_h: float = 45.0,
        smooth_k: int = 5,
        ema: float = 0.35,
        thr_override: float | None = None,
        use_f05: bool = False,
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.cfg = self.ckpt["cfg"]
        self.obs_len = int(self.cfg["obs_len"])
        self.use_context = bool(self.cfg.get("use_context", False))
        self.use_visual = bool(self.cfg.get("use_visual", False))
        self.cal_temp = float(self.ckpt.get("cal_temp", 1.0))
        self.cal_bias = float(self.ckpt.get("cal_bias", 0.0))
        self.thr = _resolve_threshold(self.ckpt, thr_override=thr_override, use_f05=use_f05)

        self.conf = conf
        self.min_h = min_h
        self.smooth_k = max(1, smooth_k)
        self.ema = ema

        self.model = TrajFusionNet(**self.cfg).to(self.device).eval()
        self.model.load_state_dict(self.ckpt["state_dict"])
        self.det = YOLO(detector)

        self._prev_gray: np.ndarray | None = None
        self._tracks: dict[int, _TrackBuffer] = {}
        self.total_tracks_seen = 0

    def _prune_stale(self, frame_idx: int):
        ttl = max(self.obs_len * 4, 60)
        stale = [tid for tid, st in self._tracks.items() if frame_idx - st.last_frame > ttl]
        for tid in stale:
            del self._tracks[tid]

    @torch.no_grad()
    def step(self, img_bgr: np.ndarray, frame_idx: int) -> FrameStepResult:
        h_img, w_img = img_bgr.shape[:2]
        out = FrameStepResult(frame_idx=frame_idx)

        t0 = time.perf_counter()
        if self.use_context:
            self._prev_gray, tx, ty, sc = frame_bg_flow(self._prev_gray, img_bgr)
            cur_flow = (tx, ty, sc)
        else:
            cur_flow = (0.0, 0.0, 0.0)
        t1 = time.perf_counter()
        out.flow_ms = (t1 - t0) * 1000.0

        res = self.det.track(
            img_bgr, persist=True, classes=[0], conf=self.conf, tracker="bytetrack.yaml", verbose=False
        )[0]
        t2 = time.perf_counter()
        out.track_ms = (t2 - t1) * 1000.0

        if res.boxes.id is not None:
            tids = res.boxes.id.int().tolist()
            raw_boxes = res.boxes.xyxy.cpu().numpy().astype(np.float32)
            prev_cx_map: dict[int, tuple[float, int]] = {}
            for tid, box in zip(tids, raw_boxes):
                st = self._tracks.get(tid)
                if st is None:
                    self.total_tracks_seen += 1
                    st = _TrackBuffer(
                        last_frame=frame_idx,
                        raw_hist=deque(maxlen=self.smooth_k),
                        box_hist=deque(maxlen=self.obs_len),
                        flow_hist=deque(maxlen=self.obs_len),
                        nbr_hist=deque(maxlen=self.obs_len),
                    )
                    self._tracks[tid] = st
                elif frame_idx != st.last_frame + 1:
                    # Frame gap: reset causal windows so EMA & trajectories stay contiguous
                    st.raw_hist.clear()
                    st.box_hist.clear()
                    st.flow_hist.clear()
                    st.nbr_hist.clear()
                    st.ema = None
                st.last_frame = frame_idx
                st.raw_hist.append(box)
                sb = np.mean(st.raw_hist, axis=0, dtype=np.float32)
                st.box_hist.append(sb)
                st.flow_hist.append(cur_flow)
                out.boxes[tid] = sb
                if st.prev_cx is not None:
                    prev_cx_map[tid] = st.prev_cx

            if self.use_context and out.boxes:
                nbr_vecs, next_prev = _frame_neighbors(out.boxes, prev_cx_map, frame_idx, (w_img, h_img))
                for tid, vec in nbr_vecs.items():
                    self._tracks[tid].nbr_hist.append(vec)
                    self._tracks[tid].prev_cx = next_prev[tid]

            ready_tids, win_boxes, win_flows, win_nbrs = [], [], [], []
            for tid in out.boxes:
                st = self._tracks[tid]
                sb = out.boxes[tid]
                if len(st.box_hist) == self.obs_len and float(sb[3] - sb[1]) >= self.min_h:
                    ready_tids.append(tid)
                    win_boxes.append(np.stack(st.box_hist))
                    if self.use_context:
                        win_flows.append(list(st.flow_hist))
                        win_nbrs.append(np.stack(st.nbr_hist))

            if ready_tids:
                t3 = time.perf_counter()
                obs_t = normalize_boxes(
                    torch.from_numpy(np.stack(win_boxes)).to(self.device), img_w=w_img, img_h=h_img
                )
                flow_t = (
                    torch.from_numpy(np.asarray(win_flows, dtype=np.float32)).to(self.device)
                    if self.use_context else None
                )
                nbr_t = (
                    torch.from_numpy(np.asarray(win_nbrs, dtype=np.float32)).to(self.device)
                    if self.use_context else None
                )
                imgs_t = None
                if self.use_visual:
                    rgb = cv2.cvtColor(cv2.resize(img_bgr, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                    one_img = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).to(self.device).float() / 255.0
                    imgs_t = one_img.unsqueeze(0).expand(len(ready_tids), -1, -1, -1)

                with torch.amp.autocast("cuda", enabled=(self.device == "cuda")):
                    logits, pb = self.model(obs_t, None, imgs_t, obs_flow=flow_t, obs_nbr=nbr_t)
                raw_p = torch.sigmoid(logits.float() / self.cal_temp + self.cal_bias).cpu().numpy()
                pb_arr = pb.float().cpu().numpy()
                for idx, tid in enumerate(ready_tids):
                    st = self._tracks[tid]
                    pf = float(raw_p[idx])
                    st.ema = pf if (self.ema >= 1.0 or st.ema is None) else self.ema * pf + (1.0 - self.ema) * st.ema
                    out.probs[tid] = st.ema
                    out.pred_paths[tid] = pb_arr[idx]
                out.model_ms = (time.perf_counter() - t3) * 1000.0

        self._prune_stale(frame_idx)
        return out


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


def _draw_annotations(
    frame_out: np.ndarray,
    step_res: FrameStepResult,
    sx: float,
    sy: float,
    min_h: float,
    thr: float,
):
    out_h, width = frame_out.shape[:2]
    for tid, b in step_res.boxes.items():
        x1, y1, x2, y2 = int(b[0] * sx), int(b[1] * sy), int(b[2] * sx), int(b[3] * sy)
        p = step_res.probs.get(tid)
        if p is None:
            if float(b[3] - b[1]) >= min_h:
                cv2.rectangle(frame_out, (x1, y1), (x2, y2), (160, 160, 160), 1)
            continue
        col = _color(p)
        cv2.rectangle(frame_out, (x1, y1), (x2, y2), col, 3 if p >= thr else 2)
        cv2.putText(frame_out, f"id{tid} {p:.2f}", (x1, max(y1 - 6, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
        pb = step_res.pred_paths[tid]
        pts = [(int(0.5 * (x1 + x2)), int(0.5 * (y1 + y2)))] + [
            (int(0.5 * (pb[idx, 0] + pb[idx, 2]) * width), int(0.5 * (pb[idx, 1] + pb[idx, 3]) * out_h))
            for idx in (4, 9, 14, 19, 24, len(pb) - 1) if idx < len(pb)
        ]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            cv2.line(frame_out, p0, p1, col, 2)
        if len(pts) > 1:
            cv2.circle(frame_out, pts[-1], 4, col, -1)


def _open_source(video: Path | str | int) -> tuple[cv2.VideoCapture, str, bool]:
    src_str = str(video)
    if isinstance(video, int) or src_str.isdigit():
        return cv2.VideoCapture(int(src_str)), f"cam{src_str}", True
    is_live = src_str.startswith(("rtsp://", "rtmp://", "http://", "https://"))
    return cv2.VideoCapture(src_str), Path(src_str).stem, is_live


def run_inference(
    video: Path | str | int,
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
    predictor = OnlinePredictor(
        ckpt_path=ckpt_path,
        detector=detector,
        conf=conf,
        min_h=min_h,
        ema=ema,
        thr_override=thr_override,
        use_f05=use_f05,
    )

    cap, stem, is_live = _open_source(video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 1.0 or fps > 120.0:
        fps = 30.0
    start_f = 0 if is_live else int(start_s * fps)
    if start_f > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    max_frames = int(seconds * fps) if seconds > 0 else None

    out_path = out_path or Path(f"results/{stem}_{start_f}_infer.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".raw.mp4")

    vw: cv2.VideoWriter | None = None
    sx = sy = 1.0
    all_probs: list[float] = []
    frames_done = 0
    flow_ms_sum = track_ms_sum = model_ms_sum = render_ms_sum = 0.0
    t_loop0 = time.perf_counter()

    try:
        while max_frames is None or frames_done < max_frames:
            ok, img = cap.read()
            if not ok:
                break
            H, W = img.shape[:2]
            if vw is None:
                out_h = int(round(H * width / W / 2)) * 2
                vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, out_h))
                sx, sy = width / W, out_h / H

            f = start_f + frames_done
            step_res = predictor.step(img, f)
            all_probs.extend(step_res.probs.values())

            tr0 = time.perf_counter()
            frame_out = cv2.resize(img, (width, out_h), interpolation=cv2.INTER_AREA)
            _draw_annotations(frame_out, step_res, sx, sy, min_h, predictor.thr)
            vw.write(frame_out)
            render_ms_sum += (time.perf_counter() - tr0) * 1000.0

            flow_ms_sum += step_res.flow_ms
            track_ms_sum += step_res.track_ms
            model_ms_sum += step_res.model_ms
            frames_done += 1
    finally:
        if vw is not None:
            vw.release()
        cap.release()

    loop_s = max(time.perf_counter() - t_loop0, 1e-6)
    if tmp.exists():
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(out_path)],
            check=True,
        )
        tmp.unlink()

    pv = np.asarray(all_probs, dtype=np.float32)
    denom = max(frames_done, 1)
    stats = {
        "tracks": predictor.total_tracks_seen,
        "predictions": int(len(pv)),
        "frames": frames_done,
        "threshold": predictor.thr,
        "share_above_threshold": float((pv >= predictor.thr).mean()) if len(pv) else None,
        "streaming_fps": round(frames_done / loop_s, 2),
        "avg_ms_per_frame": {
            "total": round(loop_s * 1000.0 / denom, 2),
            "flow": round(flow_ms_sum / denom, 2),
            "track": round(track_ms_sum / denom, 2),
            "model": round(model_ms_sum / denom, 2),
            "render": round(render_ms_sum / denom, 2),
        },
    }
    out_path.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    print(f"wrote {out_path}: {stats}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="Video file path, camera index (e.g. 0), or stream URL")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=30.0, help="Seconds to process (<=0 runs full stream)")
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
