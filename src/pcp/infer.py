"""Single-pass zero-lookahead streaming dashcam inference and ONNX export."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from ultralytics import YOLO

from .dataset import frame_bg_flow, neighbor_summary
from .model import TrajFusionNet, normalize_boxes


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
        cx, cy, h = 0.5 * float(b[0] + b[2]) / w, 0.5 * float(b[1] + b[3]) / h_img, max(float(b[3] - b[1]) / h_img, 1e-3)
        dcx = (cx - prev_cx_by_tid[tid][0]) / (max(frame_idx - prev_cx_by_tid[tid][1], 1) * h) if tid in prev_cx_by_tid else 0.0
        cur_feats[tid], next_prev[tid] = (cx, cy, h, dcx), (cx, frame_idx)
    peers = [(tid, *vals) for tid, vals in cur_feats.items()]
    return {tid: neighbor_summary(tid, *vals[:3], peers) for tid, vals in cur_feats.items()}, next_prev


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
        if self.cfg.get("use_speed"):
            raise ValueError("Checkpoints trained with --speed (OBD speed) are not supported in live video inference.")
        self.obs_len = int(self.cfg["obs_len"])
        self.use_context, self.use_visual = bool(self.cfg.get("use_context", False)), bool(self.cfg.get("use_visual", False))
        self.cal_temp, self.cal_bias = float(self.ckpt.get("cal_temp", 1.0)), float(self.ckpt.get("cal_bias", 0.0))
        self.thr = _resolve_threshold(self.ckpt, thr_override=thr_override, use_f05=use_f05)
        self.conf, self.min_h, self.smooth_k, self.ema = conf, min_h, max(1, smooth_k), ema

        self.model = TrajFusionNet(**self.cfg, pretrained_vis=False).to(self.device).eval()
        self.model.load_state_dict(self.ckpt["state_dict"])
        self.det = YOLO(detector)
        self._prev_gray: np.ndarray | None = None
        self._tracks: dict[int, _TrackBuffer] = {}
        self.total_tracks_seen = 0

    def _update_track_obs(self, tid: int, box: np.ndarray, frame_idx: int, cur_flow: tuple[float, float, float]) -> np.ndarray:
        st = self._tracks.get(tid)
        if st is None:
            self.total_tracks_seen += 1
            st = _TrackBuffer(
                frame_idx, deque(maxlen=self.smooth_k), deque(maxlen=self.obs_len),
                deque(maxlen=self.obs_len), deque(maxlen=self.obs_len),
            )
            self._tracks[tid] = st
        elif frame_idx != st.last_frame + 1:
            for q in (st.raw_hist, st.box_hist, st.flow_hist, st.nbr_hist):
                q.clear()
            st.ema = None
        st.last_frame = frame_idx
        st.raw_hist.append(box)
        sb = np.mean(st.raw_hist, axis=0, dtype=np.float32)
        st.box_hist.append(sb)
        st.flow_hist.append(cur_flow)
        return sb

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

        res = self.det.track(img_bgr, persist=True, classes=[0], conf=self.conf, tracker="bytetrack.yaml", verbose=False)[0]
        t2 = time.perf_counter()
        out.track_ms = (t2 - t1) * 1000.0

        if res.boxes.id is not None:
            prev_cx_map: dict[int, tuple[float, int]] = {}
            for tid, box in zip(res.boxes.id.int().tolist(), res.boxes.xyxy.cpu().numpy().astype(np.float32)):
                out.boxes[tid] = self._update_track_obs(tid, box, frame_idx, cur_flow)
                if self._tracks[tid].prev_cx is not None:
                    prev_cx_map[tid] = self._tracks[tid].prev_cx

            if self.use_context and out.boxes:
                nbr_vecs, next_prev = _frame_neighbors(out.boxes, prev_cx_map, frame_idx, (w_img, h_img))
                for tid, vec in nbr_vecs.items():
                    self._tracks[tid].nbr_hist.append(vec)
                    self._tracks[tid].prev_cx = next_prev[tid]

            ready_tids, win_boxes, win_flows, win_nbrs = [], [], [], []
            for tid, sb in out.boxes.items():
                st = self._tracks[tid]
                if len(st.box_hist) == self.obs_len and float(sb[3] - sb[1]) >= self.min_h:
                    ready_tids.append(tid)
                    win_boxes.append(np.stack(st.box_hist))
                    if self.use_context:
                        win_flows.append(list(st.flow_hist))
                        win_nbrs.append(np.stack(st.nbr_hist))

            if ready_tids:
                t3 = time.perf_counter()
                obs_t = normalize_boxes(torch.from_numpy(np.stack(win_boxes)).to(self.device), img_w=w_img, img_h=h_img)
                flow_t = torch.from_numpy(np.asarray(win_flows, dtype=np.float32)).to(self.device) if self.use_context else None
                nbr_t = torch.from_numpy(np.asarray(win_nbrs, dtype=np.float32)).to(self.device) if self.use_context else None
                imgs_t = None
                if self.use_visual:
                    rgb = cv2.cvtColor(cv2.resize(img_bgr, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                    imgs_t = (torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).to(self.device).float() / 255.0).unsqueeze(0).expand(len(ready_tids), -1, -1, -1)

                with torch.amp.autocast("cuda", enabled=(self.device == "cuda")):
                    logits, pb = self.model(obs_t, None, imgs_t, obs_flow=flow_t, obs_nbr=nbr_t)
                raw_p = torch.sigmoid(logits.float() / self.cal_temp + self.cal_bias).cpu().numpy()
                pb_arr = pb.float().cpu().numpy()
                for idx, tid in enumerate(ready_tids):
                    st, pf = self._tracks[tid], float(raw_p[idx])
                    st.ema = pf if (self.ema >= 1.0 or st.ema is None) else self.ema * pf + (1.0 - self.ema) * st.ema
                    out.probs[tid], out.pred_paths[tid] = st.ema, pb_arr[idx]
                out.model_ms = (time.perf_counter() - t3) * 1000.0

        ttl = max(self.obs_len * 4, 60)
        for tid in [k for k, st in self._tracks.items() if frame_idx - st.last_frame > ttl]:
            del self._tracks[tid]
        return out


def _resolve_threshold(ckpt: dict, thr_override: float | None = None, use_f05: bool = False) -> float:
    if thr_override is not None:
        return float(thr_override)
    return float(ckpt.get("thr_f05", ckpt["thr"]) if use_f05 else ckpt["thr"])


def _state_label(p: float, thr: float) -> str:
    return "CROSS" if p >= thr else ("WATCH" if p >= 0.65 * thr else "SAFE")


def _color(p: float) -> tuple[int, int, int]:
    return (0, int(255 * min(1.0, 2.0 * (1.0 - p))), int(255 * min(1.0, 2.0 * p)))


def _draw_annotations(frame_out: np.ndarray, step_res: FrameStepResult, sx: float, sy: float, min_h: float, thr: float):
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
        cv2.putText(frame_out, f"id{tid} {_state_label(p, thr)} {p:.2f}", (x1, max(y1 - 6, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)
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
    s = str(video)
    if isinstance(video, int) or s.isdigit():
        return cv2.VideoCapture(int(s)), f"cam{s}", True
    return cv2.VideoCapture(s), Path(s).stem, s.startswith(("rtsp://", "rtmp://", "http://", "https://"))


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
    predictor = OnlinePredictor(ckpt_path, detector, conf, min_h, ema=ema, thr_override=thr_override, use_f05=use_f05)
    cap, stem, is_live = _open_source(video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fps = 30.0 if (fps <= 1.0 or fps > 120.0) else fps
    start_f = 0 if is_live else int(start_s * fps)
    if start_f > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    max_frames = int(seconds * fps) if seconds > 0 else None

    out_path = out_path or Path(f"results/{stem}_{start_f}_infer.mp4")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".raw.mp4")

    vw, sx, sy, all_probs, frames_done = None, 1.0, 1.0, [], 0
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
            step_res = predictor.step(img, start_f + frames_done)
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
        if shutil.which("ffmpeg"):
            try:
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(out_path)], check=True)
                tmp.unlink()
            except subprocess.CalledProcessError:
                print(f"warning: ffmpeg transcode failed, keeping raw mp4v output at {out_path}")
                shutil.move(str(tmp), str(out_path))
        else:
            print(f"warning: ffmpeg not found, saving raw mp4v output to {out_path}")
            shutil.move(str(tmp), str(out_path))

    pv, denom = np.asarray(all_probs, dtype=np.float32), max(frames_done, 1)
    stats = {
        "tracks": predictor.total_tracks_seen, "predictions": int(len(pv)), "frames": frames_done,
        "threshold": predictor.thr, "share_above_threshold": float((pv >= predictor.thr).mean()) if len(pv) else None,
        "streaming_fps": round(frames_done / loop_s, 2),
        "avg_ms_per_frame": {
            "total": round(loop_s * 1000.0 / denom, 2), "flow": round(flow_ms_sum / denom, 2),
            "track": round(track_ms_sum / denom, 2), "model": round(model_ms_sum / denom, 2), "render": round(render_ms_sum / denom, 2),
        },
    }
    out_path.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    print(f"wrote {out_path}: {stats}")


class _MobileTrajWrapper(nn.Module):
    def __init__(self, net: TrajFusionNet, cal_temp: float, cal_bias: float):
        super().__init__()
        self.net, self.cal_temp, self.cal_bias = net, float(cal_temp), float(cal_bias)

    def forward(self, obs_boxes_norm: torch.Tensor, obs_flow: torch.Tensor, obs_nbr: torch.Tensor, roi_crops: torch.Tensor | None = None):
        logit, pred = self.net.forward_mobile(obs_boxes_norm, obs_flow, obs_nbr, roi_crops)
        return torch.sigmoid(logit / self.cal_temp + self.cal_bias), pred


def _ort_cpu_ms(sess, feed: dict[str, np.ndarray], iters: int) -> float:
    for _ in range(5):
        sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(iters):
        sess.run(None, feed)
    return round((time.perf_counter() - t0) * 1000.0 / iters, 2)


def export_trajfusion_onnx(ckpt_path: Path, out_dir: Path = Path("export/mobile")) -> dict:
    """Export TrajFusionNet to single-file ONNX and verify PyTorch parity + ORT CPU latency."""
    import onnx
    import onnxruntime as ort

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    net = TrajFusionNet(**cfg, pretrained_vis=False).eval()
    net.load_state_dict(ckpt["state_dict"])
    wrapper = _MobileTrajWrapper(net, ckpt.get("cal_temp", 1.0), ckpt.get("cal_bias", 0.0)).eval()

    obs_len = int(cfg["obs_len"])
    base = torch.tensor([0.30, 0.35, 0.38, 0.65], dtype=torch.float32)
    step = torch.tensor([0.004, 0.0, 0.004, 0.0], dtype=torch.float32)
    obs = torch.stack([base + t * step for t in range(obs_len)], dim=0).unsqueeze(0).repeat(2, 1, 1)
    flow = torch.zeros(2, obs_len, 3, dtype=torch.float32)
    nbr = torch.zeros(2, obs_len, 3, dtype=torch.float32)
    nbr[:, :, 1] = 1.0
    use_vis = bool(cfg.get("use_visual", False))
    inputs = (obs, flow, nbr, torch.rand(2, 3, 96, 96)) if use_vis else (obs, flow, nbr)
    in_names = ["obs_boxes_norm", "obs_flow", "obs_nbr"] + (["roi_crops"] if use_vis else [])
    b_dim = torch.export.Dim("batch", min=1, max=256)

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"{ckpt_path.stem}.onnx"
    torch.onnx.export(wrapper, inputs, str(onnx_path), input_names=in_names, output_names=["prob", "pred_boxes_norm"], dynamic_shapes=tuple({0: b_dim} for _ in inputs), dynamo=True)
    model_onnx = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_onnx)
    onnx.save_model(model_onnx, str(onnx_path), save_as_external_data=False)

    with torch.no_grad():
        pt_prob, pt_pred = wrapper(*inputs)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed = {n: t.numpy() for n, t in zip(in_names, inputs)}
    ort_prob, ort_pred = sess.run(None, feed)
    return {
        "onnx": str(onnx_path), "size_mb": round(onnx_path.stat().st_size / 1048576, 3),
        "vis_backbone": cfg.get("vis_backbone", "none" if not use_vis else "resnet18"),
        "thr": float(ckpt["thr"]), "thr_f05": float(ckpt.get("thr_f05", ckpt["thr"])),
        "max_prob_diff": float(np.max(np.abs(pt_prob.numpy() - ort_prob))),
        "max_pred_diff": float(np.max(np.abs(pt_pred.numpy() - ort_pred))),
        "cpu_ms_b1": _ort_cpu_ms(sess, {k: v[:1] for k, v in feed.items()}, 100),
        "cpu_ms_b4": _ort_cpu_ms(sess, {k: np.repeat(v[:1], 4, axis=0) for k, v in feed.items()}, 100),
    }


def export_detector_onnx(det_path: Path, out_dir: Path = Path("export/mobile"), imgsz: int = 640) -> dict:
    """Export YOLO detector to static ONNX and measure ORT CPU latency."""
    import onnx
    import onnxruntime as ort

    out_dir.mkdir(parents=True, exist_ok=True)
    exported = Path(YOLO(str(det_path)).export(format="onnx", imgsz=imgsz, simplify=False, dynamic=False))
    dst = out_dir / f"{det_path.stem}_{imgsz}.onnx"
    if exported.resolve() != dst.resolve():
        shutil.move(str(exported), str(dst))
    onnx.checker.check_model(onnx.load(str(dst)))
    sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    return {
        "onnx": str(dst), "size_mb": round(dst.stat().st_size / 1048576, 3), "imgsz": imgsz,
        "cpu_ms_b1": _ort_cpu_ms(sess, {sess.get_inputs()[0].name: np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)}, 30),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--detector", default="yolo11m.pt")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--min-h", type=float, default=45.0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--ema", type=float, default=0.35)
    ap.add_argument("--thr", type=float, default=None)
    ap.add_argument("--f05", action="store_true")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()
    if args.export:
        out_dir = args.out or Path("export/mobile")
        manifest = {"trajfusion": export_trajfusion_onnx(args.ckpt, out_dir), "detector": export_detector_onnx(Path(args.detector), out_dir, imgsz=args.imgsz)}
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(json.dumps(manifest, indent=2))
        return
    if not args.video:
        ap.error("video is required unless --export is set")
    run_inference(args.video, args.ckpt, args.start, args.seconds, args.detector, args.conf, args.min_h, args.out, ema=args.ema, thr_override=args.thr, use_f05=args.f05)


if __name__ == "__main__":
    main()
