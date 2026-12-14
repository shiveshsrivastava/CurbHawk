"""Export fine-tuned YOLO26n and mobile TrajFusionNet checkpoints to self-contained ONNX.

Also verifies exact PyTorch <-> ONNX Runtime numerical parity and measures CPU latency
for mobile deployment targets (e.g. Pixel 9 Pro XL / ONNX Runtime Mobile / NNAPI).

Example:
    PYTHONPATH=src .venv-track/bin/python -m pcp.export_mobile \
        --ckpt checkpoints/trajfusion_pie_jaad_horizon_mbv3.pt \
        --detector checkpoints/yolo26n_jaad.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from ultralytics import YOLO

from .model import TrajFusionNet


class _MobileTrajWrapper(nn.Module):
    def __init__(self, net: TrajFusionNet, cal_temp: float, cal_bias: float):
        super().__init__()
        self.net = net
        self.cal_temp = float(cal_temp)
        self.cal_bias = float(cal_bias)

    def forward(
        self,
        obs_boxes_norm: torch.Tensor,
        obs_flow: torch.Tensor,
        obs_nbr: torch.Tensor,
        roi_crops: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logit, pred = self.net.forward_mobile(obs_boxes_norm, obs_flow, obs_nbr, roi_crops)
        prob = torch.sigmoid(logit / self.cal_temp + self.cal_bias)
        return prob, pred


def _make_sample_inputs(cfg: dict, batch: int = 2) -> tuple[torch.Tensor, ...]:
    obs_len = int(cfg["obs_len"])
    # Monotonic valid normalized boxes inside [0.1, 0.9]
    base = torch.tensor([0.30, 0.35, 0.38, 0.65], dtype=torch.float32)
    step = torch.tensor([0.004, 0.0, 0.004, 0.0], dtype=torch.float32)
    obs = torch.stack([base + t * step for t in range(obs_len)], dim=0).unsqueeze(0).repeat(batch, 1, 1)
    flow = torch.zeros(batch, obs_len, 3, dtype=torch.float32)
    nbr = torch.zeros(batch, obs_len, 3, dtype=torch.float32)
    nbr[:, :, 1] = 1.0
    if cfg.get("use_visual", False):
        crops = torch.rand(batch, 3, 96, 96, dtype=torch.float32)
        return obs, flow, nbr, crops
    return obs, flow, nbr


def _bench_ort(sess: ort.InferenceSession, feed: dict[str, np.ndarray], warmup: int = 10, iters: int = 100) -> float:
    for _ in range(warmup):
        sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(iters):
        sess.run(None, feed)
    return (time.perf_counter() - t0) * 1000.0 / iters


def export_trajfusion_onnx(ckpt_path: Path, out_dir: Path) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    net = TrajFusionNet(**cfg, pretrained_vis=False).eval()
    net.load_state_dict(ckpt["state_dict"])
    wrapper = _MobileTrajWrapper(net, ckpt.get("cal_temp", 1.0), ckpt.get("cal_bias", 0.0)).eval()

    inputs = _make_sample_inputs(cfg, batch=2)
    use_vis = bool(cfg.get("use_visual", False))
    in_names = ["obs_boxes_norm", "obs_flow", "obs_nbr"] + (["roi_crops"] if use_vis else [])
    dyn = {n: {0: "batch"} for n in in_names}
    dyn["prob"] = {0: "batch"}
    dyn["pred_boxes_norm"] = {0: "batch"}

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"{ckpt_path.stem}.onnx"
    # Export with external data disabled so deployment ships a single portable .onnx file
    torch.onnx.export(
        wrapper,
        inputs,
        str(onnx_path),
        input_names=in_names,
        output_names=["prob", "pred_boxes_norm"],
        dynamic_axes=dyn,
        opset_version=18,
        dynamo=False,
    )
    model_onnx = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_onnx)
    # Re-save single-file if any external weights were written
    onnx.save_model(model_onnx, str(onnx_path), save_as_external_data=False)

    with torch.no_grad():
        pt_prob, pt_pred = wrapper(*inputs)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed = {n: t.numpy() for n, t in zip(in_names, inputs)}
    ort_prob, ort_pred = sess.run(None, feed)
    max_prob_diff = float(np.max(np.abs(pt_prob.numpy() - ort_prob)))
    max_pred_diff = float(np.max(np.abs(pt_pred.numpy() - ort_pred)))

    feed_b1 = {k: v[:1] for k, v in feed.items()}
    feed_b4 = {k: np.repeat(v[:1], 4, axis=0) for k, v in feed.items()}
    ms_b1 = _bench_ort(sess, feed_b1)
    ms_b4 = _bench_ort(sess, feed_b4)

    return {
        "onnx": str(onnx_path),
        "size_mb": round(onnx_path.stat().st_size / 1048576, 3),
        "vis_backbone": cfg.get("vis_backbone", "none" if not use_vis else "resnet18"),
        "thr": float(ckpt["thr"]),
        "thr_f05": float(ckpt.get("thr_f05", ckpt["thr"])),
        "max_prob_diff": max_prob_diff,
        "max_pred_diff": max_pred_diff,
        "cpu_ms_b1": round(ms_b1, 2),
        "cpu_ms_b4": round(ms_b4, 2),
    }


def export_detector_onnx(det_path: Path, out_dir: Path, imgsz: int = 640) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    y = YOLO(str(det_path))
    exported = Path(y.export(format="onnx", imgsz=imgsz, simplify=False, dynamic=False))
    dst = out_dir / f"{det_path.stem}_{imgsz}.onnx"
    if exported.resolve() != dst.resolve():
        shutil.move(str(exported), str(dst))
    onnx.checker.check_model(onnx.load(str(dst)))

    sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    dummy = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    cpu_ms = _bench_ort(sess, {in_name: dummy}, warmup=5, iters=30)
    return {
        "onnx": str(dst),
        "size_mb": round(dst.stat().st_size / 1048576, 3),
        "imgsz": imgsz,
        "cpu_ms_b1": round(cpu_ms, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path("checkpoints/trajfusion_pie_jaad_horizon_mbv3.pt"))
    ap.add_argument("--detector", type=Path, default=Path("checkpoints/yolo26n_jaad.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out-dir", type=Path, default=Path("export/mobile"))
    args = ap.parse_args()

    manifest = {
        "trajfusion": export_trajfusion_onnx(args.ckpt, args.out_dir),
        "detector": export_detector_onnx(args.detector, args.out_dir, imgsz=args.imgsz),
    }
    meta = args.out_dir / "manifest.json"
    meta.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()