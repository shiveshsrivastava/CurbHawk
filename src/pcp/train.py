"""Unified, fast training & evaluation for TrajFusionNet.

Examples:
    # Benchmark mode (PIE + JAAD, SAM-only, ~10 s)
    PYTHONPATH=src .venv-track/bin/python -m pcp.train --datasets pie jaad --sampling tte

    # Live-video horizon mode with VAM visual branch
    PYTHONPATH=src .venv-track/bin/python -m pcp.train --datasets pie jaad --sampling horizon --visual
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, fbeta_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO

from .dataset import IMG_H, IMG_W, SampleBatch, Track, build_samples, ensure_frame_cache, load_bg_flow, load_tracks
from .model import TrajFusionNet, normalize_boxes, vis_feat_channels


class WindowDataset(Dataset):
    def __init__(
        self,
        batch: SampleBatch,
        speed_mean: float = 0.0,
        speed_std: float = 1.0,
        frame_cache: Path | None = None,
        feat_file: Path | None = None,
        vis_ch: int = 256,
    ):
        self.obs_boxes = normalize_boxes(torch.from_numpy(batch.obs_boxes))
        self.fut_boxes = normalize_boxes(torch.from_numpy(batch.fut_boxes))
        self.fut_mask = torch.from_numpy(batch.fut_mask)
        sp = (batch.obs_speed - speed_mean) / max(speed_std, 1e-6)
        self.obs_speed = torch.from_numpy(sp).float()
        fl = batch.obs_flow if batch.obs_flow is not None else np.zeros((*batch.obs_boxes.shape[:2], 3), np.float32)
        nb = batch.obs_nbr if batch.obs_nbr is not None else np.zeros((*batch.obs_boxes.shape[:2], 3), np.float32)
        self.obs_flow = torch.from_numpy(fl).float()
        self.obs_nbr = torch.from_numpy(nb).float()
        self.label = torch.from_numpy(batch.label).float()
        self.frame_cache = frame_cache
        self.vkeys = batch.video_key
        self.end_frames = batch.end_frame
        self.vis_feats = (
            np.memmap(feat_file, dtype=np.float16, mode="r", shape=(len(batch), vis_ch, 6, 6))
            if feat_file is not None and len(batch) > 0 else None
        )

    def __len__(self) -> int:
        return len(self.label)

    def __getitem__(self, idx: int):
        item = (
            self.obs_boxes[idx], self.fut_boxes[idx], self.fut_mask[idx],
            self.obs_speed[idx], self.obs_flow[idx], self.obs_nbr[idx], self.label[idx],
        )
        if self.vis_feats is not None:
            return (*item, torch.from_numpy(np.array(self.vis_feats[idx])))
        if self.frame_cache is None:
            return item
        p = self.frame_cache / self.vkeys[idx] / f"{int(self.end_frames[idx]):06d}.jpg"
        bgr = cv2.imread(str(p))
        if bgr is None:
            img = torch.zeros(3, 180, 320, dtype=torch.uint8)
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        return (*item, img)


def _split_feat_path(feat_cache: Path, name: str, sb: SampleBatch, vis_backbone: str = "resnet18") -> Path:
    h = hashlib.sha1(f"{name}:{len(sb)}:{sb.end_frame[:8].tobytes()}:{sb.obs_boxes[:4].tobytes()}".encode()).hexdigest()[:10]
    tag = "rn18" if vis_backbone == "resnet18" else "mbv3s"
    return feat_cache / f"{name}_{len(sb)}_{h}_{tag}.f16"


@torch.no_grad()
def ensure_vis_feat_cache(
    splits: dict[str, SampleBatch],
    frame_cache: Path,
    feat_cache: Path = Path("data/feat_cache"),
    device: str = "cuda",
    vis_backbone: str = "resnet18",
) -> dict[str, Path]:
    """Precompute frozen CNN (C, 6, 6) fp16 ROI features once per split into memmap files."""
    feat_cache.mkdir(parents=True, exist_ok=True)
    feat_ch = vis_feat_channels(vis_backbone)
    paths: dict[str, Path] = {}
    todo: list[tuple[str, SampleBatch, Path]] = []
    for name, sb in splits.items():
        if len(sb) == 0:
            continue
        p = _split_feat_path(feat_cache, name, sb, vis_backbone=vis_backbone)
        paths[name] = p
        expected = len(sb) * feat_ch * 6 * 6 * 2
        if not p.exists() or p.stat().st_size != expected:
            todo.append((name, sb, p))
    if not todo:
        return paths

    tmp_net = TrajFusionNet(use_visual=True, pretrained_vis=True, vis_backbone=vis_backbone).to(device).eval()
    for name, sb, out_p in todo:
        ds = WindowDataset(sb, frame_cache=frame_cache)
        ld = DataLoader(ds, batch_size=256, shuffle=False, num_workers=2)
        tmp_p = out_p.with_suffix(".tmp")
        mm = np.memmap(tmp_p, dtype=np.float16, mode="w+", shape=(len(sb), feat_ch, 6, 6))
        pos = 0
        for batch in ld:
            obs_b = batch[0].to(device, non_blocking=True)
            imgs = batch[7].to(device, non_blocking=True).float() / 255.0
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                feats = tmp_net.vam.extract_backbone_feats(imgs, obs_b).half()
            n = feats.shape[0]
            mm[pos : pos + n] = feats.cpu().numpy()
            pos += n
        mm.flush()
        del mm
        tmp_p.rename(out_p)
        print(f"cached visual features {name}: {out_p} ({len(sb)} samples)", flush=True)
    del tmp_net
    if device == "cuda":
        torch.cuda.empty_cache()
    return paths


def concat_batches(batches: list[SampleBatch]) -> SampleBatch:
    batches = [b for b in batches if len(b)]
    return SampleBatch(
        obs_boxes=np.concatenate([b.obs_boxes for b in batches]),
        fut_boxes=np.concatenate([b.fut_boxes for b in batches]),
        fut_mask=np.concatenate([b.fut_mask for b in batches]),
        obs_speed=np.concatenate([b.obs_speed for b in batches]),
        label=np.concatenate([b.label for b in batches]),
        tte=np.concatenate([b.tte for b in batches]),
        occlusion=np.concatenate([b.occlusion for b in batches]),
        video_key=[k for b in batches for k in b.video_key],
        video_path=[p for b in batches for p in b.video_path],
        end_frame=np.concatenate([b.end_frame for b in batches]),
        obs_flow=np.concatenate([
            b.obs_flow if b.obs_flow is not None else np.zeros((*b.obs_boxes.shape[:2], 3), np.float32)
            for b in batches
        ]),
        obs_nbr=np.concatenate([
            b.obs_nbr if b.obs_nbr is not None else np.zeros((*b.obs_boxes.shape[:2], 3), np.float32)
            for b in batches
        ]),
    )


def eval_metrics(y: np.ndarray, probs: np.ndarray, thr: float) -> dict[str, float]:
    pred = (probs >= thr).astype(int)
    return {
        "n": int(len(y)),
        "pos": int(y.sum()),
        "auc": float(roc_auc_score(y, probs)) if len(np.unique(y)) == 2 else float("nan"),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "acc": float(accuracy_score(y, pred)),
    }


def tune_threshold(y: np.ndarray, probs: np.ndarray, beta: float = 1.0) -> float:
    grid = np.round(np.arange(0.10, 0.901, 0.02), 2)
    scores = [fbeta_score(y, (probs >= t).astype(int), beta=beta, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def _random_hflip(
    obs_b: torch.Tensor,
    fut_b: torch.Tensor,
    imgs: torch.Tensor | None = None,
    obs_fl: torch.Tensor | None = None,
    obs_nb: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Randomly mirror normalized boxes, scene images, and signed horizontal context with p=0.5."""
    flip = torch.rand(obs_b.shape[0], device=obs_b.device) < 0.5
    if not flip.any():
        return obs_b, fut_b, imgs, obs_fl, obs_nb
    flipped = []
    for b in (obs_b, fut_b):
        b = b.clone()
        x1 = 1.0 - b[flip, :, 2]
        x2 = 1.0 - b[flip, :, 0]
        b[flip, :, 0] = x1
        b[flip, :, 2] = x2
        flipped.append(b)
    if imgs is not None:
        imgs = imgs.clone()
        imgs[flip] = imgs[flip].flip(-1)
    if obs_fl is not None:
        obs_fl = obs_fl.clone()
        obs_fl[flip, :, 0] = -obs_fl[flip, :, 0]
    if obs_nb is not None:
        obs_nb = obs_nb.clone()
        obs_nb[flip, :, 2] = -obs_nb[flip, :, 2]
    return flipped[0], flipped[1], imgs, obs_fl, obs_nb


def _calibrate_logits(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit bounded temperature scaling (temp, bias) on val logits to calibrate probabilities."""
    if len(np.unique(y)) < 2:
        return 1.0, 0.0
    z_t = torch.from_numpy(logits).float()
    y_t = torch.from_numpy(y).float()
    log_inv_t = torch.zeros(1, requires_grad=True)
    bias = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([log_inv_t, bias], lr=0.05)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(100):
        opt.zero_grad()
        loss = bce(z_t * torch.exp(log_inv_t) + bias, y_t)
        loss.backward()
        opt.step()
    temp = float(torch.exp(-log_inv_t.detach()).clamp(0.3, 5.0).item())
    b = float(bias.detach().clamp(-2.0, 2.0).item())
    return temp, b


def _jitter_images(imgs: torch.Tensor) -> torch.Tensor:
    """Mild per-sample brightness/contrast jitter so visual branch ignores clip exposure."""
    B = imgs.shape[0]
    gain = torch.empty(B, 1, 1, 1, device=imgs.device, dtype=imgs.dtype).uniform_(0.8, 1.2)
    bias = torch.empty(B, 1, 1, 1, device=imgs.device, dtype=imgs.dtype).uniform_(-0.08, 0.08)
    return (imgs * gain + bias).clamp(0.0, 1.0)


@torch.no_grad()
def predict_loader(
    model: TrajFusionNet,
    loader: DataLoader,
    device: str,
    use_visual: bool,
    skip_vam: bool = False,
    uses_feat_cache: bool = False,
) -> tuple[np.ndarray, float]:
    model.eval()
    logits, sq_err, n_pts = [], 0.0, 0
    for batch in loader:
        obs_b, fut_b, fut_m, obs_s, obs_fl, obs_nb, _ = batch[:7]
        obs_b, obs_s = obs_b.to(device), obs_s.to(device)
        obs_fl = obs_fl.to(device) if model.use_context else None
        obs_nb = obs_nb.to(device) if model.use_context else None
        imgs, vis_feats = None, None
        if use_visual and not skip_vam:
            if uses_feat_cache:
                vis_feats = batch[7].to(device, non_blocking=True).float()
            else:
                imgs = batch[7].to(device, non_blocking=True).float() / 255.0
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            logit, pred_b = model(
                obs_b, obs_s if model.use_speed else None, imgs,
                skip_vam=skip_vam, obs_flow=obs_fl, obs_nbr=obs_nb, vis_feats=vis_feats,
            )
        logits.append(logit.float().cpu().numpy())
        if fut_m.any():
            fut_b, fut_m = fut_b.to(device), fut_m.to(device)
            # Pixel L1 box center error on valid future frames
            c_pred = 0.5 * (pred_b[..., :2] + pred_b[..., 2:])
            c_true = 0.5 * (fut_b[..., :2] + fut_b[..., 2:])
            scale = pred_b.new_tensor([IMG_W, IMG_H])
            dist = torch.linalg.norm((c_pred - c_true) * scale, dim=-1)
            sq_err += float(dist[fut_m].sum().item())
            n_pts += int(fut_m.sum().item())
    return np.concatenate(logits), sq_err / max(n_pts, 1)


def train_model(
    splits: dict[str, SampleBatch],
    use_speed: bool = False,
    use_visual: bool = False,
    obs_len: int = 16,
    pred_len: int = 30,
    epochs: int = 30,
    patience: int = 6,
    bs: int = 256,
    lr: float = 1e-3,
    traj_weight: float = 5.0,
    seed: int = 0,
    device: str | None = None,
    frame_cache: Path | None = None,
    hflip: bool = True,
    fbeta: float = 1.0,
    rich_motion: bool = True,
    use_context: bool = True,
    poly_traj: bool = True,
    feat_cache: dict[str, Path] | None = None,
    vis_backbone: str = "resnet18",
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr = splits["train"]
    sp_mean = float(tr.obs_speed.mean()) if use_speed else 0.0
    sp_std = float(tr.obs_speed.std() + 1e-6) if use_speed else 1.0

    uses_feat_cache = bool(use_visual and feat_cache is not None)
    eval_bs = bs * 2 if (not use_visual or uses_feat_cache) else bs
    vis_ch = vis_feat_channels(vis_backbone)
    ds_tr = WindowDataset(
        tr, sp_mean, sp_std,
        frame_cache if (use_visual and not uses_feat_cache) else None,
        feat_file=feat_cache.get("train") if uses_feat_cache else None,
        vis_ch=vis_ch,
    )
    ds_va = WindowDataset(
        splits["val"], sp_mean, sp_std,
        frame_cache if (use_visual and not uses_feat_cache) else None,
        feat_file=feat_cache.get("val") if uses_feat_cache else None,
        vis_ch=vis_ch,
    )
    # num_workers=0 avoids spawning multi-hundred-MB forkserver workers per epoch on low-RAM hosts
    ld_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True, num_workers=0)
    ld_va = DataLoader(ds_va, batch_size=eval_bs, shuffle=False, num_workers=0)

    model = TrajFusionNet(
        obs_len=obs_len, pred_len=pred_len, use_speed=use_speed,
        use_visual=use_visual, rich_motion=rich_motion, use_context=use_context,
        poly_traj=poly_traj, vis_backbone=vis_backbone,
    ).to(device)

    pos_cnt = max(int(tr.label.sum()), 1)
    neg_cnt = max(len(tr) - pos_cnt, 1)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg_cnt / pos_cnt, device=device))
    smooth_l1 = nn.SmoothL1Loss(reduction="none")
    if use_visual:
        vis_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(("vam.", "vis_"))]
        base_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(("vam.", "vis_"))]
        opt = torch.optim.AdamW([
            {"params": base_params, "lr": lr, "weight_decay": 1e-4},
            {"params": vis_params, "lr": lr * 0.3, "weight_decay": 1e-2},
        ])
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    warmup_ep = 8 if (use_visual and epochs > 10) else 0
    eff_patience = max(patience, 10) if use_visual else patience
    best_auc, best_state, bad = -1.0, None, 0
    for ep in range(1, epochs + 1):
        skip_vam = ep <= warmup_ep
        model.train()
        for batch in ld_tr:
            obs_b, fut_b, fut_m, obs_s, obs_fl, obs_nb, y = batch[:7]
            obs_b = obs_b.to(device, non_blocking=True)
            fut_b = fut_b.to(device, non_blocking=True)
            fut_m = fut_m.to(device, non_blocking=True)
            obs_s = obs_s.to(device, non_blocking=True)
            obs_fl = obs_fl.to(device, non_blocking=True) if use_context else None
            obs_nb = obs_nb.to(device, non_blocking=True) if use_context else None
            y = y.to(device, non_blocking=True)
            imgs, vis_feats = None, None
            if use_visual and not skip_vam:
                if uses_feat_cache:
                    vis_feats = batch[7].to(device, non_blocking=True).float()
                else:
                    imgs = batch[7].to(device, non_blocking=True).float() / 255.0
            if hflip:
                obs_b, fut_b, vis_tgt, obs_fl, obs_nb = _random_hflip(
                    obs_b, fut_b, vis_feats if uses_feat_cache else imgs, obs_fl, obs_nb,
                )
                if uses_feat_cache:
                    vis_feats = vis_tgt
                else:
                    imgs = vis_tgt
            if imgs is not None:
                imgs = _jitter_images(imgs)
            elif vis_feats is not None:
                vis_feats = vis_feats * (1.0 + 0.05 * torch.randn_like(vis_feats))

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                logit, pred_b = model(
                    obs_b, obs_s if use_speed else None, imgs,
                    skip_vam=skip_vam, obs_flow=obs_fl, obs_nbr=obs_nb, vis_feats=vis_feats,
                )
                loss_cls = bce(logit, y)
                if fut_m.any():
                    loss_traj = smooth_l1(pred_b, fut_b)[fut_m].mean()
                    # Penalize frame-to-frame acceleration to keep predicted paths smooth
                    vel_p = pred_b[:, 1:] - pred_b[:, :-1]
                    loss_smooth = (vel_p[:, 1:] - vel_p[:, :-1]).abs().mean()
                    loss = loss_cls + traj_weight * loss_traj + 2.0 * loss_smooth
                else:
                    loss = loss_cls
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        va_logits, va_ade = predict_loader(model, ld_va, device, use_visual, skip_vam=skip_vam, uses_feat_cache=uses_feat_cache)
        va_auc = roc_auc_score(splits["val"].label, va_logits) if len(np.unique(splits["val"].label)) == 2 else 0.0
        if ep == 1 or ep % 5 == 0 or ep == warmup_ep + 1:
            g_str = f" gate={float(torch.tanh(model.vis_gate.detach())):.3f}" if (use_visual and not skip_vam) else ""
            print(f"  ep {ep:02d} val_auc={va_auc:.3f} ade={va_ade:.1f}px{g_str}", flush=True)
        # Give VAM a clean patience budget once it joins after SAM warmup
        if warmup_ep and ep == warmup_ep + 1:
            bad = 0
        if va_auc > best_auc:
            best_auc, bad = va_auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif not skip_vam:
            bad += 1
            if bad >= eff_patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    va_logits, va_ade = predict_loader(model, ld_va, device, use_visual, uses_feat_cache=uses_feat_cache)
    cal_temp, cal_bias = _calibrate_logits(va_logits, splits["val"].label)
    va_p = 1.0 / (1.0 + np.exp(-(va_logits / cal_temp + cal_bias)))
    thr = tune_threshold(splits["val"].label, va_p, beta=fbeta)
    thr_f05 = tune_threshold(splits["val"].label, va_p, beta=0.5)

    info = {
        "val_auc": float(best_auc), "val_ade_px": float(va_ade),
        "thr": thr, "thr_f05": thr_f05, "cal_temp": cal_temp, "cal_bias": cal_bias, "epochs": ep,
    }
    eval_fns = {}
    for name, sb in splits.items():
        if name in ("train", "val") or len(sb) == 0:
            continue
        ld = DataLoader(
            WindowDataset(
                sb, sp_mean, sp_std,
                frame_cache if (use_visual and not uses_feat_cache) else None,
                feat_file=feat_cache.get(name) if uses_feat_cache else None,
                vis_ch=vis_ch,
            ),
            batch_size=eval_bs, shuffle=False, num_workers=0,
        )
        raw_l, ade = predict_loader(model, ld, device, use_visual, uses_feat_cache=uses_feat_cache)
        p = 1.0 / (1.0 + np.exp(-(raw_l / cal_temp + cal_bias)))
        m = eval_metrics(sb.label, p, thr)
        m["ade_px"] = float(ade)
        eval_fns[name] = m

    ckpt = {
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "cfg": {
            "obs_len": obs_len, "pred_len": pred_len, "use_speed": use_speed,
            "use_visual": use_visual, "rich_motion": rich_motion,
            "use_context": use_context, "poly_traj": poly_traj, "vis_backbone": vis_backbone,
        },
        "speed_mean": sp_mean,
        "speed_std": sp_std,
        "thr": thr,
        "thr_f05": thr_f05,
        "cal_temp": cal_temp,
        "cal_bias": cal_bias,
    }
    return ckpt, info, eval_fns


def build_dataset_splits(
    datasets: tuple[str, ...],
    sampling: str,
    obs_len: int = 16,
    pred_len: int = 30,
    use_context: bool = True,
) -> dict[str, SampleBatch]:
    all_tracks = {ds: load_tracks(ds) for ds in ("pie", "jaad")}
    bg_flow = load_bg_flow(all_tracks["pie"] + all_tracks["jaad"]) if use_context else None
    out: dict[str, list[SampleBatch]] = {"train": [], "val": []}
    for ds in datasets:
        for sp in ("train", "val"):
            ts = [t for t in all_tracks[ds] if t.split == sp]
            out[sp].append(build_samples(ts, obs_len=obs_len, pred_len=pred_len, sampling=sampling, bg_flow=bg_flow))
    splits = {"train": concat_batches(out["train"]), "val": concat_batches(out["val"])}
    splits["test_pie"] = build_samples(
        [t for t in all_tracks["pie"] if t.split == "test"],
        obs_len=obs_len, pred_len=pred_len, sampling=sampling, bg_flow=bg_flow,
    )
    jaad_test = [t for t in all_tracks["jaad"] if t.split == "test"]
    splits["test_jaad"] = build_samples(
        jaad_test, obs_len=obs_len, pred_len=pred_len, sampling=sampling, bg_flow=bg_flow,
    )
    splits["test_jaad_beh"] = build_samples(
        [t for t in jaad_test if t.ped_id.endswith("b")],
        obs_len=obs_len, pred_len=pred_len, sampling=sampling, bg_flow=bg_flow, context_tracks=jaad_test,
    )
    return splits


def _jaad_people_frames(raw_root: str | Path = "data/raw/JAAD") -> set[tuple[str, int]]:
    """Return {(video_key, frame)} where JAAD has un-individualized `people` crowd boxes."""
    out: set[tuple[str, int]] = set()
    ann_dir = Path(raw_root) / "annotations"
    if not ann_dir.exists():
        return out
    for annt in ann_dir.glob("video_*.xml"):
        vkey = f"jaad_{annt.stem}"
        for tr in ET.parse(annt).getroot().iter("track"):
            if tr.get("label") != "people":
                continue
            for b in tr.iter("box"):
                if b.get("outside") != "1":
                    out.add((vkey, int(b.get("frame"))))
    return out


def _boxes_to_yolo_lines(boxes: np.ndarray, img_w: int = IMG_W, img_h: int = IMG_H) -> list[str]:
    """Convert (N, 4) pixel x1,y1,x2,y2 boxes into normalized YOLO class-0 annotation lines."""
    lines: list[str] = []
    for x1, y1, x2, y2 in boxes:
        bx1 = float(np.clip(x1, 0.0, img_w))
        by1 = float(np.clip(y1, 0.0, img_h))
        bx2 = float(np.clip(x2, 0.0, img_w))
        by2 = float(np.clip(y2, 0.0, img_h))
        bw, bh = (bx2 - bx1) / img_w, (by2 - by1) / img_h
        if bw <= 1e-4 or bh <= 1e-4:
            continue
        lines.append(f"0 {0.5 * (bx1 + bx2) / img_w:.6f} {0.5 * (by1 + by2) / img_h:.6f} {bw:.6f} {bh:.6f}")
    return lines


def _extract_video_split(args: tuple[str, str, str, list[tuple[int, np.ndarray]], Path, tuple[int, int]]) -> int:
    vkey, vpath, split, items, out_dir, out_wh = args
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        return 0
    wanted = {fr: boxes for fr, boxes in items}
    max_f, written, f = max(wanted), 0, 0
    while f <= max_f:
        if f in wanted:
            ok, img = cap.read()
            if not ok:
                break
            lines = _boxes_to_yolo_lines(wanted[f], img.shape[1], img.shape[0])
            if lines:
                stem = f"{vkey}_{f:06d}"
                cv2.imwrite(
                    str(out_dir / "images" / split / f"{stem}.jpg"),
                    cv2.resize(img, out_wh, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 88],
                )
                (out_dir / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")
                written += 1
        elif not cap.grab():
            break
        f += 1
    cap.release()
    return written


def build_yolo_dataset(
    out_dir: Path = Path("data/det_jaad"),
    video_root: Path = Path("data/video"),
    datasets: tuple[str, ...] = ("jaad",),
    min_height: float = 16.0,
    out_wh: tuple[int, int] = (960, 540),
    workers: int = 4,
    rebuild: bool = False,
) -> Path:
    """Export strided 1-class (person) YOLO dataset, skipping JAAD `people` crowd frames."""
    yaml_path, manifest = out_dir / "data.yaml", out_dir / "manifest.json"
    if yaml_path.exists() and manifest.exists() and not rebuild:
        return yaml_path
    if rebuild and out_dir.exists():
        shutil.rmtree(out_dir)

    strides = {("pie", "train"): 20, ("jaad", "train"): 3, ("pie", "val"): 30, ("jaad", "val"): 5, ("pie", "test"): 30, ("jaad", "test"): 10}
    tracks: list[Track] = []
    for ds in datasets:
        tracks.extend(load_tracks(ds))
    skip_people = _jaad_people_frames()

    by_frame: dict[tuple[str, str, str, str], list[tuple[int, np.ndarray]]] = defaultdict(list)
    for t in tracks:
        for idx, fr in enumerate(t.frames.tolist()):
            if t.occlusion[idx] == 2 or float(t.boxes[idx][3] - t.boxes[idx][1]) < min_height or (t.video_key, fr) in skip_people:
                continue
            by_frame[(t.dataset, t.split, t.video_key, t.video_path)].append((fr, t.boxes[idx]))

    jobs_map: dict[tuple[str, str], tuple[str, list[tuple[int, np.ndarray]]]] = {}
    for (ds, sp, vkey, vpath), entries in sorted(by_frame.items()):
        vp = video_root / vpath
        if not vp.exists():
            continue
        per_f: dict[int, list[np.ndarray]] = defaultdict(list)
        for fr, bx in entries:
            per_f[fr].append(bx)
        selected = [(fr, np.stack(bxs)) for fr, bxs in sorted(per_f.items()) if fr % strides[(ds, sp)] == 0]
        if selected:
            jobs_map[(sp, vkey)] = (str(vp), selected)

    for sp in ("train", "val", "test"):
        (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    jobs = [(vkey, vpath, sp, items, out_dir, out_wh) for (sp, vkey), (vpath, items) in sorted(jobs_map.items())]
    counts: dict[str, int] = defaultdict(int)
    t0 = time.time()
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for job, cnt in zip(jobs, ex.map(_extract_video_split, jobs)):
                counts[job[2]] += cnt
    else:
        for job in jobs:
            counts[job[2]] += _extract_video_split(job)

    yaml_path.write_text(
        f"path: {out_dir.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames: ['person']\n"
    )
    info = {"counts": dict(counts), "out_wh": list(out_wh), "min_height": min_height, "seconds": round(time.time() - t0, 1)}
    manifest.write_text(json.dumps(info, indent=2))
    print(f"built YOLO dataset at {out_dir}: {info}")
    return yaml_path


def _det_metrics(m) -> dict[str, float]:
    return {"precision": float(m.box.mp), "recall": float(m.box.mr), "map50": float(m.box.map50), "map50_95": float(m.box.map)}


def evaluate_detector(
    ckpt_out: Path = Path("checkpoints/yolo26n_jaad.pt"),
    base_weights: str = "yolo26n.pt",
    data_yaml: Path = Path("data/det_jaad/data.yaml"),
    imgsz: int = 640,
    batch: int = 24,
    results_out: Path = Path("results/yolo26n_jaad.json"),
) -> dict:
    m_ft = YOLO(str(ckpt_out)).val(data=str(data_yaml), split="test", imgsz=imgsz, batch=batch, workers=0, verbose=False)
    m_base = YOLO(base_weights).val(data=str(data_yaml), split="test", imgsz=imgsz, batch=batch, workers=0, classes=[0], verbose=False)
    summary = {"base_weights": base_weights, "ckpt": str(ckpt_out), "test_finetuned": _det_metrics(m_ft), "test_baseline_person": _det_metrics(m_base)}
    results_out.parent.mkdir(parents=True, exist_ok=True)
    results_out.write_text(json.dumps(summary, indent=2))
    print(f"saved {ckpt_out}: {summary}")
    return summary


def train_detector(
    base_weights: str = "yolo26n.pt",
    data_yaml: Path = Path("data/det_jaad/data.yaml"),
    epochs: int = 20,
    batch: int = 24,
    imgsz: int = 640,
    patience: int = 6,
    ckpt_out: Path = Path("checkpoints/yolo26n_jaad.pt"),
    results_out: Path = Path("results/yolo26n_jaad.json"),
) -> Path:
    model = YOLO(base_weights)
    model.train(
        data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch, workers=0, cache=False,
        patience=patience, mosaic=0.5, close_mosaic=4, project=str(Path("runs/det").resolve()),
        name=ckpt_out.stem, exist_ok=True,
    )
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(model.trainer.best), ckpt_out)
    evaluate_detector(ckpt_out, base_weights=base_weights, data_yaml=data_yaml, imgsz=imgsz, batch=batch, results_out=results_out)
    return ckpt_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["pie", "jaad"], choices=["pie", "jaad"])
    ap.add_argument("--sampling", default="tte", choices=["tte", "horizon"])
    ap.add_argument("--speed", action="store_true", help="include PIE OBD speed (PIE-only)")
    ap.add_argument("--visual", action="store_true", help="enable VAM (LKA visual trajectory overlay)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-hflip", action="store_true", help="disable random horizontal flip augmentation")
    ap.add_argument("--basic-motion", action="store_true", help="use legacy 8-D motion features instead of 14-D")
    ap.add_argument("--no-context", action="store_true", help="disable background optical-flow & neighbor context")
    ap.add_argument("--vis-backbone", default="resnet18", choices=["resnet18", "mobilenet_v3_small"])
    ap.add_argument("--fbeta", type=float, default=1.0, help="val F-beta for threshold tuning (e.g. 0.5 favors precision)")
    ap.add_argument("--det", action="store_true", help="train/eval 1-class YOLO26n pedestrian detector on JAAD")
    ap.add_argument("--det-base", default="yolo26n.pt")
    ap.add_argument("--det-eval-only", action="store_true")
    ap.add_argument("--det-build-only", action="store_true")
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.det or args.det_eval_only or args.det_build_only:
        yaml_path = build_yolo_dataset()
        if args.det_eval_only:
            evaluate_detector(base_weights=args.det_base, data_yaml=yaml_path)
        elif not args.det_build_only:
            train_detector(base_weights=args.det_base, data_yaml=yaml_path, epochs=args.epochs)
        return

    if args.speed and "jaad" in args.datasets:
        raise SystemExit("Do not mix PIE OBD speed with JAAD (JAAD has no speed sensor). Use --datasets pie --speed.")

    t0 = time.time()
    use_context = not args.no_context
    splits = build_dataset_splits(tuple(args.datasets), args.sampling, use_context=use_context)
    print({k: (len(v), int(v.label.sum())) for k, v in splits.items()}, f"[{time.time() - t0:.1f}s]")

    frame_cache, feat_cache = None, None
    if args.visual:
        t1 = time.time()
        frame_cache = ensure_frame_cache(list(splits.values()))
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        feat_cache = ensure_vis_feat_cache(splits, frame_cache, device=dev, vis_backbone=args.vis_backbone)
        print(f"frame & visual feature cache ready [{time.time() - t1:.1f}s]")

    ckpt, info, eval_res = train_model(
        splits,
        use_speed=args.speed,
        use_visual=args.visual,
        epochs=args.epochs,
        bs=args.bs,
        lr=args.lr,
        seed=args.seed,
        frame_cache=frame_cache,
        hflip=not args.no_hflip,
        fbeta=args.fbeta,
        rich_motion=not args.basic_motion,
        use_context=use_context,
        feat_cache=feat_cache,
        vis_backbone=args.vis_backbone,
    )
    print(f"trained in {time.time() - t0:.1f}s | val_auc={info['val_auc']:.3f} thr={info['thr']:.2f} ade={info['val_ade_px']:.1f}px")
    for k, m in eval_res.items():
        print(f"  {k:14s} AUC={m['auc']:.3f}  F1={m['f1']:.3f}  P={m['precision']:.3f}  R={m['recall']:.3f}  ADE={m['ade_px']:.1f}px")

    vis_tag = ("_mbv3" if args.vis_backbone == "mobilenet_v3_small" else "_vis") if args.visual else ""
    tag = f"trajfusion_{'_'.join(args.datasets)}_{args.sampling}{vis_tag}{'_spd' if args.speed else ''}"
    ckpt_path = args.ckpt or Path(f"checkpoints/{tag}.pt")
    out_path = args.out or Path(f"results/{tag}.json")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, ckpt_path)
    out_path.write_text(json.dumps({"info": info, "eval": eval_res}, indent=2))
    print(f"saved {ckpt_path} and {out_path}")


if __name__ == "__main__":
    main()
