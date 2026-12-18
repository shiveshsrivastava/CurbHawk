"""Training, evaluation, and JAAD YOLO detector fine-tuning for TrajFusionNet."""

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

from dataset import SampleBatch, Track, build_samples, ensure_frame_cache, load_bg_flow, load_tracks
from model import TrajFusionNet, vis_feat_channels
from utils import IMG_H, IMG_W, normalize_boxes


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
        self.obs_speed = torch.from_numpy((batch.obs_speed - speed_mean) / max(speed_std, 1e-6)).float()
        zero_ctx = lambda arr: torch.from_numpy(arr if arr is not None else np.zeros((*batch.obs_boxes.shape[:2], 3), np.float32)).float()
        self.obs_flow, self.obs_nbr = zero_ctx(batch.obs_flow), zero_ctx(batch.obs_nbr)
        self.label = torch.from_numpy(batch.label).float()
        self.frame_cache, self.vkeys, self.end_frames = frame_cache, batch.video_key, batch.end_frame
        self.vis_feats = np.memmap(feat_file, dtype=np.float16, mode="r", shape=(len(batch), vis_ch, 6, 6)) if feat_file is not None and len(batch) > 0 else None

    def __len__(self) -> int:
        return len(self.label)

    def __getitem__(self, idx: int):
        item = (self.obs_boxes[idx], self.fut_boxes[idx], self.fut_mask[idx], self.obs_speed[idx], self.obs_flow[idx], self.obs_nbr[idx], self.label[idx])
        if self.vis_feats is not None:
            return (*item, torch.from_numpy(np.array(self.vis_feats[idx])))
        if self.frame_cache is None:
            return item
        bgr = cv2.imread(str(self.frame_cache / self.vkeys[idx] / f"{int(self.end_frames[idx]):06d}.jpg"))
        img = torch.zeros(3, 180, 320, dtype=torch.uint8) if bgr is None else torch.from_numpy(np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)))
        return (*item, img)


def _split_feat_path(feat_cache: Path, name: str, sb: SampleBatch, vis_backbone: str = "resnet18") -> Path:
    h = hashlib.sha1(f"{name}:{len(sb)}:{sb.end_frame[:8].tobytes()}:{sb.obs_boxes[:4].tobytes()}".encode()).hexdigest()[:10]
    return feat_cache / f"{name}_{len(sb)}_{h}_{'rn18' if vis_backbone == 'resnet18' else 'mbv3s'}.f16"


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
    paths, todo = {}, []
    for name, sb in splits.items():
        if len(sb) == 0:
            continue
        p = _split_feat_path(feat_cache, name, sb, vis_backbone=vis_backbone)
        paths[name] = p
        if not p.exists() or p.stat().st_size != len(sb) * feat_ch * 6 * 6 * 2:
            todo.append((name, sb, p))
    if not todo:
        return paths

    tmp_net = TrajFusionNet(use_visual=True, pretrained_vis=True, vis_backbone=vis_backbone).to(device).eval()
    for name, sb, out_p in todo:
        ld = DataLoader(WindowDataset(sb, frame_cache=frame_cache), batch_size=256, shuffle=False, num_workers=2)
        tmp_p = out_p.with_suffix(".tmp")
        mm = np.memmap(tmp_p, dtype=np.float16, mode="w+", shape=(len(sb), feat_ch, 6, 6))
        pos = 0
        for batch in ld:
            obs_b, imgs = batch[0].to(device, non_blocking=True), batch[7].to(device, non_blocking=True).float() / 255.0
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                feats = tmp_net.vam.extract_backbone_feats(imgs, obs_b).half()
            mm[pos : pos + feats.shape[0]] = feats.cpu().numpy()
            pos += feats.shape[0]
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
    arr_fields = ("obs_boxes", "fut_boxes", "fut_mask", "obs_speed", "label", "tte", "occlusion", "end_frame")
    kw = {f: np.concatenate([getattr(b, f) for b in batches]) for f in arr_fields}
    kw["video_key"] = [k for b in batches for k in b.video_key]
    kw["video_path"] = [p for b in batches for p in b.video_path]
    for f in ("obs_flow", "obs_nbr"):
        kw[f] = np.concatenate([getattr(b, f) if getattr(b, f) is not None else np.zeros((*b.obs_boxes.shape[:2], 3), np.float32) for b in batches])
    return SampleBatch(**kw)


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
    return float(grid[int(np.argmax([fbeta_score(y, (probs >= t).astype(int), beta=beta, zero_division=0) for t in grid]))])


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
        b[flip, :, 0], b[flip, :, 2] = 1.0 - b[flip, :, 2], 1.0 - b[flip, :, 0]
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
    """Fit bounded temperature scaling (temp, bias) on val logits."""
    if len(np.unique(y)) < 2:
        return 1.0, 0.0
    z_t, y_t = torch.from_numpy(logits).float(), torch.from_numpy(y).float()
    log_inv_t, bias = torch.zeros(1, requires_grad=True), torch.zeros(1, requires_grad=True)
    opt, bce = torch.optim.Adam([log_inv_t, bias], lr=0.05), nn.BCEWithLogitsLoss()
    for _ in range(100):
        opt.zero_grad()
        bce(z_t * torch.exp(log_inv_t) + bias, y_t).backward()
        opt.step()
    return float(torch.exp(-log_inv_t.detach()).clamp(0.3, 5.0).item()), float(bias.detach().clamp(-2.0, 2.0).item())


def _jitter_images(imgs: torch.Tensor) -> torch.Tensor:
    B = imgs.shape[0]
    gain = torch.empty(B, 1, 1, 1, device=imgs.device, dtype=imgs.dtype).uniform_(0.8, 1.2)
    bias = torch.empty(B, 1, 1, 1, device=imgs.device, dtype=imgs.dtype).uniform_(-0.08, 0.08)
    return (imgs * gain + bias).clamp(0.0, 1.0)


def _unpack_visual(batch, device: str, use_visual: bool, skip_vam: bool, uses_feat_cache: bool) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if not use_visual or skip_vam:
        return None, None
    t = batch[7].to(device, non_blocking=True).float()
    return (None, t) if uses_feat_cache else (t / 255.0, None)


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
    logits, dist_sum, n_pts = [], 0.0, 0
    for batch in loader:
        obs_b, fut_b, fut_m, obs_s, obs_fl, obs_nb = [t.to(device) for t in batch[:6]]
        imgs, vis_feats = _unpack_visual(batch, device, use_visual, skip_vam, uses_feat_cache)
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            logit, pred_b = model(
                obs_b, obs_s if model.use_speed else None, imgs, skip_vam=skip_vam,
                obs_flow=obs_fl if model.use_context else None,
                obs_nbr=obs_nb if model.use_context else None,
                vis_feats=vis_feats,
            )
        logits.append(logit.float().cpu().numpy())
        if fut_m.any():
            c_pred, c_true = 0.5 * (pred_b[..., :2] + pred_b[..., 2:]), 0.5 * (fut_b[..., :2] + fut_b[..., 2:])
            dist = torch.linalg.norm((c_pred - c_true) * pred_b.new_tensor([IMG_W, IMG_H]), dim=-1)
            dist_sum += float(dist[fut_m].sum().item())
            n_pts += int(fut_m.sum().item())
    return np.concatenate(logits), dist_sum / max(n_pts, 1)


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

    def _loader(name: str, sb: SampleBatch, shuffle: bool = False) -> DataLoader:
        ds = WindowDataset(
            sb, sp_mean, sp_std,
            frame_cache if (use_visual and not uses_feat_cache) else None,
            feat_file=feat_cache.get(name) if uses_feat_cache else None,
            vis_ch=vis_ch,
        )
        return DataLoader(ds, batch_size=bs if shuffle else eval_bs, shuffle=shuffle, num_workers=0)

    ld_tr, ld_va = _loader("train", tr, shuffle=True), _loader("val", splits["val"])
    model = TrajFusionNet(
        obs_len, pred_len, use_speed=use_speed, use_visual=use_visual,
        rich_motion=rich_motion, use_context=use_context, poly_traj=poly_traj, vis_backbone=vis_backbone,
    ).to(device)

    pos_cnt = max(int(tr.label.sum()), 1)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(max(len(tr) - pos_cnt, 1) / pos_cnt, device=device))
    smooth_l1 = nn.SmoothL1Loss(reduction="none")
    if use_visual:
        vis_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(("vam.", "vis_"))]
        base_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(("vam.", "vis_"))]
        opt = torch.optim.AdamW([{"params": base_p, "lr": lr, "weight_decay": 1e-4}, {"params": vis_p, "lr": lr * 0.3, "weight_decay": 1e-2}])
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
            obs_b, fut_b, fut_m, obs_s, obs_fl, obs_nb, y = [t.to(device, non_blocking=True) for t in batch[:7]]
            obs_fl = obs_fl if use_context else None
            obs_nb = obs_nb if use_context else None
            imgs, vis_feats = _unpack_visual(batch, device, use_visual, skip_vam, uses_feat_cache)
            if hflip:
                obs_b, fut_b, vis_tgt, obs_fl, obs_nb = _random_hflip(obs_b, fut_b, vis_feats if uses_feat_cache else imgs, obs_fl, obs_nb)
                vis_feats, imgs = (vis_tgt, imgs) if uses_feat_cache else (vis_feats, vis_tgt)
            if imgs is not None:
                imgs = _jitter_images(imgs)
            elif vis_feats is not None:
                vis_feats = vis_feats * (1.0 + 0.05 * torch.randn_like(vis_feats))

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                logit, pred_b = model(obs_b, obs_s if use_speed else None, imgs, skip_vam=skip_vam, obs_flow=obs_fl, obs_nbr=obs_nb, vis_feats=vis_feats)
                loss = bce(logit, y)
                if fut_m.any():
                    vel_p = pred_b[:, 1:] - pred_b[:, :-1]
                    loss = loss + traj_weight * smooth_l1(pred_b, fut_b)[fut_m].mean() + 2.0 * (vel_p[:, 1:] - vel_p[:, :-1]).abs().mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        va_logits, va_ade = predict_loader(model, ld_va, device, use_visual, skip_vam=skip_vam, uses_feat_cache=uses_feat_cache)
        va_auc = roc_auc_score(splits["val"].label, va_logits) if len(np.unique(splits["val"].label)) == 2 else 0.0
        if ep == 1 or ep % 5 == 0 or ep == warmup_ep + 1:
            g_str = f" gate={float(torch.tanh(model.vis_gate.detach())):.3f}" if (use_visual and not skip_vam) else ""
            print(f"  ep {ep:02d} val_auc={va_auc:.3f} ade={va_ade:.1f}px{g_str}", flush=True)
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
    thr, thr_f05 = tune_threshold(splits["val"].label, va_p, beta=fbeta), tune_threshold(splits["val"].label, va_p, beta=0.5)

    info = {"val_auc": float(best_auc), "val_ade_px": float(va_ade), "thr": thr, "thr_f05": thr_f05, "cal_temp": cal_temp, "cal_bias": cal_bias, "epochs": ep}
    eval_fns = {}
    for name, sb in splits.items():
        if name in ("train", "val") or len(sb) == 0:
            continue
        raw_l, ade = predict_loader(model, _loader(name, sb), device, use_visual, uses_feat_cache=uses_feat_cache)
        raw_p, p = 1.0 / (1.0 + np.exp(-raw_l)), 1.0 / (1.0 + np.exp(-(raw_l / cal_temp + cal_bias)))
        m = eval_metrics(sb.label, p, thr)
        m["ade_px"] = float(ade)
        m["fixed_05"] = eval_metrics(sb.label, raw_p, 0.5)
        m["cal_fixed_05"] = eval_metrics(sb.label, p, 0.5)
        eval_fns[name] = m

    ckpt = {
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "cfg": {"obs_len": obs_len, "pred_len": pred_len, "use_speed": use_speed, "use_visual": use_visual, "rich_motion": rich_motion, "use_context": use_context, "poly_traj": poly_traj, "vis_backbone": vis_backbone},
        "speed_mean": sp_mean, "speed_std": sp_std, "thr": thr, "thr_f05": thr_f05, "cal_temp": cal_temp, "cal_bias": cal_bias,
    }
    return ckpt, info, eval_fns


def _is_jaad_beh(t: Track) -> bool:
    return t.ped_id.endswith("b") and "p" not in t.ped_id


def build_dataset_splits(
    datasets: tuple[str, ...],
    sampling: str,
    obs_len: int = 16,
    pred_len: int = 30,
    use_context: bool = True,
) -> dict[str, SampleBatch]:
    all_tracks = {ds: load_tracks(ds, preserve_neg_cp=(sampling == "pcpa")) for ds in ("pie", "jaad")}
    bg_flow = load_bg_flow(all_tracks["pie"] + all_tracks["jaad"]) if use_context else None
    out: dict[str, list[SampleBatch]] = {"train": [], "val": []}
    for ds in datasets:
        base_ds = "jaad" if ds in ("jaad", "jaad_all", "jaad_beh") else ds
        for sp in ("train", "val"):
            sp_all = [t for t in all_tracks[base_ds] if t.split == sp]
            ts = [t for t in sp_all if _is_jaad_beh(t)] if ds == "jaad_beh" else sp_all
            out[sp].append(build_samples(ts, obs_len=obs_len, pred_len=pred_len, sampling=sampling, bg_flow=bg_flow, context_tracks=sp_all if ds == "jaad_beh" else None))
    jaad_test = [t for t in all_tracks["jaad"] if t.split == "test"]
    return {
        "train": concat_batches(out["train"]),
        "val": concat_batches(out["val"]),
        "test_pie": build_samples([t for t in all_tracks["pie"] if t.split == "test"], obs_len=obs_len, pred_len=pred_len, sampling=sampling, bg_flow=bg_flow),
        "test_jaad": build_samples(jaad_test, obs_len=obs_len, pred_len=pred_len, sampling=sampling, bg_flow=bg_flow),
        "test_jaad_beh": build_samples([t for t in jaad_test if _is_jaad_beh(t)], obs_len=obs_len, pred_len=pred_len, sampling=sampling, bg_flow=bg_flow, context_tracks=jaad_test),
    }


def _jaad_people_frames(raw_root: str | Path = "data/raw/JAAD") -> set[tuple[str, int]]:
    out: set[tuple[str, int]] = set()
    for annt in (Path(raw_root) / "annotations").glob("video_*.xml"):
        vkey = f"jaad_{annt.stem}"
        for tr in ET.parse(annt).getroot().iter("track"):
            if tr.get("label") == "people":
                for b in tr.iter("box"):
                    if b.get("outside") != "1":
                        out.add((vkey, int(b.get("frame"))))
    return out


def _boxes_to_yolo_lines(boxes: np.ndarray, img_w: int = IMG_W, img_h: int = IMG_H) -> list[str]:
    lines: list[str] = []
    for x1, y1, x2, y2 in boxes:
        bx1, bx2 = float(np.clip(x1, 0.0, img_w)), float(np.clip(x2, 0.0, img_w))
        by1, by2 = float(np.clip(y1, 0.0, img_h)), float(np.clip(y2, 0.0, img_h))
        bw, bh = (bx2 - bx1) / img_w, (by2 - by1) / img_h
        if bw > 1e-4 and bh > 1e-4:
            lines.append(f"0 {0.5 * (bx1 + bx2) / img_w:.6f} {0.5 * (by1 + by2) / img_h:.6f} {bw:.6f} {bh:.6f}")
    return lines


def _extract_video_split(args: tuple[str, str, str, list[tuple[int, np.ndarray]], Path, tuple[int, int]]) -> int:
    vkey, vpath, split, items, out_dir, out_wh = args
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        return 0
    wanted, written, f = dict(items), 0, 0
    max_f = max(wanted)
    while f <= max_f:
        if f in wanted:
            ok, img = cap.read()
            if not ok:
                break
            lines = _boxes_to_yolo_lines(wanted[f], img.shape[1], img.shape[0])
            if lines:
                stem = f"{vkey}_{f:06d}"
                cv2.imwrite(str(out_dir / "images" / split / f"{stem}.jpg"), cv2.resize(img, out_wh, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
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
    skip_people = _jaad_people_frames()
    by_frame: dict[tuple[str, str, str, str], dict[int, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    for ds in datasets:
        for t in load_tracks(ds):
            for idx, fr in enumerate(t.frames.tolist()):
                if t.occlusion[idx] != 2 and float(t.boxes[idx][3] - t.boxes[idx][1]) >= min_height and (t.video_key, fr) not in skip_people:
                    by_frame[(t.dataset, t.split, t.video_key, t.video_path)][fr].append(t.boxes[idx])

    jobs = []
    for (ds, sp, vkey, vpath), per_f in sorted(by_frame.items()):
        vp = video_root / vpath
        selected = [(fr, np.stack(bxs)) for fr, bxs in sorted(per_f.items()) if fr % strides[(ds, sp)] == 0]
        if vp.exists() and selected:
            jobs.append((vkey, str(vp), sp, selected, out_dir, out_wh))

    for sp in ("train", "val", "test"):
        (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = defaultdict(int)
    t0 = time.time()
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for job, cnt in zip(jobs, ex.map(_extract_video_split, jobs)):
                counts[job[2]] += cnt
    else:
        for job in jobs:
            counts[job[2]] += _extract_video_split(job)

    yaml_path.write_text(f"path: {out_dir.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames: ['person']\n")
    manifest.write_text(json.dumps({"counts": dict(counts), "out_wh": list(out_wh), "min_height": min_height, "seconds": round(time.time() - t0, 1)}, indent=2))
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
    ap.add_argument("--datasets", nargs="+", default=["pie", "jaad"], choices=["pie", "jaad", "jaad_all", "jaad_beh"])
    ap.add_argument("--sampling", default="tte", choices=["tte", "horizon", "pcpa"])
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--visual", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-hflip", action="store_true")
    ap.add_argument("--basic-motion", action="store_true")
    ap.add_argument("--no-context", action="store_true")
    ap.add_argument("--vis-backbone", default="resnet18", choices=["resnet18", "mobilenet_v3_small"])
    ap.add_argument("--fbeta", type=float, default=1.0)
    ap.add_argument("--det", action="store_true")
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
    if args.speed and any("jaad" in d for d in args.datasets):
        raise SystemExit("Do not mix PIE OBD speed with JAAD (JAAD has no speed sensor). Use --datasets pie --speed.")

    t0, use_context = time.time(), not args.no_context
    splits = build_dataset_splits(tuple(args.datasets), args.sampling, use_context=use_context)
    print({k: (len(v), int(v.label.sum())) for k, v in splits.items()}, f"[{time.time() - t0:.1f}s]")

    frame_cache = feat_cache = None
    if args.visual:
        frame_cache = ensure_frame_cache(list(splits.values()))
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        feat_cache = ensure_vis_feat_cache(splits, frame_cache, device=dev, vis_backbone=args.vis_backbone)

    ckpt, info, eval_res = train_model(
        splits, use_speed=args.speed, use_visual=args.visual, epochs=args.epochs, bs=args.bs, lr=args.lr,
        seed=args.seed, frame_cache=frame_cache, hflip=not args.no_hflip, fbeta=args.fbeta,
        rich_motion=not args.basic_motion, use_context=use_context, feat_cache=feat_cache, vis_backbone=args.vis_backbone,
    )
    print(f"trained in {time.time() - t0:.1f}s | val_auc={info['val_auc']:.3f} thr={info['thr']:.2f} ade={info['val_ade_px']:.1f}px")
    for k, m in eval_res.items():
        print(f"  {k:14s} AUC={m['auc']:.3f}  F1={m['f1']:.3f}  P={m['precision']:.3f}  R={m['recall']:.3f}  ADE={m['ade_px']:.1f}px")

    vis_tag = ("_mbv3" if args.vis_backbone == "mobilenet_v3_small" else "_vis") if args.visual else ""
    tag = f"trajfusion_{'_'.join(args.datasets)}_{args.sampling}{vis_tag}{'_spd' if args.speed else ''}"
    ckpt_path, out_path = args.ckpt or Path(f"checkpoints/{tag}.pt"), args.out or Path(f"results/{tag}.json")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, ckpt_path)
    out_path.write_text(json.dumps({"info": info, "eval": eval_res}, indent=2))
    print(f"saved {ckpt_path} and {out_path}")


if __name__ == "__main__":
    main()
