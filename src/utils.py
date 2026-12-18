"""Shared helpers: frame geometry, ego-motion flow, motion/context features, ROI crops, risk labels."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

IMG_W, IMG_H = 1920, 1080  # native PIE / JAAD frame size used for box normalization


# --- Ego-motion & neighbor context (NumPy / OpenCV) ---

def frame_bg_flow(prev_g: np.ndarray | None, img_bgr: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Estimate upper-frame background (tx, ty, scale_rate) via similarity RANSAC."""
    g = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA)[:60]
    tx = ty = sc = 0.0
    if prev_g is not None:
        pts = cv2.goodFeaturesToTrack(prev_g, 80, 0.02, 8)
        if pts is not None:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_g, g, pts, None)
            okp = st.ravel() == 1
            if int(okp.sum()) >= 6:
                scale = np.array([160.0, 90.0], dtype=np.float32)
                p0, p1 = pts[okp, 0] / scale - 0.5, nxt[okp, 0] / scale - 0.5
                M, _ = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=0.005)
                if M is not None:
                    tx = float(np.clip(M[0, 2], -0.1, 0.1))
                    ty = float(np.clip(M[1, 2], -0.1, 0.1))
                    sc = float(np.clip(np.hypot(M[0, 0], M[1, 0]) - 1.0, -0.05, 0.05))
                else:
                    d = p1 - p0
                    tx, ty = float(np.clip(np.median(d[:, 0]), -0.1, 0.1)), float(np.clip(np.median(d[:, 1]), -0.1, 0.1))
    return g, tx, ty, sc

def box_centers_h(boxes: np.ndarray, img_wh: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w, h_img = img_wh
    cx = 0.5 * (boxes[:, 0] + boxes[:, 2]) / w
    cy = 0.5 * (boxes[:, 1] + boxes[:, 3]) / h_img
    return cx, cy, np.maximum((boxes[:, 3] - boxes[:, 1]) / h_img, 1e-3)

def neighbor_summary(self_id: object, cxi: float, cyi: float, hi: float, peers: list) -> np.ndarray:
    """Summarize nearby pedestrians: [group_density, min_dist_norm, group_dx_norm]."""
    vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if not peers or len(peers) <= 1:
        return vec
    dists, dxs, cnt = [], [], 0
    for pid, px, py, _, pdx in peers:
        if pid == self_id:
            continue
        d = float(np.hypot(px - cxi, py - cyi)) / hi
        dists.append(d)
        if d <= 3.5:
            cnt += 1
            dxs.append(pdx)
    if dists:
        vec[0], vec[1] = min(cnt, 5) / 5.0, min(min(dists), 5.0) / 5.0
        if dxs:
            vec[2] = float(np.tanh(np.mean(dxs) * 4.0))
    return vec


# --- Box features (PyTorch) ---

def normalize_boxes(boxes: torch.Tensor, img_w: float = IMG_W, img_h: float = IMG_H) -> torch.Tensor:
    return boxes / boxes.new_tensor([img_w, img_h, img_w, img_h])

def boxes_to_motion(boxes_norm: torch.Tensor, rich: bool = False) -> torch.Tensor:
    """(B, T, 4) normalized x1,y1,x2,y2 -> (B, T, 8 or 14) motion features."""
    cx = 0.5 * (boxes_norm[..., 0] + boxes_norm[..., 2])
    cy = 0.5 * (boxes_norm[..., 1] + boxes_norm[..., 3])
    w = (boxes_norm[..., 2] - boxes_norm[..., 0]).clamp_min(1e-4)
    h = (boxes_norm[..., 3] - boxes_norm[..., 1]).clamp_min(1e-4)
    pos = torch.stack([cx, cy, w, h], dim=-1)
    vel = torch.zeros_like(pos)
    if pos.shape[1] > 1:
        vel[:, 1:] = pos[:, 1:] - pos[:, :-1]
        vel[:, 0] = vel[:, 1]
    base = torch.cat([pos, vel], dim=-1)
    if not rich:
        return base

    aspect = (w / h).clamp_max(2.0).unsqueeze(-1) * 0.5
    vel_norm = torch.tanh((vel[..., [0, 1, 3]] / h.unsqueeze(-1)) * 2.0) * 0.25
    k = min(4, max(1, pos.shape[1] - 1))
    c_smooth = torch.zeros_like(pos[..., :2])
    if pos.shape[1] > 1:
        c_smooth[:, k:] = (pos[:, k:, :2] - pos[:, :-k, :2]) / (k * h[:, k:].unsqueeze(-1))
        for t in range(1, k):
            c_smooth[:, t] = (pos[:, t, :2] - pos[:, 0, :2]) / (t * h[:, t].unsqueeze(-1))
        c_smooth[:, 0] = c_smooth[:, 1]
    return torch.cat([base, aspect, vel_norm, torch.tanh(c_smooth * 4.0) * 0.25], dim=-1)

def ego_context_features(boxes_norm: torch.Tensor, flow: torch.Tensor, nbr: torch.Tensor | None = None) -> torch.Tensor:
    """(B, T, 4) boxes + (B, T, 3) bg [tx, ty, scale] + optional (B, T, 3) neighbors -> (B, T, 7 or 10)."""
    if flow.shape[-1] == 2:
        flow = F.pad(flow, (0, 1))
    cx = 0.5 * (boxes_norm[..., 0] + boxes_norm[..., 2])
    cy = 0.5 * (boxes_norm[..., 1] + boxes_norm[..., 3])
    h = (boxes_norm[..., 3] - boxes_norm[..., 1]).clamp_min(1e-4)
    cxyh = torch.stack([cx, cy, h], dim=-1)
    d = torch.zeros_like(cxyh)
    if boxes_norm.shape[1] > 1:
        d[:, 1:] = cxyh[:, 1:] - cxyh[:, :-1]
        d[:, 0] = d[:, 1]
    dcx, dcy, dh = d.unbind(-1)

    rel_dx_h = (dcx - (flow[..., 0] + flow[..., 2] * (cx - 0.5))) / h
    ec_dx = torch.tanh(rel_dx_h * 2.0) * 0.25
    ec_dy = torch.tanh(((dcy - (flow[..., 1] + flow[..., 2] * (cy - 0.5))) / h) * 2.0) * 0.25
    ec_dh = torch.tanh(((dh - flow[..., 2] * h) / h) * 2.0) * 0.25
    sm_dx = (
        F.avg_pool1d(F.pad(rel_dx_h.unsqueeze(1), (3, 0), mode="replicate"), 4, stride=1).squeeze(1)
        if boxes_norm.shape[1] >= 4 else rel_dx_h
    )
    ec_dx4 = torch.tanh(sm_dx * 4.0) * 0.25
    bg_s = torch.tanh(flow * flow.new_tensor([20.0, 20.0, 50.0])) * 0.25
    out = torch.cat([torch.stack([ec_dx, ec_dy, ec_dh, ec_dx4], dim=-1), bg_s], dim=-1)
    return torch.cat([out, nbr], dim=-1) if nbr is not None else out


# --- Pedestrian ROI cropping for the visual branch (PyTorch) ---

def ped_roi_coords(obs_boxes_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute padded pedestrian+curb ROI (rx1, ry1, rw, rh) from the last observed box."""
    last = obs_boxes_norm[:, -1, :]
    cx, cy = 0.5 * (last[:, 0] + last[:, 2]), 0.5 * (last[:, 1] + last[:, 3])
    rw = ((last[:, 2] - last[:, 0]).clamp_min(0.02) * 3.0).clamp(0.18, 0.85)
    rh = ((last[:, 3] - last[:, 1]).clamp_min(0.05) * 1.8).clamp(0.18, 0.85)
    return (cx - 0.5 * rw).clamp_min(0.0).minimum(1.0 - rw), (cy - 0.5 * rh).clamp_min(0.0).minimum(1.0 - rh), rw, rh

def remap_boxes_to_roi(boxes: torch.Tensor, rx1: torch.Tensor, ry1: torch.Tensor, rw: torch.Tensor, rh: torch.Tensor) -> torch.Tensor:
    xy_lo = torch.stack([rx1, ry1], dim=-1).unsqueeze(1)
    wh = torch.stack([rw, rh], dim=-1).unsqueeze(1)
    return torch.cat([(boxes[..., :2] - xy_lo) / wh, (boxes[..., 2:] - xy_lo) / wh], dim=-1).clamp(0.0, 1.0)

def crop_ped_context(
    imgs: torch.Tensor,
    obs_boxes_norm: torch.Tensor,
    pred_boxes_norm: torch.Tensor,
    crop_hw: tuple[int, int] = (64, 64),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Crop a padded local pedestrian+curb ROI and remap boxes into crop [0, 1] coords."""
    B, (Hc, Wc) = imgs.shape[0], crop_hw
    rx1, ry1, rw, rh = ped_roi_coords(obs_boxes_norm)
    gx = torch.linspace(0.0, 1.0, Wc, device=imgs.device, dtype=imgs.dtype).view(1, 1, Wc)
    gy = torch.linspace(0.0, 1.0, Hc, device=imgs.device, dtype=imgs.dtype).view(1, Hc, 1)
    grid = torch.stack([
        ((rx1.view(B, 1, 1) + gx * rw.view(B, 1, 1)) * 2.0 - 1.0).expand(B, Hc, Wc),
        ((ry1.view(B, 1, 1) + gy * rh.view(B, 1, 1)) * 2.0 - 1.0).expand(B, Hc, Wc),
    ], dim=-1)
    crops = F.grid_sample(imgs, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return crops, remap_boxes_to_roi(obs_boxes_norm, rx1, ry1, rw, rh), remap_boxes_to_roi(pred_boxes_norm, rx1, ry1, rw, rh)

def traj_heatmaps(obs_c: torch.Tensor, pred_c: torch.Tensor, grid_hw: tuple[int, int] = (6, 6)) -> torch.Tensor:
    """Compute 2-channel fractional box coverage (obs, pred) on a coarse (Hg, Wg) grid."""
    B, (Hg, Wg) = obs_c.shape[0], grid_hw
    ys = torch.linspace(0.0, 1.0, Hg * 4, device=obs_c.device, dtype=obs_c.dtype).view(1, 1, Hg * 4, 1)
    xs = torch.linspace(0.0, 1.0, Wg * 4, device=obs_c.device, dtype=obs_c.dtype).view(1, 1, 1, Wg * 4)

    def _cov(boxes: torch.Tensor) -> torch.Tensor:
        b = boxes[:, :: max(1, boxes.shape[1] // 6), :].clamp(0.0, 1.0)
        x1, y1, x2, y2 = [b[..., i].view(B, -1, 1, 1) for i in range(4)]
        return F.avg_pool2d(((xs >= x1) & (xs <= x2) & (ys >= y1) & (ys <= y2)).any(dim=1, keepdim=True).to(obs_c.dtype), 4, stride=4)

    return torch.cat([_cov(obs_c), _cov(pred_c)], dim=1)


# --- Decision threshold & overlay labels ---

def resolve_threshold(ckpt: dict, thr_override: float | None = None, use_f05: bool = False) -> float:
    if thr_override is not None:
        return float(thr_override)
    return float(ckpt.get("thr_f05", ckpt["thr"]) if use_f05 else ckpt["thr"])

def state_label(p: float, thr: float) -> str:
    return "CROSS" if p >= thr else ("WATCH" if p >= 0.65 * thr else "SAFE")

def risk_color(p: float) -> tuple[int, int, int]:
    return (0, int(255 * min(1.0, 2.0 * (1.0 - p))), int(255 * min(1.0, 2.0 * p)))
