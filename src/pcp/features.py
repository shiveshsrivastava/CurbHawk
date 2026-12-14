"""Scale-normalized box trajectory features (resolution-independent)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .dataset import IMG_H, IMG_W


def normalize_boxes(boxes: torch.Tensor, img_w: float = IMG_W, img_h: float = IMG_H) -> torch.Tensor:
    """(..., 4) pixel x1,y1,x2,y2 -> normalized [0, 1] x1,y1,x2,y2."""
    scale = boxes.new_tensor([img_w, img_h, img_w, img_h])
    return boxes / scale


def boxes_to_motion(boxes_norm: torch.Tensor, rich: bool = False) -> torch.Tensor:
    """(B, T, 4) normalized x1,y1,x2,y2 -> (B, T, 8 or 14) motion features."""
    cx = 0.5 * (boxes_norm[..., 0] + boxes_norm[..., 2])
    cy = 0.5 * (boxes_norm[..., 1] + boxes_norm[..., 3])
    w = (boxes_norm[..., 2] - boxes_norm[..., 0]).clamp_min(1e-4)
    h = (boxes_norm[..., 3] - boxes_norm[..., 1]).clamp_min(1e-4)
    pos = torch.stack([cx, cy, w, h], dim=-1)
    vel = torch.zeros_like(pos)
    vel[:, 1:] = pos[:, 1:] - pos[:, :-1]
    vel[:, 0] = vel[:, 1] if pos.shape[1] > 1 else 0.0
    base = torch.cat([pos, vel], dim=-1)
    if not rich:
        return base

    aspect = (w / h).clamp_max(2.0).unsqueeze(-1) * 0.5
    # Distance-invariant velocities in body-heights per frame (smoothly bounded)
    vel_norm = torch.tanh((vel[..., [0, 1, 3]] / h.unsqueeze(-1)) * 2.0) * 0.25
    # 4-frame smoothed center velocity normalized by height (suppresses 1-frame detector jitter)
    k = min(4, max(1, pos.shape[1] - 1))
    c_smooth = torch.zeros_like(pos[..., :2])
    if pos.shape[1] > 1:
        c_smooth[:, k:] = (pos[:, k:, :2] - pos[:, :-k, :2]) / (k * h[:, k:].unsqueeze(-1))
        for t in range(1, k):
            c_smooth[:, t] = (pos[:, t, :2] - pos[:, 0, :2]) / (t * h[:, t].unsqueeze(-1))
        c_smooth[:, 0] = c_smooth[:, 1]
    c_smooth = torch.tanh(c_smooth * 4.0) * 0.25
    return torch.cat([base, aspect, vel_norm, c_smooth], dim=-1)


def ego_context_features(
    boxes_norm: torch.Tensor,
    flow: torch.Tensor,
    nbr: torch.Tensor | None = None,
) -> torch.Tensor:
    """(B, T, 4) boxes + (B, T, 3) bg [tx, ty, scale] + optional (B, T, 3) neighbors -> (B, T, 7 or 10)."""
    if flow.shape[-1] == 2:
        flow = F.pad(flow, (0, 1))
    cx = 0.5 * (boxes_norm[..., 0] + boxes_norm[..., 2])
    cy = 0.5 * (boxes_norm[..., 1] + boxes_norm[..., 3])
    h = (boxes_norm[..., 3] - boxes_norm[..., 1]).clamp_min(1e-4)
    dcx = torch.zeros_like(cx)
    dcy = torch.zeros_like(cy)
    dh = torch.zeros_like(h)
    if boxes_norm.shape[1] > 1:
        dcx[:, 1:] = cx[:, 1:] - cx[:, :-1]
        dcy[:, 1:] = cy[:, 1:] - cy[:, :-1]
        dh[:, 1:] = h[:, 1:] - h[:, :-1]
        dcx[:, 0], dcy[:, 0], dh[:, 0] = dcx[:, 1], dcy[:, 1], dh[:, 1]

    # Perspective static-world motion at (cx, cy, h) under camera translation + forward looming
    static_dx = flow[..., 0] + flow[..., 2] * (cx - 0.5)
    static_dy = flow[..., 1] + flow[..., 2] * (cy - 0.5)
    static_dh = flow[..., 2] * h

    rel_dx_h = (dcx - static_dx) / h
    ec_dx = torch.tanh(rel_dx_h * 2.0) * 0.25
    ec_dy = torch.tanh(((dcy - static_dy) / h) * 2.0) * 0.25
    ec_dh = torch.tanh(((dh - static_dh) / h) * 2.0) * 0.25

    # 4-frame smoothed ego-compensated lateral velocity (removes 1-frame box jitter)
    if boxes_norm.shape[1] >= 4:
        sm_dx = F.avg_pool1d(F.pad(rel_dx_h.unsqueeze(1), (3, 0), mode="replicate"), kernel_size=4, stride=1).squeeze(1)
    else:
        sm_dx = rel_dx_h
    ec_dx4 = torch.tanh(sm_dx * 4.0) * 0.25

    bg_s = torch.tanh(flow * flow.new_tensor([20.0, 20.0, 50.0])) * 0.25
    out = torch.cat([ec_dx.unsqueeze(-1), ec_dy.unsqueeze(-1), ec_dh.unsqueeze(-1), ec_dx4.unsqueeze(-1), bg_s], dim=-1)
    if nbr is not None:
        out = torch.cat([out, nbr], dim=-1)
    return out
