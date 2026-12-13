"""TrajFusionNet (arXiv:2508.19866)-inspired architecture:

1. TrajPredictor: predicts future `pred_len` bounding boxes from `obs_len` observed boxes.
2. SAM (Sequence Attention Module): Transformer encoder over [observed + predicted] box
   trajectories (+ optional ego speed) with segment embeddings and attention pooling.
3. VAM (Visual Attention Module, optional): Lightweight Visual Attention Network (Large-Kernel
   Attention) over the scene image overlaid with observed & predicted trajectory boxes.
4. Modality Attention: fuses SAM and VAM embeddings into a crossing logit.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .features import boxes_to_motion


class AttnPool(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.score = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.score(x), dim=1)
        return (w * x).sum(dim=1)


class TrajPredictor(nn.Module):
    """Non-autoregressive trajectory prior: observed motion -> future box offsets."""

    def __init__(
        self,
        obs_len: int = 16,
        pred_len: int = 30,
        d_model: int = 64,
        use_speed: bool = False,
        rich_motion: bool = False,
    ):
        super().__init__()
        self.pred_len = pred_len
        self.rich_motion = rich_motion
        motion_dim = 14 if rich_motion else 8
        in_dim = motion_dim + (1 if use_speed else 0)
        self.in_proj = nn.Linear(in_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, obs_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=128, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=1, enable_nested_tensor=False)
        self.pool = AttnPool(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Linear(128, pred_len * 4),
        )

    def forward(self, obs_boxes_norm: torch.Tensor, obs_speed_norm: torch.Tensor | None = None) -> torch.Tensor:
        x = boxes_to_motion(obs_boxes_norm, rich=self.rich_motion)
        if obs_speed_norm is not None:
            x = torch.cat([x, obs_speed_norm], dim=-1)
        h = self.enc(self.in_proj(x) + self.pos[:, : x.shape[1]])
        step_delta = self.head(self.pool(h)).view(x.shape[0], self.pred_len, 4) * 0.05
        return obs_boxes_norm[:, -1:, :] + torch.cumsum(step_delta, dim=1)


class SequenceAttentionModule(nn.Module):
    """SAM: Transformer encoder over [observed, predicted] trajectory + optional speed."""

    def __init__(
        self,
        obs_len: int = 16,
        pred_len: int = 30,
        d_model: int = 64,
        use_speed: bool = False,
        rich_motion: bool = False,
    ):
        super().__init__()
        self.use_speed = use_speed
        self.rich_motion = rich_motion
        motion_dim = 14 if rich_motion else 8
        in_dim = motion_dim + (1 if use_speed else 0)
        total_len = obs_len + pred_len
        self.in_proj = nn.Linear(in_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, total_len, d_model) * 0.02)
        self.seg_emb = nn.Embedding(2, d_model)  # 0 = observed, 1 = predicted
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=128, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.pool = AttnPool(d_model)

    def forward(
        self,
        obs_boxes_norm: torch.Tensor,
        pred_boxes_norm: torch.Tensor,
        obs_speed_norm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, _ = obs_boxes_norm.shape
        P = pred_boxes_norm.shape[1]
        seq = torch.cat([obs_boxes_norm, pred_boxes_norm], dim=1)
        feats = boxes_to_motion(seq, rich=self.rich_motion)
        if self.use_speed:
            if obs_speed_norm is None:
                sp = torch.zeros(B, L + P, 1, device=seq.device, dtype=seq.dtype)
            else:
                last_sp = obs_speed_norm[:, -1:, :].expand(B, P, 1)
                sp = torch.cat([obs_speed_norm, last_sp], dim=1)
            feats = torch.cat([feats, sp], dim=-1)

        seg_ids = torch.cat([
            torch.zeros(L, dtype=torch.long, device=seq.device),
            torch.ones(P, dtype=torch.long, device=seq.device),
        ]).unsqueeze(0)
        h = self.in_proj(feats) + self.pos_emb[:, : L + P] + self.seg_emb(seg_ids)
        return self.pool(self.enc(h))


class LKABlock(nn.Module):
    """Large-Kernel Attention block (Visual Attention Network style)."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.GroupNorm(min(8, dim), dim)
        self.proj1 = nn.Conv2d(dim, dim, 1)
        self.dw = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.dwd = nn.Conv2d(dim, dim, 5, padding=6, dilation=3, groups=dim)
        self.pw = nn.Conv2d(dim, dim, 1)
        self.proj2 = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.proj1(self.norm(x))
        attn = self.pw(self.dwd(self.dw(u)))
        return x + self.proj2(u * attn)


def crop_ped_context(
    imgs: torch.Tensor,
    obs_boxes_norm: torch.Tensor,
    pred_boxes_norm: torch.Tensor,
    crop_hw: tuple[int, int] = (64, 64),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Crop a padded local pedestrian+curb ROI and remap boxes into crop [0, 1] coords."""
    B = imgs.shape[0]
    last = obs_boxes_norm[:, -1, :]  # (B, 4)
    cx = 0.5 * (last[:, 0] + last[:, 2])
    cy = 0.5 * (last[:, 1] + last[:, 3])
    bw = (last[:, 2] - last[:, 0]).clamp_min(0.02)
    bh = (last[:, 3] - last[:, 1]).clamp_min(0.05)

    # Expand horizontally (3x) and vertically (1.8x) with floor so distant peds still see curb/road
    rw = (bw * 3.0).clamp(0.18, 0.85)
    rh = (bh * 1.8).clamp(0.18, 0.85)
    rx1 = (cx - 0.5 * rw).clamp_min(0.0).minimum(1.0 - rw)
    ry1 = (cy - 0.5 * rh).clamp_min(0.0).minimum(1.0 - rh)
    rx2 = rx1 + rw
    ry2 = ry1 + rh

    Hc, Wc = crop_hw
    gx = torch.linspace(0.0, 1.0, Wc, device=imgs.device, dtype=imgs.dtype).view(1, 1, Wc)
    gy = torch.linspace(0.0, 1.0, Hc, device=imgs.device, dtype=imgs.dtype).view(1, Hc, 1)
    # Map [0, 1] crop grid -> [-1, 1] grid_sample coordinates in full image
    grid_x = (rx1.view(B, 1, 1) + gx * rw.view(B, 1, 1)) * 2.0 - 1.0
    grid_y = (ry1.view(B, 1, 1) + gy * rh.view(B, 1, 1)) * 2.0 - 1.0
    grid = torch.stack([grid_x.expand(B, Hc, Wc), grid_y.expand(B, Hc, Wc)], dim=-1)
    crops = F.grid_sample(imgs, grid, mode="bilinear", padding_mode="border", align_corners=False)

    def _remap(boxes: torch.Tensor) -> torch.Tensor:
        out = boxes.clone()
        out[..., 0] = (boxes[..., 0] - rx1.unsqueeze(1)) / rw.unsqueeze(1)
        out[..., 2] = (boxes[..., 2] - rx1.unsqueeze(1)) / rw.unsqueeze(1)
        out[..., 1] = (boxes[..., 1] - ry1.unsqueeze(1)) / rh.unsqueeze(1)
        out[..., 3] = (boxes[..., 3] - ry1.unsqueeze(1)) / rh.unsqueeze(1)
        return out.clamp(0.0, 1.0)

    return crops, _remap(obs_boxes_norm), _remap(pred_boxes_norm)


def render_gpu_overlay(
    imgs: torch.Tensor,
    obs_boxes_norm: torch.Tensor,
    pred_boxes_norm: torch.Tensor,
) -> torch.Tensor:
    """Paint observed (ch +1 green) and predicted (ch +0 red) box masks onto (B, 3, H, W) images."""
    B, _, H, W = imgs.shape
    ys = torch.linspace(0.0, 1.0, H, device=imgs.device, dtype=imgs.dtype).view(1, 1, H, 1)
    xs = torch.linspace(0.0, 1.0, W, device=imgs.device, dtype=imgs.dtype).view(1, 1, 1, W)

    def _box_mask(boxes: torch.Tensor) -> torch.Tensor:
        # Subsample up to 6 boxes along the trajectory for clean, fast rendering
        step = max(1, boxes.shape[1] // 6)
        b = boxes[:, ::step, :].clamp(0.0, 1.0)  # (B, K, 4)
        x1, y1, x2, y2 = [b[..., i].view(B, -1, 1, 1) for i in range(4)]
        inside = (xs >= x1) & (xs <= x2) & (ys >= y1) & (ys <= y2)
        # Keep box perimeter (eroded check) for crisp overlay without hiding background
        pad_x, pad_y = 2.0 / W, 2.0 / H
        inner = (xs >= x1 + pad_x) & (xs <= x2 - pad_x) & (ys >= y1 + pad_y) & (ys <= y2 - pad_y)
        border = (inside & ~inner).any(dim=1, keepdim=True).to(imgs.dtype)
        return border

    obs_mask = _box_mask(obs_boxes_norm)
    pred_mask = _box_mask(pred_boxes_norm)
    out = imgs.clone()
    out[:, 1:2] = torch.maximum(out[:, 1:2], obs_mask)   # green for observed
    out[:, 0:1] = torch.maximum(out[:, 0:1], pred_mask)  # red for predicted
    return out


class VisualAttentionModule(nn.Module):
    """VAM: compact VAN/LKA encoder over trajectory-overlaid local pedestrian+curb crops."""

    def __init__(self, d_model: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1),  # 64x64 -> 32x32
            nn.GELU(),
            LKABlock(24),
            nn.Dropout2d(0.1),
            nn.Conv2d(24, 48, 3, stride=2, padding=1),  # -> 16x16
            nn.GELU(),
            LKABlock(48),
            nn.Dropout2d(0.1),
            nn.Conv2d(48, d_model, 3, stride=2, padding=1),  # -> 8x8
            nn.GELU(),
            LKABlock(d_model),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

    def forward(
        self,
        imgs: torch.Tensor,
        obs_boxes_norm: torch.Tensor,
        pred_boxes_norm: torch.Tensor,
    ) -> torch.Tensor:
        crops, obs_c, pred_c = crop_ped_context(imgs, obs_boxes_norm, pred_boxes_norm)
        overlaid = render_gpu_overlay(crops, obs_c, pred_c)
        return self.net(overlaid)


class TrajFusionNet(nn.Module):
    def __init__(
        self,
        obs_len: int = 16,
        pred_len: int = 30,
        d_model: int = 64,
        use_speed: bool = False,
        use_visual: bool = False,
        rich_motion: bool = False,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.use_speed = use_speed
        self.use_visual = use_visual
        self.rich_motion = rich_motion

        self.traj_pred = TrajPredictor(obs_len, pred_len, d_model=d_model, use_speed=use_speed, rich_motion=rich_motion)
        self.sam = SequenceAttentionModule(obs_len, pred_len, d_model=d_model, use_speed=use_speed, rich_motion=rich_motion)
        self.vam = VisualAttentionModule(d_model=d_model) if use_visual else None
        self.vis_norm = nn.LayerNorm(d_model) if use_visual else None
        self.vis_drop = nn.Dropout(0.3) if use_visual else None
        self.vis_gate = nn.Parameter(torch.zeros(1)) if use_visual else None
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(
        self,
        obs_boxes_norm: torch.Tensor,
        obs_speed_norm: torch.Tensor | None = None,
        imgs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pred_boxes_norm = self.traj_pred(obs_boxes_norm, obs_speed_norm)
        z_sam = self.sam(obs_boxes_norm, pred_boxes_norm, obs_speed_norm)
        if self.vam is not None:
            if imgs is None:
                raise ValueError("VisualAttentionModule enabled, but imgs=None")
            z_vam = self.vis_drop(self.vis_norm(self.vam(imgs, obs_boxes_norm, pred_boxes_norm)))
            z = z_sam + torch.tanh(self.vis_gate) * z_vam
        else:
            z = z_sam
        logit = self.head(z).squeeze(-1)
        return logit, pred_boxes_norm
