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
from torchvision.models import MobileNet_V3_Small_Weights, ResNet18_Weights, mobilenet_v3_small, resnet18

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
    vel_norm = torch.tanh((vel[..., [0, 1, 3]] / h.unsqueeze(-1)) * 2.0) * 0.25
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

    static_dx = flow[..., 0] + flow[..., 2] * (cx - 0.5)
    static_dy = flow[..., 1] + flow[..., 2] * (cy - 0.5)
    static_dh = flow[..., 2] * h

    rel_dx_h = (dcx - static_dx) / h
    ec_dx = torch.tanh(rel_dx_h * 2.0) * 0.25
    ec_dy = torch.tanh(((dcy - static_dy) / h) * 2.0) * 0.25
    ec_dh = torch.tanh(((dh - static_dh) / h) * 2.0) * 0.25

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
        use_context: bool = False,
        poly_traj: bool = False,
    ):
        super().__init__()
        self.pred_len = pred_len
        self.rich_motion = rich_motion
        self.use_context = use_context
        self.poly_traj = poly_traj
        motion_dim = 14 if rich_motion else 8
        in_dim = motion_dim + (1 if use_speed else 0) + (10 if use_context else 0)
        self.in_proj = nn.Linear(in_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, obs_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=128, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=1, enable_nested_tensor=False)
        self.pool = AttnPool(d_model)
        out_dim = 8 if poly_traj else pred_len * 4
        self.head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Linear(128, out_dim),
        )
        if poly_traj:
            t = torch.linspace(1.0 / pred_len, 1.0, pred_len)
            self.register_buffer("poly_basis", torch.stack([t, t * t], dim=0))
            self.register_buffer("step_idx", torch.arange(1, pred_len + 1, dtype=torch.float32).view(1, pred_len, 1))

    def forward(
        self,
        obs_boxes_norm: torch.Tensor,
        obs_speed_norm: torch.Tensor | None = None,
        obs_flow: torch.Tensor | None = None,
        obs_nbr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = boxes_to_motion(obs_boxes_norm, rich=self.rich_motion)
        if obs_speed_norm is not None:
            x = torch.cat([x, obs_speed_norm], dim=-1)
        if self.use_context:
            fl = obs_flow if obs_flow is not None else torch.zeros(*obs_boxes_norm.shape[:2], 3, device=x.device, dtype=x.dtype)
            nb = obs_nbr if obs_nbr is not None else torch.zeros(*obs_boxes_norm.shape[:2], 3, device=x.device, dtype=x.dtype)
            x = torch.cat([x, ego_context_features(obs_boxes_norm, fl, nb)], dim=-1)
        h = self.enc(self.in_proj(x) + self.pos[:, : x.shape[1]])
        if self.poly_traj:
            L = obs_boxes_norm.shape[1]
            if L > 1:
                k = min(6, L - 1)
                v_obs = (obs_boxes_norm[:, -1:, :] - obs_boxes_norm[:, -1 - k : -k, :]) / k
            else:
                v_obs = torch.zeros_like(obs_boxes_norm[:, -1:, :])
            anchor = obs_boxes_norm[:, -1:, :] + v_obs * self.step_idx
            coef = self.head(self.pool(h)).view(x.shape[0], 2, 4) * 0.15
            return anchor + torch.einsum("bkc,kp->bpc", coef, self.poly_basis)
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
        use_context: bool = False,
    ):
        super().__init__()
        self.use_speed = use_speed
        self.rich_motion = rich_motion
        self.use_context = use_context
        motion_dim = 14 if rich_motion else 8
        in_dim = motion_dim + (1 if use_speed else 0) + (10 if use_context else 0)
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
        obs_flow: torch.Tensor | None = None,
        obs_nbr: torch.Tensor | None = None,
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
        if self.use_context:
            fl_obs = obs_flow if obs_flow is not None else torch.zeros(B, L, 3, device=seq.device, dtype=seq.dtype)
            nb_obs = obs_nbr if obs_nbr is not None else torch.zeros(B, L, 3, device=seq.device, dtype=seq.dtype)
            fl = torch.cat([fl_obs, fl_obs[:, -1:, :].expand(B, P, fl_obs.shape[-1])], dim=1)
            nb = torch.cat([nb_obs, nb_obs[:, -1:, :].expand(B, P, 3)], dim=1)
            feats = torch.cat([feats, ego_context_features(seq, fl, nb)], dim=-1)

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


def ped_roi_coords(
    obs_boxes_norm: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute padded pedestrian+curb ROI (rx1, ry1, rw, rh) from the last observed box."""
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
    return rx1, ry1, rw, rh


def remap_boxes_to_roi(
    boxes: torch.Tensor,
    rx1: torch.Tensor,
    ry1: torch.Tensor,
    rw: torch.Tensor,
    rh: torch.Tensor,
) -> torch.Tensor:
    out = boxes.clone()
    out[..., 0] = (boxes[..., 0] - rx1.unsqueeze(1)) / rw.unsqueeze(1)
    out[..., 2] = (boxes[..., 2] - rx1.unsqueeze(1)) / rw.unsqueeze(1)
    out[..., 1] = (boxes[..., 1] - ry1.unsqueeze(1)) / rh.unsqueeze(1)
    out[..., 3] = (boxes[..., 3] - ry1.unsqueeze(1)) / rh.unsqueeze(1)
    return out.clamp(0.0, 1.0)


def crop_ped_context(
    imgs: torch.Tensor,
    obs_boxes_norm: torch.Tensor,
    pred_boxes_norm: torch.Tensor,
    crop_hw: tuple[int, int] = (64, 64),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Crop a padded local pedestrian+curb ROI and remap boxes into crop [0, 1] coords."""
    B = imgs.shape[0]
    rx1, ry1, rw, rh = ped_roi_coords(obs_boxes_norm)

    Hc, Wc = crop_hw
    gx = torch.linspace(0.0, 1.0, Wc, device=imgs.device, dtype=imgs.dtype).view(1, 1, Wc)
    gy = torch.linspace(0.0, 1.0, Hc, device=imgs.device, dtype=imgs.dtype).view(1, Hc, 1)
    # Map [0, 1] crop grid -> [-1, 1] grid_sample coordinates in full image
    grid_x = (rx1.view(B, 1, 1) + gx * rw.view(B, 1, 1)) * 2.0 - 1.0
    grid_y = (ry1.view(B, 1, 1) + gy * rh.view(B, 1, 1)) * 2.0 - 1.0
    grid = torch.stack([grid_x.expand(B, Hc, Wc), grid_y.expand(B, Hc, Wc)], dim=-1)
    crops = F.grid_sample(imgs, grid, mode="bilinear", padding_mode="border", align_corners=False)

    return (
        crops,
        remap_boxes_to_roi(obs_boxes_norm, rx1, ry1, rw, rh),
        remap_boxes_to_roi(pred_boxes_norm, rx1, ry1, rw, rh),
    )


def traj_heatmaps(
    obs_c: torch.Tensor,
    pred_c: torch.Tensor,
    grid_hw: tuple[int, int] = (6, 6),
) -> torch.Tensor:
    """Compute 2-channel fractional box coverage (obs, pred) on a coarse (Hg, Wg) grid."""
    B = obs_c.shape[0]
    Hg, Wg = grid_hw
    H, W = Hg * 4, Wg * 4
    ys = torch.linspace(0.0, 1.0, H, device=obs_c.device, dtype=obs_c.dtype).view(1, 1, H, 1)
    xs = torch.linspace(0.0, 1.0, W, device=obs_c.device, dtype=obs_c.dtype).view(1, 1, 1, W)

    def _cov(boxes: torch.Tensor) -> torch.Tensor:
        step = max(1, boxes.shape[1] // 6)
        b = boxes[:, ::step, :].clamp(0.0, 1.0)
        x1, y1, x2, y2 = [b[..., i].view(B, -1, 1, 1) for i in range(4)]
        inside = ((xs >= x1) & (xs <= x2) & (ys >= y1) & (ys <= y2)).any(dim=1, keepdim=True).to(obs_c.dtype)
        return F.avg_pool2d(inside, kernel_size=4, stride=4)

    return torch.cat([_cov(obs_c), _cov(pred_c)], dim=1)


VIS_BACKBONE_CHANNELS = {"resnet18": 256, "mobilenet_v3_small": 48}


def vis_feat_channels(backbone: str) -> int:
    if backbone not in VIS_BACKBONE_CHANNELS:
        raise ValueError(f"Unsupported vis_backbone {backbone!r}; expected one of {tuple(VIS_BACKBONE_CHANNELS)}")
    return VIS_BACKBONE_CHANNELS[backbone]


class VisualAttentionModule(nn.Module):
    """VAM: frozen CNN backbone features + trajectory spatial coverage + LKA spatial attention."""

    def __init__(self, d_model: int = 64, pretrained: bool = True, backbone: str = "resnet18"):
        super().__init__()
        self.backbone_name = backbone
        feat_ch = vis_feat_channels(backbone)
        if backbone == "resnet18":
            rn = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
            self.backbone = nn.Sequential(rn.conv1, rn.bn1, rn.relu, rn.maxpool, rn.layer1, rn.layer2, rn.layer3)
        else:
            mb = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
            self.backbone = mb.features[:9]
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.proj = nn.Sequential(
            nn.Conv2d(feat_ch + 2, d_model, 1),
            nn.GroupNorm(min(8, d_model), d_model),
            nn.GELU(),
            nn.Dropout2d(0.2),
            LKABlock(d_model),
        )
        self.pool = AttnPool(d_model)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()  # Keep ImageNet BatchNorm stats frozen
        return self

    @torch.no_grad()
    def extract_backbone_feats(self, imgs: torch.Tensor, obs_boxes_norm: torch.Tensor) -> torch.Tensor:
        """Crop 96x96 local pedestrian+curb ROI and run frozen backbone -> (B, C, 6, 6)."""
        crops, _, _ = crop_ped_context(imgs, obs_boxes_norm, obs_boxes_norm, crop_hw=(96, 96))
        return self.backbone((crops - self.img_mean) / self.img_std)

    def forward_from_feats(
        self,
        feat: torch.Tensor,
        obs_boxes_norm: torch.Tensor,
        pred_boxes_norm: torch.Tensor,
    ) -> torch.Tensor:
        rx1, ry1, rw, rh = ped_roi_coords(obs_boxes_norm)
        obs_c = remap_boxes_to_roi(obs_boxes_norm, rx1, ry1, rw, rh)
        pred_c = remap_boxes_to_roi(pred_boxes_norm, rx1, ry1, rw, rh)
        cov = traj_heatmaps(obs_c, pred_c, grid_hw=feat.shape[-2:])  # (B, 2, 6, 6)
        h = self.proj(torch.cat([feat, cov], dim=1))  # (B, d_model, 6, 6)
        return self.pool(h.flatten(2).transpose(1, 2))

    def forward_crops(
        self,
        roi_crops: torch.Tensor,
        obs_boxes_norm: torch.Tensor,
        pred_boxes_norm: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate VAM directly from pre-cropped [0, 1] (B, 3, 96, 96) ROIs (no grid_sample)."""
        feat = self.backbone((roi_crops - self.img_mean) / self.img_std)
        return self.forward_from_feats(feat, obs_boxes_norm, pred_boxes_norm)

    def forward(
        self,
        imgs: torch.Tensor,
        obs_boxes_norm: torch.Tensor,
        pred_boxes_norm: torch.Tensor,
    ) -> torch.Tensor:
        feat = self.extract_backbone_feats(imgs, obs_boxes_norm)
        return self.forward_from_feats(feat, obs_boxes_norm, pred_boxes_norm)


class TrajFusionNet(nn.Module):
    def __init__(
        self,
        obs_len: int = 16,
        pred_len: int = 30,
        d_model: int = 64,
        use_speed: bool = False,
        use_visual: bool = False,
        rich_motion: bool = False,
        use_context: bool = False,
        poly_traj: bool = False,
        pretrained_vis: bool = True,
        vis_backbone: str = "resnet18",
        dropout: float = 0.2,
    ):
        super().__init__()
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.use_speed = use_speed
        self.use_visual = use_visual
        self.rich_motion = rich_motion
        self.use_context = use_context
        self.poly_traj = poly_traj
        self.vis_backbone = vis_backbone

        self.traj_pred = TrajPredictor(
            obs_len, pred_len, d_model=d_model, use_speed=use_speed,
            rich_motion=rich_motion, use_context=False, poly_traj=poly_traj,
        )
        self.sam = SequenceAttentionModule(
            obs_len, pred_len, d_model=d_model, use_speed=use_speed,
            rich_motion=rich_motion, use_context=use_context,
        )
        self.vam = (
            VisualAttentionModule(d_model=d_model, pretrained=pretrained_vis, backbone=vis_backbone)
            if use_visual else None
        )
        self.vis_norm = nn.LayerNorm(d_model) if use_visual else None
        self.vis_drop = nn.Dropout(0.4) if use_visual else None
        self.vis_gate = nn.Parameter(torch.zeros(1)) if use_visual else None
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward_mobile(
        self,
        obs_boxes_norm: torch.Tensor,
        obs_flow: torch.Tensor | None = None,
        obs_nbr: torch.Tensor | None = None,
        roi_crops: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """GridSample-free forward pass taking pre-cropped (B, 3, 96, 96) ROIs for mobile export."""
        pred_boxes_norm = self.traj_pred(obs_boxes_norm, None)
        sam_pred = pred_boxes_norm.detach() if self.poly_traj else pred_boxes_norm
        z = self.sam(obs_boxes_norm, sam_pred, None, obs_flow, obs_nbr)
        if self.vam is not None:
            if roi_crops is None:
                raise ValueError("roi_crops required when use_visual=True in forward_mobile")
            v_emb = self.vam.forward_crops(roi_crops, obs_boxes_norm, pred_boxes_norm.detach())
            z = z + torch.tanh(self.vis_gate) * self.vis_drop(self.vis_norm(v_emb))
        return self.head(z).squeeze(-1), pred_boxes_norm

    def forward(
        self,
        obs_boxes_norm: torch.Tensor,
        obs_speed_norm: torch.Tensor | None = None,
        imgs: torch.Tensor | None = None,
        skip_vam: bool = False,
        obs_flow: torch.Tensor | None = None,
        obs_nbr: torch.Tensor | None = None,
        vis_feats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pred_boxes_norm = self.traj_pred(obs_boxes_norm, obs_speed_norm)
        sam_pred = pred_boxes_norm.detach() if self.poly_traj else pred_boxes_norm
        z_sam = self.sam(obs_boxes_norm, sam_pred, obs_speed_norm, obs_flow, obs_nbr)
        if self.vam is not None and not skip_vam:
            if vis_feats is not None:
                v_emb = self.vam.forward_from_feats(vis_feats, obs_boxes_norm, pred_boxes_norm.detach())
            elif imgs is not None:
                v_emb = self.vam(imgs, obs_boxes_norm, pred_boxes_norm.detach())
            else:
                raise ValueError("VisualAttentionModule enabled, but both imgs and vis_feats are None")
            z_vam = self.vis_drop(self.vis_norm(v_emb))
            z = z_sam + torch.tanh(self.vis_gate) * z_vam
        else:
            z = z_sam
        logit = self.head(z).squeeze(-1)
        return logit, pred_boxes_norm
