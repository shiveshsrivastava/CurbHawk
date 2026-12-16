"""TrajFusionNet-inspired architecture: TrajPredictor + SAM + optional LKA VAM."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, ResNet18_Weights, mobilenet_v3_small, resnet18

from .dataset import IMG_H, IMG_W

VIS_BACKBONE_CHANNELS = {"resnet18": 256, "mobilenet_v3_small": 48}


def normalize_boxes(boxes: torch.Tensor, img_w: float = IMG_W, img_h: float = IMG_H) -> torch.Tensor:
    return boxes / boxes.new_tensor([img_w, img_h, img_w, img_h])


def vis_feat_channels(backbone: str) -> int:
    if backbone not in VIS_BACKBONE_CHANNELS:
        raise ValueError(f"Unsupported vis_backbone {backbone!r}; expected one of {tuple(VIS_BACKBONE_CHANNELS)}")
    return VIS_BACKBONE_CHANNELS[backbone]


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


def _append_context(
    feats: torch.Tensor,
    boxes_norm: torch.Tensor,
    obs_flow: torch.Tensor | None,
    obs_nbr: torch.Tensor | None,
    pred_len: int = 0,
) -> torch.Tensor:
    B, L = boxes_norm.shape[0], boxes_norm.shape[1] - pred_len
    fl = obs_flow if obs_flow is not None else feats.new_zeros(B, L, 3)
    nb = obs_nbr if obs_nbr is not None else feats.new_zeros(B, L, 3)
    if pred_len:
        fl = torch.cat([fl, fl[:, -1:, :].expand(B, pred_len, fl.shape[-1])], dim=1)
        nb = torch.cat([nb, nb[:, -1:, :].expand(B, pred_len, 3)], dim=1)
    return torch.cat([feats, ego_context_features(boxes_norm, fl, nb)], dim=-1)


class AttnPool(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.score = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (torch.softmax(self.score(x), dim=1) * x).sum(dim=1)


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
        self.pred_len, self.rich_motion, self.use_context, self.poly_traj = pred_len, rich_motion, use_context, poly_traj
        in_dim = (14 if rich_motion else 8) + int(use_speed) + (10 if use_context else 0)
        self.in_proj = nn.Linear(in_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, obs_len, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(d_model, 4, 128, 0.1, "gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, 1, enable_nested_tensor=False)
        self.pool = AttnPool(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(), nn.Linear(128, 8 if poly_traj else pred_len * 4))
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
            x = _append_context(x, obs_boxes_norm, obs_flow, obs_nbr)
        h = self.enc(self.in_proj(x) + self.pos[:, : x.shape[1]])
        if self.poly_traj:
            L = obs_boxes_norm.shape[1]
            k = min(6, L - 1)
            v_obs = (obs_boxes_norm[:, -1:, :] - obs_boxes_norm[:, -1 - k : -k, :]) / k if L > 1 else torch.zeros_like(obs_boxes_norm[:, -1:, :])
            coef = self.head(self.pool(h)).view(x.shape[0], 2, 4) * 0.15
            return obs_boxes_norm[:, -1:, :] + v_obs * self.step_idx + torch.einsum("bkc,kp->bpc", coef, self.poly_basis)
        return obs_boxes_norm[:, -1:, :] + torch.cumsum(self.head(self.pool(h)).view(x.shape[0], self.pred_len, 4) * 0.05, dim=1)


class SequenceAttentionModule(nn.Module):
    """SAM: Transformer encoder over [observed, predicted] trajectory + optional speed/context."""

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
        self.use_speed, self.rich_motion, self.use_context = use_speed, rich_motion, use_context
        in_dim = (14 if rich_motion else 8) + int(use_speed) + (10 if use_context else 0)
        self.in_proj = nn.Linear(in_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, obs_len + pred_len, d_model) * 0.02)
        self.seg_emb = nn.Embedding(2, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model, 4, 128, 0.1, "gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, 2, enable_nested_tensor=False)
        self.pool = AttnPool(d_model)

    def forward(
        self,
        obs_boxes_norm: torch.Tensor,
        pred_boxes_norm: torch.Tensor,
        obs_speed_norm: torch.Tensor | None = None,
        obs_flow: torch.Tensor | None = None,
        obs_nbr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, P = obs_boxes_norm.shape[0], obs_boxes_norm.shape[1], pred_boxes_norm.shape[1]
        seq = torch.cat([obs_boxes_norm, pred_boxes_norm], dim=1)
        feats = boxes_to_motion(seq, rich=self.rich_motion)
        if self.use_speed:
            sp = seq.new_zeros(B, L + P, 1) if obs_speed_norm is None else torch.cat([obs_speed_norm, obs_speed_norm[:, -1:, :].expand(B, P, 1)], dim=1)
            feats = torch.cat([feats, sp], dim=-1)
        if self.use_context:
            feats = _append_context(feats, seq, obs_flow, obs_nbr, pred_len=P)
        seg_ids = torch.cat([torch.zeros(L, dtype=torch.long, device=seq.device), torch.ones(P, dtype=torch.long, device=seq.device)]).unsqueeze(0)
        return self.pool(self.enc(self.in_proj(feats) + self.pos_emb[:, : L + P] + self.seg_emb(seg_ids)))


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
        return x + self.proj2(u * self.pw(self.dwd(self.dw(u))))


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
            self.backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None).features[:9]
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.proj = nn.Sequential(
            nn.Conv2d(feat_ch + 2, d_model, 1), nn.GroupNorm(min(8, d_model), d_model),
            nn.GELU(), nn.Dropout2d(0.2), LKABlock(d_model),
        )
        self.pool = AttnPool(d_model)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def extract_backbone_feats(self, imgs: torch.Tensor, obs_boxes_norm: torch.Tensor) -> torch.Tensor:
        crops, _, _ = crop_ped_context(imgs, obs_boxes_norm, obs_boxes_norm, crop_hw=(96, 96))
        return self.backbone((crops - self.img_mean) / self.img_std)

    def forward_from_feats(self, feat: torch.Tensor, obs_boxes_norm: torch.Tensor, pred_boxes_norm: torch.Tensor) -> torch.Tensor:
        rx1, ry1, rw, rh = ped_roi_coords(obs_boxes_norm)
        cov = traj_heatmaps(remap_boxes_to_roi(obs_boxes_norm, rx1, ry1, rw, rh), remap_boxes_to_roi(pred_boxes_norm, rx1, ry1, rw, rh), feat.shape[-2:])
        return self.pool(self.proj(torch.cat([feat, cov], dim=1)).flatten(2).transpose(1, 2))

    def forward_crops(self, roi_crops: torch.Tensor, obs_boxes_norm: torch.Tensor, pred_boxes_norm: torch.Tensor) -> torch.Tensor:
        return self.forward_from_feats(self.backbone((roi_crops - self.img_mean) / self.img_std), obs_boxes_norm, pred_boxes_norm)

    def forward(self, imgs: torch.Tensor, obs_boxes_norm: torch.Tensor, pred_boxes_norm: torch.Tensor) -> torch.Tensor:
        return self.forward_from_feats(self.extract_backbone_feats(imgs, obs_boxes_norm), obs_boxes_norm, pred_boxes_norm)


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
        self.obs_len, self.pred_len, self.use_speed = obs_len, pred_len, use_speed
        self.use_visual, self.rich_motion, self.use_context = use_visual, rich_motion, use_context
        self.poly_traj, self.vis_backbone = poly_traj, vis_backbone

        self.traj_pred = TrajPredictor(obs_len, pred_len, d_model, use_speed, rich_motion, False, poly_traj)
        self.sam = SequenceAttentionModule(obs_len, pred_len, d_model, use_speed, rich_motion, use_context)
        self.vam = VisualAttentionModule(d_model, pretrained_vis, vis_backbone) if use_visual else None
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
        return self.forward(obs_boxes_norm, obs_flow=obs_flow, obs_nbr=obs_nbr, roi_crops=roi_crops)

    def forward(
        self,
        obs_boxes_norm: torch.Tensor,
        obs_speed_norm: torch.Tensor | None = None,
        imgs: torch.Tensor | None = None,
        skip_vam: bool = False,
        obs_flow: torch.Tensor | None = None,
        obs_nbr: torch.Tensor | None = None,
        vis_feats: torch.Tensor | None = None,
        roi_crops: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pred_boxes_norm = self.traj_pred(obs_boxes_norm, obs_speed_norm)
        sam_pred = pred_boxes_norm.detach() if self.poly_traj else pred_boxes_norm
        z = self.sam(obs_boxes_norm, sam_pred, obs_speed_norm, obs_flow, obs_nbr)
        if self.vam is not None and not skip_vam:
            pred_det = pred_boxes_norm.detach()
            if vis_feats is not None:
                v_emb = self.vam.forward_from_feats(vis_feats, obs_boxes_norm, pred_det)
            elif roi_crops is not None:
                v_emb = self.vam.forward_crops(roi_crops, obs_boxes_norm, pred_det)
            elif imgs is not None:
                v_emb = self.vam(imgs, obs_boxes_norm, pred_det)
            else:
                raise ValueError("VisualAttentionModule enabled, but imgs, vis_feats, and roi_crops are all None")
            z = z + torch.tanh(self.vis_gate) * self.vis_drop(self.vis_norm(v_emb))
        return self.head(z).squeeze(-1), pred_boxes_norm
