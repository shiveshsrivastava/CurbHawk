import tempfile
from pathlib import Path
import numpy as np
import torch

from pcp.dataset import Track, _build_neighbor_lookup, _track_neighbor_features, build_samples
from pcp.infer import _frame_neighbors, _resolve_threshold, _smooth_boxes, _smooth_probs, _state_label, export_trajfusion_onnx
from pcp.model import TrajFusionNet, boxes_to_motion, crop_ped_context, ego_context_features, normalize_boxes
from pcp.train import _boxes_to_yolo_lines, _calibrate_logits, _random_hflip, train_model


def _make_track(n=120, crossing=1, event_frame=90, gap_at=None, cross_start=None):
    frames = np.arange(n, dtype=np.int32)
    if gap_at is not None:
        frames = np.r_[frames[:gap_at], frames[gap_at:] + 5]
    boxes = np.stack([100 + frames, np.full(n, 200), 140 + frames, np.full(n, 320)], axis=1).astype(np.float32)
    cn = np.zeros(n, dtype=np.int8)
    if cross_start is not None:
        cn[cross_start:] = 1
    return Track(
        dataset="pie", split="train", video_key="set01_video_0001", video_path="set01/video_0001.mp4",
        ped_id="p1", frames=frames, boxes=boxes, occlusion=np.zeros(n, np.int8),
        crossing=crossing, event_frame=event_frame, cross_now=cn,
        speed_obd=np.full(n, 20.0, dtype=np.float32),
    )


def test_tte_sampling_and_future_mask():
    t = _make_track(n=120, crossing=1, event_frame=90)
    b = build_samples([t], obs_len=16, pred_len=30, sampling="tte", tte_range=(30, 60), tte_stride=6)
    assert len(b) == 6
    assert list(b.tte) == [30, 36, 42, 48, 54, 60]
    assert b.fut_boxes.shape == (6, 30, 4)
    assert b.fut_mask.all()
    assert (b.label == 1).all()


def test_horizon_sampling_covers_full_non_crossing_track():
    t_nc = _make_track(n=120, crossing=0, event_frame=-1)
    b_nc = build_samples([t_nc], obs_len=16, pred_len=30, sampling="horizon", neg_stride=10)
    assert len(b_nc) >= 8
    assert (b_nc.label == 0).all()
    # Early and late parts of the track are both represented (not only last_frame-2)
    assert b_nc.end_frame.min() < 30 and b_nc.end_frame.max() > 90


def test_horizon_sampling_labels_imminent_and_active_crossing():
    t_c = _make_track(n=120, crossing=1, event_frame=90, cross_start=90)
    b_c = build_samples([t_c], obs_len=16, pred_len=30, sampling="horizon", horizon=30, pos_stride=1, neg_stride=1)
    # Positive for frames in [60, 119], negative before 45 (horizon+15 buffer)
    pos_frames = b_c.end_frame[b_c.label == 1]
    neg_frames = b_c.end_frame[b_c.label == 0]
    assert pos_frames.min() == 60 and pos_frames.max() == 119
    assert neg_frames.max() < 45


def test_skips_frame_gaps():
    t = _make_track(n=120, crossing=1, event_frame=100, gap_at=60)
    b = build_samples([t], obs_len=16, pred_len=30, sampling="tte")
    assert list(b.tte) == [42, 48, 54, 60]


def test_trajfusion_sam_and_vam_shapes_and_grads():
    obs = normalize_boxes(torch.tensor(_make_track().boxes[:16]).unsqueeze(0).repeat(4, 1, 1))
    spd = torch.randn(4, 16, 1)
    imgs = torch.rand(4, 3, 180, 320)

    m_sam = TrajFusionNet(obs_len=16, pred_len=30, use_speed=True, use_visual=False)
    logit, pred_b = m_sam(obs, spd)
    assert logit.shape == (4,) and pred_b.shape == (4, 30, 4)
    (logit.sum() + pred_b.sum()).backward()

    m_vis = TrajFusionNet(
        obs_len=16, pred_len=30, use_speed=False, use_visual=True,
        rich_motion=True, use_context=True, poly_traj=True,
    )
    fl = torch.randn(4, 16, 3) * 0.01
    nb = torch.rand(4, 16, 3)
    logit_skip, _ = m_vis(obs, skip_vam=True, obs_flow=fl, obs_nbr=nb)
    assert logit_skip.shape == (4,)
    logit_v, pred_bv = m_vis(obs, imgs=imgs, obs_flow=fl, obs_nbr=nb)
    assert logit_v.shape == (4,) and pred_bv.shape == (4, 30, 4)
    (logit_v.sum() + pred_bv.sum()).backward()
    assert m_vis.vis_gate.grad is not None
    # Verify fast precomputed vis_feats path matches image path identically in eval()
    m_vis.eval()
    with torch.no_grad():
        vf = m_vis.vam.extract_backbone_feats(imgs, obs)
        logit_e1, pred_e1 = m_vis(obs, imgs=imgs, obs_flow=fl, obs_nbr=nb)
        logit_e2, pred_e2 = m_vis(obs, vis_feats=vf, obs_flow=fl, obs_nbr=nb)
    assert torch.allclose(logit_e1, logit_e2, atol=1e-5) and torch.allclose(pred_e1, pred_e2, atol=1e-5)

    m_mb = TrajFusionNet(
        use_visual=True, pretrained_vis=False, rich_motion=True, use_context=True,
        poly_traj=True, vis_backbone="mobilenet_v3_small",
    ).eval()
    with torch.no_grad():
        crops, _, _ = crop_ped_context(imgs, obs, obs, crop_hw=(96, 96))
        l_img, p_img = m_mb(obs, imgs=imgs, obs_flow=fl, obs_nbr=nb)
        l_mob, p_mob = m_mb.forward_mobile(obs, fl, nb, crops)
    assert l_img.shape == (4,) and torch.allclose(l_img, l_mob, atol=1e-5) and torch.allclose(p_img, p_mob, atol=1e-5)


def test_motion_features_shape():
    b = torch.rand(3, 16, 4)
    assert boxes_to_motion(b).shape == (3, 16, 8)
    assert boxes_to_motion(b, rich=True).shape == (3, 16, 14)
    fl = torch.zeros(3, 16, 3)
    nb = torch.zeros(3, 16, 3)
    assert ego_context_features(b, fl, nb).shape == (3, 16, 10)
    # Static pedestrian under pure forward looming: dcx = alpha*(cx-0.5), dh = alpha*h -> ec_dx = ec_dh = 0
    alpha = 0.01
    cx = torch.full((1, 16), 0.8)
    h = 0.2 * torch.pow(1.0 + alpha, torch.arange(16, dtype=torch.float32)).unsqueeze(0)
    cx_seq = 0.5 + (cx - 0.5) * torch.pow(1.0 + alpha, torch.arange(16, dtype=torch.float32)).unsqueeze(0)
    # Linearized static step matching discrete frame diff
    static_b = torch.stack([cx_seq - 0.05, torch.full_like(cx_seq, 0.4), cx_seq + 0.05, 0.4 + h], dim=-1)
    fl_s = torch.zeros(1, 16, 3)
    fl_s[:, :, 2] = alpha
    ctx = ego_context_features(static_b, fl_s)
    assert ctx[0, 5:, 0].abs().max() < 0.01 and ctx[0, 5:, 2].abs().max() < 0.01


def test_calibrate_logits_returns_valid_params():
    logits = np.array([-3.0, -2.0, 2.0, 3.0], dtype=np.float32)
    y = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    t, b = _calibrate_logits(logits, y)
    assert 0.3 <= t <= 5.0 and -2.0 <= b <= 2.0


def test_train_checkpoint_roundtrip():
    pos = [_make_track(n=120, crossing=1, event_frame=90, cross_start=90) for _ in range(3)]
    neg = [_make_track(n=120, crossing=0, event_frame=-1) for _ in range(3)]
    tr = build_samples(pos + neg, obs_len=16, pred_len=30, sampling="horizon", horizon=30, pos_stride=4, neg_stride=4)
    splits = {"train": tr, "val": tr, "test_pie": tr}
    ckpt, info, eval_res = train_model(splits, epochs=2, bs=16, device="cpu")
    assert "test_pie" in eval_res and 0.0 <= info["thr"] <= 1.0

    m = TrajFusionNet(**ckpt["cfg"]).eval()
    m.load_state_dict(ckpt["state_dict"])
    x = normalize_boxes(torch.from_numpy(tr.obs_boxes[:4]))
    with torch.no_grad():
        logit, pred = m(x)
    assert logit.shape == (4,) and pred.shape == (4, 30, 4)


def test_random_hflip_mirrors_boxes_and_images():
    obs = torch.tensor([[[0.1, 0.2, 0.3, 0.8]] * 16], dtype=torch.float32)
    fut = torch.tensor([[[0.2, 0.2, 0.4, 0.8]] * 30], dtype=torch.float32)
    imgs = torch.arange(3 * 4 * 6, dtype=torch.float32).reshape(1, 3, 4, 6)
    torch.manual_seed(0)
    # Run enough times to observe both flipped and unflipped or force seed where flip=True
    for s in range(10):
        torch.manual_seed(s)
        fo, ff, fi, _, _ = _random_hflip(obs, fut, imgs)
        if not torch.allclose(fo, obs):
            assert torch.allclose(fo[0, :, 0], torch.full((16,), 0.7))
            assert torch.allclose(fo[0, :, 2], torch.full((16,), 0.9))
            assert torch.allclose(ff[0, :, 0], torch.full((30,), 0.6))
            assert torch.allclose(ff[0, :, 2], torch.full((30,), 0.8))
            assert torch.equal(fi[0], imgs[0].flip(-1))
            break
    else:
        raise AssertionError("Expected at least one horizontal flip")


def test_smooth_probs_ema_and_reset():
    keys = [(1, 10), (1, 11), (1, 15), (2, 10)]
    raw = np.array([0.8, 0.2, 0.6, 0.4], dtype=np.float32)
    sm = _smooth_probs(keys, raw, alpha=0.5)
    assert np.isclose(sm[(1, 10)], 0.8)
    assert np.isclose(sm[(1, 11)], 0.5)  # 0.5*0.2 + 0.5*0.8
    assert np.isclose(sm[(1, 15)], 0.6)  # gap resets EMA
    assert np.isclose(sm[(2, 10)], 0.4)  # new track resets EMA


def test_resolve_threshold():
    ckpt = {"thr": 0.40, "thr_f05": 0.64}
    assert _resolve_threshold(ckpt) == 0.40
    assert _resolve_threshold(ckpt, use_f05=True) == 0.64
    assert _resolve_threshold(ckpt, thr_override=0.50, use_f05=True) == 0.50
    assert _resolve_threshold({"thr": 0.32}, use_f05=True) == 0.32


def test_state_label():
    assert _state_label(0.10, 0.70) == "SAFE"
    assert _state_label(0.50, 0.70) == "WATCH"
    assert _state_label(0.70, 0.70) == "CROSS"
    assert _state_label(0.92, 0.70) == "CROSS"


def test_causal_smooth_boxes_zero_lookahead():
    bx = np.array([[i * 10, 100, i * 10 + 40, 220] for i in range(8)], dtype=np.float32)
    bx_mod = bx.copy()
    bx_mod[5:] += 500.0
    sm_a = _smooth_boxes(bx, k=5, causal=True)
    sm_b = _smooth_boxes(bx_mod, k=5, causal=True)
    assert np.allclose(sm_a[:5], sm_b[:5])
    assert np.allclose(sm_a[4], bx[:5].mean(0))


def test_frame_neighbors_matches_offline_batch():
    t1 = _make_track(n=20, crossing=0, event_frame=-1)
    t2 = _make_track(n=20, crossing=0, event_frame=-1)
    t2.ped_id = "p2"
    t2.boxes = t2.boxes + np.array([60.0, 0.0, 60.0, 0.0], dtype=np.float32)
    by_vf = _build_neighbor_lookup([t1, t2])
    off1 = _track_neighbor_features(t1, by_vf)

    prev = {}
    on1 = []
    for i in range(20):
        cur = {1: t1.boxes[i], 2: t2.boxes[i]}
        vecs, prev = _frame_neighbors(cur, prev, int(t1.frames[i]), (1920, 1080))
        on1.append(vecs[1])
    on1 = np.stack(on1)
    assert np.allclose(on1[1:], off1[1:], atol=1e-6)
    solo, _ = _frame_neighbors({1: t1.boxes[0]}, {}, 0, (1920, 1080))
    assert np.allclose(solo[1], np.array([0.0, 1.0, 0.0], dtype=np.float32))


def test_boxes_to_yolo_lines_clip_and_norm():
    boxes = np.array([[-10.0, 200.0, 190.0, 400.0], [100.0, 100.0, 100.0, 200.0]], dtype=np.float32)
    lines = _boxes_to_yolo_lines(boxes, img_w=1000, img_h=1000)
    assert len(lines) == 1
    cls, cx, cy, w, h = lines[0].split()
    assert cls == "0"
    assert np.isclose(float(cx), 0.095) and np.isclose(float(cy), 0.3)
    assert np.isclose(float(w), 0.19) and np.isclose(float(h), 0.2)


def test_export_trajfusion_onnx_parity():
    cfg = {
        "obs_len": 16, "pred_len": 30, "use_speed": False, "use_visual": True,
        "rich_motion": True, "use_context": True, "poly_traj": True,
        "vis_backbone": "mobilenet_v3_small",
    }
    net = TrajFusionNet(**cfg, pretrained_vis=False).eval()
    ckpt = {
        "state_dict": net.state_dict(), "cfg": cfg,
        "thr": 0.4, "thr_f05": 0.7, "cal_temp": 1.5, "cal_bias": 0.1,
    }
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "mob.pt"
        torch.save(ckpt, p)
        info = export_trajfusion_onnx(p, Path(td) / "out")
        assert Path(info["onnx"]).exists()
        assert info["max_prob_diff"] < 1e-4 and info["max_pred_diff"] < 1e-4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")

