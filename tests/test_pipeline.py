import tempfile
from pathlib import Path
import numpy as np
import torch

from pcp.dataset import Track, _build_neighbor_lookup, _track_neighbor_features, build_samples
from pcp.infer import OnlinePredictor, _frame_neighbors, _resolve_threshold, _state_label, export_trajfusion_onnx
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
    return Track("pie", "train", "set01_video_0001", "set01/video_0001.mp4", "p1", frames, boxes, np.zeros(n, np.int8), crossing, event_frame, cn, np.full(n, 20.0, np.float32))


def test_tte_sampling_and_future_mask():
    b = build_samples([_make_track()], obs_len=16, pred_len=30, sampling="tte", tte_range=(30, 60), tte_stride=6)
    assert len(b) == 6 and list(b.tte) == [30, 36, 42, 48, 54, 60]
    assert b.fut_boxes.shape == (6, 30, 4) and b.fut_mask.all() and (b.label == 1).all()


def test_horizon_sampling_covers_full_non_crossing_track():
    b = build_samples([_make_track(crossing=0, event_frame=-1)], obs_len=16, pred_len=30, sampling="horizon", neg_stride=10)
    assert len(b) >= 8 and (b.label == 0).all() and b.end_frame.min() < 30 and b.end_frame.max() > 90


def test_horizon_sampling_labels_imminent_and_active_crossing():
    b = build_samples([_make_track(cross_start=90)], obs_len=16, pred_len=30, sampling="horizon", horizon=30, pos_stride=1, neg_stride=1)
    pos, neg = b.end_frame[b.label == 1], b.end_frame[b.label == 0]
    assert pos.min() == 60 and pos.max() == 119 and neg.max() < 45


def test_skips_frame_gaps():
    b = build_samples([_make_track(event_frame=100, gap_at=60)], obs_len=16, pred_len=30, sampling="tte")
    assert list(b.tte) == [42, 48, 54, 60]


def test_trajfusion_sam_and_vam_shapes_and_grads():
    obs = normalize_boxes(torch.tensor(_make_track().boxes[:16]).unsqueeze(0).repeat(4, 1, 1))
    spd, imgs = torch.randn(4, 16, 1), torch.rand(4, 3, 180, 320)
    fl, nb = torch.randn(4, 16, 3) * 0.01, torch.rand(4, 16, 3)

    m_sam = TrajFusionNet(obs_len=16, pred_len=30, use_speed=True, use_visual=False)
    logit, pred_b = m_sam(obs, spd)
    assert logit.shape == (4,) and pred_b.shape == (4, 30, 4)
    (logit.sum() + pred_b.sum()).backward()

    m_vis = TrajFusionNet(use_visual=True, rich_motion=True, use_context=True, poly_traj=True)
    assert m_vis(obs, skip_vam=True, obs_flow=fl, obs_nbr=nb)[0].shape == (4,)
    logit_v, pred_bv = m_vis(obs, imgs=imgs, obs_flow=fl, obs_nbr=nb)
    assert logit_v.shape == (4,) and pred_bv.shape == (4, 30, 4)
    (logit_v.sum() + pred_bv.sum()).backward()
    assert m_vis.vis_gate.grad is not None

    m_vis.eval()
    with torch.no_grad():
        vf = m_vis.vam.extract_backbone_feats(imgs, obs)
        l1, p1 = m_vis(obs, imgs=imgs, obs_flow=fl, obs_nbr=nb)
        l2, p2 = m_vis(obs, vis_feats=vf, obs_flow=fl, obs_nbr=nb)
    assert torch.allclose(l1, l2, atol=1e-5) and torch.allclose(p1, p2, atol=1e-5)

    m_mb = TrajFusionNet(use_visual=True, pretrained_vis=False, rich_motion=True, use_context=True, poly_traj=True, vis_backbone="mobilenet_v3_small").eval()
    with torch.no_grad():
        crops, _, _ = crop_ped_context(imgs, obs, obs, crop_hw=(96, 96))
        lm1, pm1 = m_mb(obs, imgs=imgs, obs_flow=fl, obs_nbr=nb)
        lm2, pm2 = m_mb.forward_mobile(obs, fl, nb, crops)
    assert lm1.shape == (4,) and torch.allclose(lm1, lm2, atol=1e-5) and torch.allclose(pm1, pm2, atol=1e-5)


def test_motion_features_shape():
    b = torch.rand(3, 16, 4)
    assert boxes_to_motion(b).shape == (3, 16, 8) and boxes_to_motion(b, rich=True).shape == (3, 16, 14)
    assert ego_context_features(b, torch.zeros(3, 16, 3), torch.zeros(3, 16, 3)).shape == (3, 16, 10)
    alpha = 0.01
    pows = torch.pow(1.0 + alpha, torch.arange(16, dtype=torch.float32)).unsqueeze(0)
    h, cx_seq = 0.2 * pows, 0.5 + 0.3 * pows
    static_b = torch.stack([cx_seq - 0.05, torch.full_like(cx_seq, 0.4), cx_seq + 0.05, 0.4 + h], dim=-1)
    fl_s = torch.zeros(1, 16, 3)
    fl_s[:, :, 2] = alpha
    ctx = ego_context_features(static_b, fl_s)
    assert ctx[0, 5:, 0].abs().max() < 0.01 and ctx[0, 5:, 2].abs().max() < 0.01


def test_calibrate_logits_returns_valid_params():
    t, b = _calibrate_logits(np.array([-3.0, -2.0, 2.0, 3.0], np.float32), np.array([0.0, 0.0, 1.0, 1.0], np.float32))
    assert 0.3 <= t <= 5.0 and -2.0 <= b <= 2.0


def test_train_checkpoint_roundtrip():
    pos = [_make_track(cross_start=90) for _ in range(3)]
    neg = [_make_track(crossing=0, event_frame=-1) for _ in range(3)]
    tr = build_samples(pos + neg, obs_len=16, pred_len=30, sampling="horizon", horizon=30, pos_stride=4, neg_stride=4)
    ckpt, info, eval_res = train_model({"train": tr, "val": tr, "test_pie": tr}, epochs=2, bs=16, device="cpu")
    assert "test_pie" in eval_res and 0.0 <= info["thr"] <= 1.0
    m = TrajFusionNet(**ckpt["cfg"]).eval()
    m.load_state_dict(ckpt["state_dict"])
    with torch.no_grad():
        logit, pred = m(normalize_boxes(torch.from_numpy(tr.obs_boxes[:4])))
    assert logit.shape == (4,) and pred.shape == (4, 30, 4)


def test_random_hflip_mirrors_boxes_and_images():
    obs = torch.tensor([[[0.1, 0.2, 0.3, 0.8]] * 16], dtype=torch.float32)
    fut = torch.tensor([[[0.2, 0.2, 0.4, 0.8]] * 30], dtype=torch.float32)
    imgs = torch.arange(3 * 4 * 6, dtype=torch.float32).reshape(1, 3, 4, 6)
    for s in range(10):
        torch.manual_seed(s)
        fo, ff, fi, _, _ = _random_hflip(obs, fut, imgs)
        if not torch.allclose(fo, obs):
            assert torch.allclose(fo[0, :, 0], torch.full((16,), 0.7)) and torch.allclose(fo[0, :, 2], torch.full((16,), 0.9))
            assert torch.allclose(ff[0, :, 0], torch.full((30,), 0.6)) and torch.allclose(ff[0, :, 2], torch.full((30,), 0.8))
            assert torch.equal(fi[0], imgs[0].flip(-1))
            return
    raise AssertionError("Expected at least one horizontal flip")


def test_online_predictor_causal_smoothing_and_gap_reset():
    p = OnlinePredictor.__new__(OnlinePredictor)
    p.smooth_k, p.obs_len, p._tracks, p.total_tracks_seen = 5, 16, {}, 0
    bx = np.array([[i * 10, 100, i * 10 + 40, 220] for i in range(6)], dtype=np.float32)
    out = [p._update_track_obs(1, bx[i], i, (0.0, 0.0, 0.0)) for i in range(5)]
    assert np.allclose(out[4], bx[:5].mean(0))
    p._tracks[1].ema = 0.8
    p._update_track_obs(1, bx[5], 10, (0.0, 0.0, 0.0))  # gap resets history & EMA
    assert len(p._tracks[1].box_hist) == 1 and p._tracks[1].ema is None


def test_online_predictor_rejects_speed_checkpoint():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "spd.pt"
        torch.save({"cfg": {"obs_len": 16, "use_speed": True}, "thr": 0.5, "state_dict": {}}, p)
        try:
            OnlinePredictor(p, device="cpu")
        except ValueError as e:
            assert "--speed" in str(e)
            return
    raise AssertionError("Expected ValueError for use_speed checkpoint")


def test_resolve_threshold_and_state_label():
    ckpt = {"thr": 0.40, "thr_f05": 0.64}
    assert _resolve_threshold(ckpt) == 0.40 and _resolve_threshold(ckpt, use_f05=True) == 0.64
    assert _resolve_threshold(ckpt, thr_override=0.50, use_f05=True) == 0.50 and _resolve_threshold({"thr": 0.32}, use_f05=True) == 0.32
    assert _state_label(0.10, 0.70) == "SAFE" and _state_label(0.50, 0.70) == "WATCH" and _state_label(0.70, 0.70) == "CROSS"


def test_frame_neighbors_matches_offline_batch():
    t1, t2 = _make_track(20, 0, -1), _make_track(20, 0, -1)
    t2.ped_id, t2.boxes = "p2", t2.boxes + np.array([60.0, 0.0, 60.0, 0.0], np.float32)
    off1 = _track_neighbor_features(t1, _build_neighbor_lookup([t1, t2]))
    prev, on1 = {}, []
    for i in range(20):
        vecs, prev = _frame_neighbors({1: t1.boxes[i], 2: t2.boxes[i]}, prev, int(t1.frames[i]), (1920, 1080))
        on1.append(vecs[1])
    assert np.allclose(np.stack(on1)[1:], off1[1:], atol=1e-6)
    assert np.allclose(_frame_neighbors({1: t1.boxes[0]}, {}, 0, (1920, 1080))[0][1], np.array([0.0, 1.0, 0.0], np.float32))


def test_boxes_to_yolo_lines_clip_and_norm():
    lines = _boxes_to_yolo_lines(np.array([[-10.0, 200.0, 190.0, 400.0], [100.0, 100.0, 100.0, 200.0]], np.float32), 1000, 1000)
    assert len(lines) == 1
    cls, cx, cy, w, h = lines[0].split()
    assert cls == "0" and np.isclose(float(cx), 0.095) and np.isclose(float(cy), 0.3) and np.isclose(float(w), 0.19) and np.isclose(float(h), 0.2)


def test_export_trajfusion_onnx_parity():
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError:
        print("SKIP test_export_trajfusion_onnx_parity (optional onnx/onnxruntime not installed)")
        return
    cfg = {"obs_len": 16, "pred_len": 30, "use_speed": False, "use_visual": True, "rich_motion": True, "use_context": True, "poly_traj": True, "vis_backbone": "mobilenet_v3_small"}
    net = TrajFusionNet(**cfg, pretrained_vis=False).eval()
    ckpt = {"state_dict": net.state_dict(), "cfg": cfg, "thr": 0.4, "thr_f05": 0.7, "cal_temp": 1.5, "cal_bias": 0.1}
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "mob.pt"
        torch.save(ckpt, p)
        info = export_trajfusion_onnx(p, Path(td) / "out")
        assert Path(info["onnx"]).exists() and info["max_prob_diff"] < 1e-4 and info["max_pred_diff"] < 1e-4


def test_pcpa_sampling_protocol():
    assert len(build_samples([_make_track(n=90, event_frame=74)], obs_len=16, pred_len=30, sampling="pcpa")) == 0
    b_pie = build_samples([_make_track(n=120, event_frame=90)], obs_len=16, pred_len=30, sampling="pcpa")
    assert len(b_pie) == 6 and list(b_pie.tte) == [60, 54, 48, 42, 36, 30] and (b_pie.label == 1).all()

    t_gap = _make_track(n=100, crossing=0, event_frame=85, gap_at=5)
    t_gap.boxes[:, 3] = t_gap.boxes[:, 1] + 10.0
    b_tiny = build_samples([t_gap], obs_len=16, pred_len=30, sampling="pcpa")
    assert len(b_tiny) == 6 and (b_tiny.label == 0).all()

    t_jaad = _make_track(n=80, crossing=1, event_frame=-1)
    t_jaad.dataset, t_jaad.ped_id = "jaad", "0_1_1b"
    b_jaad = build_samples([t_jaad], obs_len=16, pred_len=30, sampling="pcpa")
    assert len(b_jaad) == 11 and list(b_jaad.tte) == [60, 57, 54, 51, 48, 45, 42, 39, 36, 33, 30]
    assert b_jaad.end_frame[-1] == 47 and (b_jaad.label == 1).all()

    t_by = _make_track(n=78, crossing=-1, event_frame=-1)
    t_by.dataset, t_by.ped_id = "jaad", "0_1_2"
    assert len(build_samples([t_by], obs_len=16, pred_len=30, sampling="pcpa")) == 11
    t_by.frames, t_by.boxes, t_by.occlusion, t_by.cross_now = t_by.frames[:77], t_by.boxes[:77], t_by.occlusion[:77], t_by.cross_now[:77]
    assert len(build_samples([t_by], obs_len=16, pred_len=30, sampling="pcpa")) == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
