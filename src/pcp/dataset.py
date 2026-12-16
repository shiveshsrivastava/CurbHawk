"""PIE & JAAD annotation parsing and window sampling (tte, pcpa, horizon)."""

from __future__ import annotations

import pickle
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMG_W, IMG_H, FPS = 1920, 1080, 30
PIE_SPLITS = {"train": {"set01", "set02", "set04"}, "val": {"set05", "set06"}, "test": {"set03"}}
CROSS_MAP = {"crossing": 1, "not-crossing": 0, "crossing-irrelevant": 0}


@dataclass
class Track:
    dataset: str
    split: str
    video_key: str
    video_path: str
    ped_id: str
    frames: np.ndarray    # (T,) int32, strictly increasing
    boxes: np.ndarray     # (T, 4) float32, pixel x1,y1,x2,y2
    occlusion: np.ndarray # (T,) int8 (0 none, 1 part, 2 full)
    crossing: int         # 1 crossing, 0 not crossing, -1 irrelevant
    event_frame: int      # crossing_point (or first cross_now==1 if missing), else -1
    cross_now: np.ndarray # (T,) int8 (1 crossing now, 0 not, -1 unknown)
    speed_obd: np.ndarray | None = None

    @property
    def label(self) -> int:
        return int(self.crossing == 1)


@dataclass
class SampleBatch:
    obs_boxes: np.ndarray   # (N, L, 4) float32
    fut_boxes: np.ndarray   # (N, P, 4) float32
    fut_mask: np.ndarray    # (N, P) bool
    obs_speed: np.ndarray   # (N, L, 1) float32
    label: np.ndarray       # (N,) int64
    tte: np.ndarray         # (N,) int32
    occlusion: np.ndarray   # (N,) int8
    video_key: list[str]
    video_path: list[str]
    end_frame: np.ndarray   # (N,) int32
    obs_flow: np.ndarray | None = None  # (N, L, 3) float32 [tx, ty, scale_rate]
    obs_nbr: np.ndarray | None = None   # (N, L, 3) float32 [density, min_dist, group_dx]

    def __len__(self) -> int:
        return len(self.label)


def _parse_boxes(xml_path: Path, labels: set[str]) -> dict[str, dict]:
    peds: dict[str, dict] = {}
    occ_map = {"none": 0, "part": 1, "full": 2}
    for tr in ET.parse(xml_path).getroot().iter("track"):
        lbl = tr.get("label")
        if lbl not in labels:
            continue
        for box in tr.iter("box"):
            if box.get("outside") == "1":
                continue
            attrs = {a.get("name"): (a.text or "") for a in box.iter("attribute")}
            pid = attrs.get("id")
            if not pid:
                continue
            occ = occ_map.get(attrs.get("occlusion", ""), int(box.get("occluded", 0)))
            d = peds.setdefault(pid, {"frames": [], "boxes": [], "occ": [], "cross": [], "label": lbl})
            d["frames"].append(int(box.get("frame")))
            d["boxes"].append([float(box.get(k)) for k in ("xtl", "ytl", "xbr", "ybr")])
            d["occ"].append(occ)
            d["cross"].append(CROSS_MAP.get(attrs.get("cross", ""), -1))
    for d in peds.values():
        order = np.argsort(d["frames"], kind="stable")
        frames = np.asarray(d["frames"], dtype=np.int32)[order]
        keep = np.r_[True, np.diff(frames) > 0]
        d["frames"] = frames[keep]
        d["boxes"] = np.asarray(d["boxes"], dtype=np.float32)[order][keep]
        d["occ"] = np.asarray(d["occ"], dtype=np.int8)[order][keep]
        d["cross"] = np.asarray(d["cross"], dtype=np.int8)[order][keep]
    return peds


def _ped_attrs(xml_path: Path) -> dict[str, dict]:
    return {p.get("id"): dict(p.attrib) for p in ET.parse(xml_path).getroot().iter("pedestrian")}


def load_pie(raw_root: str | Path = "data/raw/PIE") -> list[Track]:
    ann_root = Path(raw_root) / "annotations"
    set_to_split = {sid: sp for sp, sids in PIE_SPLITS.items() for sid in sids}
    tracks: list[Track] = []
    for set_dir in sorted((ann_root / "annotations").glob("set*")):
        set_id = set_dir.name
        split = set_to_split[set_id]
        for annt in sorted(set_dir.glob("video_*_annt.xml")):
            video = annt.name.replace("_annt.xml", "")
            peds = _parse_boxes(annt, {"pedestrian"})
            attrs = _ped_attrs(ann_root / "annotations_attributes" / set_id / f"{video}_attributes.xml")
            obd_root = ET.parse(ann_root / "annotations_vehicle" / set_id / f"{video}_obd.xml").getroot()
            obd = {int(f.get("id")): float(f.get("OBD_speed")) for f in obd_root.iter("frame")}
            for pid, d in peds.items():
                a = attrs.get(pid)
                if a is None:
                    continue
                sp = np.array([obd.get(int(fr), np.nan) for fr in d["frames"]], dtype=np.float32)
                if np.isnan(sp).any():
                    idx, ok = np.arange(len(sp)), ~np.isnan(sp)
                    sp = np.interp(idx, idx[ok], sp[ok]).astype(np.float32) if ok.any() else np.zeros_like(sp)
                tracks.append(Track(
                    "pie", split, f"{set_id}_{video}", f"{set_id}/{video}.mp4", pid,
                    d["frames"], d["boxes"], d["occ"], int(a["crossing"]),
                    int(a.get("crossing_point", -1)), d["cross"], sp,
                ))
    return tracks


def load_jaad(raw_root: str | Path = "data/raw/JAAD", split_type: str = "default", preserve_neg_cp: bool = False) -> list[Track]:
    root = Path(raw_root)
    split_of = {v: sp for sp in ("train", "val", "test") for v in (root / "split_ids" / split_type / f"{sp}.txt").read_text().split()}
    tracks: list[Track] = []
    for annt in sorted((root / "annotations").glob("video_*.xml")):
        video = annt.stem
        if video not in split_of:
            continue
        peds = _parse_boxes(annt, {"pedestrian", "ped"})
        attrs = _ped_attrs(root / "annotations_attributes" / f"{video}_attributes.xml")
        for pid, d in peds.items():
            a = attrs.get(pid, {})
            is_beh = d["label"] == "pedestrian"
            crossing = int(a.get("crossing", -1)) if is_beh else -1
            cp = int(a.get("crossing_point", -1)) if a else -1
            cross_now = d["cross"] if is_beh else np.zeros(len(d["frames"]), dtype=np.int8)
            # Fall back to first annotated crossing frame for JAAD crossers missing crossing_point
            if not preserve_neg_cp and cp < 0 and crossing == 1:
                on = np.flatnonzero(cross_now == 1)
                if len(on):
                    cp = int(d["frames"][on[0]])
            tracks.append(Track(
                "jaad", split_of[video], f"jaad_{video}", f"jaad/{video}.mp4", pid,
                d["frames"], d["boxes"], d["occ"], crossing, cp, cross_now, None,
            ))
    return tracks


def load_tracks(dataset: str, cache_dir: str | Path = "data/cache", preserve_neg_cp: bool = False) -> list[Track]:
    tag = "pcpa" if (preserve_neg_cp and dataset != "pie") else "v2"
    cache = Path(cache_dir) / f"{dataset}_tracks_{tag}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    tracks = load_pie() if dataset == "pie" else load_jaad(preserve_neg_cp=preserve_neg_cp)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(tracks))
    return tracks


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


def _video_bg_flow(args: tuple[str, str, list[int]]) -> tuple[str, np.ndarray, np.ndarray]:
    vk, vpath_str, needed = args
    if not needed:
        return vk, np.zeros(0, np.int32), np.zeros((0, 3), np.float32)
    need_set = set(needed)
    decode_set = need_set | {f - 1 for f in need_set if f > 0}
    last = max(need_set)

    cap = cv2.VideoCapture(vpath_str)
    prev_f, prev_g, out_f, out_uv, f = -2, None, [], [], -1
    while f < last and cap.grab():
        f += 1
        if f not in decode_set:
            continue
        ok, img = cap.retrieve()
        if not ok:
            continue
        g, tx, ty, sc = frame_bg_flow(prev_g if f == prev_f + 1 else None, img)
        if f in need_set:
            out_f.append(f)
            out_uv.append((tx, ty, sc))
        prev_f, prev_g = f, g
    cap.release()
    return vk, np.asarray(out_f, np.int32), np.asarray(out_uv, np.float32).reshape(-1, 3)


def load_bg_flow(
    tracks: list[Track],
    video_root: str | Path = "data/video",
    cache_path: str | Path = "data/cache/bg_flow_v3.pkl",
    workers: int = 8,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load or compute cached per-frame background optical flow for all track frames."""
    cache = Path(cache_path)
    if cache.exists():
        return pickle.loads(cache.read_bytes())

    by_v: dict[str, tuple[str, set[int]]] = {}
    for t in tracks:
        by_v.setdefault(t.video_key, (str(Path(video_root) / t.video_path), set()))[1].update(t.frames.tolist())
    jobs = [(vk, vp, sorted(fs)) for vk, (vp, fs) in sorted(by_v.items()) if Path(vp).exists()]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            flow_map = {vk: (fr, uv) for vk, fr, uv in ex.map(_video_bg_flow, jobs)}
    else:
        flow_map = {vk: (fr, uv) for vk, fr, uv in map(_video_bg_flow, jobs)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(flow_map))
    return flow_map


def _box_centers_h(boxes: np.ndarray, img_wh: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w, h_img = img_wh
    cx = 0.5 * (boxes[:, 0] + boxes[:, 2]) / w
    cy = 0.5 * (boxes[:, 1] + boxes[:, 3]) / h_img
    return cx, cy, np.maximum((boxes[:, 3] - boxes[:, 1]) / h_img, 1e-3)


def _build_neighbor_lookup(tracks: list[Track], img_wh: tuple[int, int] = (IMG_W, IMG_H)) -> dict[tuple[str, int], list]:
    by_vf: dict[tuple[str, int], list] = {}
    for t in tracks:
        cx, cy, h = _box_centers_h(t.boxes, img_wh)
        dcx = np.zeros_like(cx)
        if len(cx) > 1:
            dcx[1:] = np.diff(cx) / (np.maximum(np.diff(t.frames), 1) * h[1:])
            dcx[0] = dcx[1]
        for i, fr in enumerate(t.frames.tolist()):
            by_vf.setdefault((t.video_key, fr), []).append((t.ped_id, float(cx[i]), float(cy[i]), float(h[i]), float(dcx[i])))
    return by_vf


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


def _track_neighbor_features(t: Track, by_vf: dict[tuple[str, int], list], img_wh: tuple[int, int] = (IMG_W, IMG_H)) -> np.ndarray:
    out = np.zeros((len(t.frames), 3), dtype=np.float32)
    out[:, 1] = 1.0
    cx, cy, h = _box_centers_h(t.boxes, img_wh)
    for i, fr in enumerate(t.frames.tolist()):
        peers = by_vf.get((t.video_key, fr))
        if peers and len(peers) > 1:
            out[i] = neighbor_summary(t.ped_id, float(cx[i]), float(cy[i]), float(h[i]), peers)
    return out


def _contiguous_runs(frames: np.ndarray) -> list[tuple[int, int]]:
    if len(frames) == 0:
        return []
    breaks = np.flatnonzero(np.diff(frames) != 1)
    return list(zip(np.r_[0, breaks + 1].tolist(), np.r_[breaks, len(frames) - 1].tolist()))


def build_samples(
    tracks: list[Track],
    obs_len: int = 16,
    pred_len: int = 30,
    sampling: str = "horizon",
    tte_range: tuple[int, int] = (30, 60),
    tte_stride: int = 6,
    horizon: int = 60,
    pos_stride: int = 4,
    neg_stride: int = 12,
    min_height: float = 20.0,
    bg_flow: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    context_tracks: list[Track] | None = None,
    pcpa_overlap: float | None = None,
) -> SampleBatch:
    """Slice fixed-length observation windows + optional future boxes from tracks."""
    obs_b, fut_b, fut_m, obs_s, obs_fl, obs_nb = [], [], [], [], [], []
    labels, ttes, occs, vkeys, vpaths, end_frs = [], [], [], [], [], []
    by_vf = _build_neighbor_lookup(context_tracks if context_tracks is not None else tracks)
    flow_lookup = {vk: dict(zip(fr.tolist(), uv)) for vk, (fr, uv) in bg_flow.items()} if bg_flow is not None else None

    for t in tracks:
        f_to_i = {int(f): idx for idx, f in enumerate(t.frames)}
        spd = t.speed_obd if t.speed_obd is not None else np.zeros(len(t.frames), dtype=np.float32)
        nbr_t = _track_neighbor_features(t, by_vf)
        fmap = flow_lookup.get(t.video_key, {}) if flow_lookup is not None else {}
        fl_t = np.asarray([fmap.get(int(fr), (0.0, 0.0, 0.0)) for fr in t.frames], dtype=np.float32)

        cand: list[tuple[int, int, int]] = []
        if sampling == "tte":
            ev = t.event_frame if t.event_frame >= 0 else int(t.frames[-1])
            for d in range(tte_range[0], tte_range[1] + 1, tte_stride):
                j = f_to_i.get(ev - d)
                if j is not None:
                    cand.append((j, t.label, d))
        elif sampling == "pcpa":
            lo, hi = tte_range
            if not (t.dataset == "jaad" and "p" in t.ped_id):
                ev_idx = f_to_i.get(t.event_frame)
                trunc_len = len(t.frames) - 2 if t.event_frame == -1 else ((ev_idx + 1) if ev_idx is not None else 0)
                if trunc_len >= obs_len + hi:
                    ov = pcpa_overlap if pcpa_overlap is not None else (0.6 if t.dataset == "pie" else 0.8)
                    step = obs_len if ov == 0 else max(1, int((1.0 - ov) * obs_len))
                    for i in range(trunc_len - obs_len - hi, trunc_len - obs_len - lo + 1, step):
                        cand.append((i + obs_len - 1, t.label, trunc_len - (i + obs_len)))
        elif sampling == "horizon":
            for s_idx, e_idx in _contiguous_runs(t.frames):
                for j in range(s_idx + obs_len - 1, e_idx + 1):
                    end_f, cn = int(t.frames[j]), int(t.cross_now[j])
                    dt = (t.event_frame - end_f) if t.event_frame >= 0 else -1
                    if cn == 1 or (t.label == 1 and 0 <= dt <= horizon):
                        if (j - (s_idx + obs_len - 1)) % pos_stride == 0:
                            cand.append((j, 1, max(dt, 0)))
                    elif cn == 0 and not (t.label == 1 and 0 <= dt <= horizon + 15):
                        if (j - (s_idx + obs_len - 1)) % neg_stride == 0:
                            cand.append((j, 0, -1))
        else:
            raise ValueError(f"Unknown sampling mode: {sampling}")

        eff_min_height = 0.0 if sampling == "pcpa" else min_height
        for j, y, d in cand:
            j0 = j - obs_len + 1
            if j0 < 0 or (sampling != "pcpa" and int(t.frames[j] - t.frames[j0]) != obs_len - 1):
                continue
            ob = t.boxes[j0 : j + 1]
            if float(ob[-1, 3] - ob[-1, 1]) < eff_min_height:
                continue

            fb, fm, end_f = np.zeros((pred_len, 4), np.float32), np.zeros(pred_len, bool), int(t.frames[j])
            for k in range(pred_len):
                fi = f_to_i.get(end_f + 1 + k)
                if fi is not None:
                    fb[k], fm[k] = t.boxes[fi], True

            obs_b.append(ob)
            fut_b.append(fb)
            fut_m.append(fm)
            obs_s.append(spd[j0 : j + 1, None])
            obs_fl.append(fl_t[j0 : j + 1])
            obs_nb.append(nbr_t[j0 : j + 1])
            labels.append(y)
            ttes.append(d)
            occs.append(int(t.occlusion[j0 : j + 1].max()))
            vkeys.append(t.video_key)
            vpaths.append(t.video_path)
            end_frs.append(end_f)

    if not labels:
        return SampleBatch(
            np.zeros((0, obs_len, 4), np.float32), np.zeros((0, pred_len, 4), np.float32),
            np.zeros((0, pred_len), bool), np.zeros((0, obs_len, 1), np.float32),
            np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros(0, np.int8), [], [],
            np.zeros(0, np.int32), np.zeros((0, obs_len, 3), np.float32), np.zeros((0, obs_len, 3), np.float32),
        )
    return SampleBatch(
        np.stack(obs_b), np.stack(fut_b), np.stack(fut_m), np.stack(obs_s),
        np.asarray(labels, np.int64), np.asarray(ttes, np.int32), np.asarray(occs, np.int8),
        vkeys, vpaths, np.asarray(end_frs, np.int32), np.stack(obs_fl), np.stack(obs_nb),
    )


def ensure_frame_cache(
    batches: list[SampleBatch],
    video_root: str | Path = "data/video",
    cache_dir: str | Path = "data/frame_cache",
    hw: tuple[int, int] = (180, 320),
) -> Path:
    """Decode and resize ONLY the unique end_frames needed by VAM into compact JPEGs."""
    cache_root = Path(cache_dir)
    needed: dict[tuple[str, str], set[int]] = {}
    for b in batches:
        for vk, vp, fr in zip(b.video_key, b.video_path, b.end_frame.tolist()):
            needed.setdefault((vk, vp), set()).add(fr)

    for (vk, vp), frames in sorted(needed.items()):
        vdir = cache_root / vk
        missing = [f for f in sorted(frames) if not (vdir / f"{f:06d}.jpg").exists()]
        vpath = Path(video_root) / vp
        if not missing or not vpath.exists():
            continue
        vdir.mkdir(parents=True, exist_ok=True)
        want, last = set(missing), max(missing)
        cap = cv2.VideoCapture(str(vpath))
        f = -1
        while f < last and cap.grab():
            f += 1
            if f not in want:
                continue
            ok, img = cap.retrieve()
            if ok:
                cv2.imwrite(str(vdir / f"{f:06d}.jpg"), cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
        cap.release()
    return cache_root
