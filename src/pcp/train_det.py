"""Build a clean 1-class (person) PIE+JAAD detection dataset and fine-tune YOLO26n.

Respects strict PIE (set03 test) and JAAD default splits, skips JAAD frames containing
un-individualized `people` crowd boxes so crowds are never treated as background, and
keeps partial occlusions (`occ != 2`) so nano detectors learn occluded crossers.

Example:
    PYTHONPATH=src .venv-track/bin/python -m pcp.train_det --epochs 25
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from .dataset import IMG_H, IMG_W, Track, load_tracks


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
        bw = (bx2 - bx1) / img_w
        bh = (by2 - by1) / img_h
        if bw <= 1e-4 or bh <= 1e-4:
            continue
        cx = 0.5 * (bx1 + bx2) / img_w
        cy = 0.5 * (by1 + by2) / img_h
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def _extract_video_split(args: tuple[str, str, str, list[tuple[int, np.ndarray]], Path, tuple[int, int]]) -> int:
    vkey, vpath, split, items, out_dir, out_wh = args
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        return 0
    wanted = {fr: boxes for fr, boxes in items}
    max_f = max(wanted)
    written = 0
    f = 0
    while f <= max_f:
        if f in wanted:
            ok, img = cap.read()
            if not ok:
                break
            lines = _boxes_to_yolo_lines(wanted[f], img.shape[1], img.shape[0])
            if lines:
                stem = f"{vkey}_{f:06d}"
                img_out = out_dir / "images" / split / f"{stem}.jpg"
                lbl_out = out_dir / "labels" / split / f"{stem}.txt"
                resized = cv2.resize(img, out_wh, interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(img_out), resized, [cv2.IMWRITE_JPEG_QUALITY, 88])
                lbl_out.write_text("\n".join(lines) + "\n")
                written += 1
        else:
            if not cap.grab():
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
    """Export strided pedestrian detection dataset in YOLO format.

    Defaults to JAAD-only (skipping un-individualized `people` crowd frames) because PIE leaves
    ~41% of non-path sidewalk pedestrians unannotated, which penalizes general pedestrian recall.
    """
    yaml_path = out_dir / "data.yaml"
    manifest = out_dir / "manifest.json"
    if yaml_path.exists() and manifest.exists() and not rebuild:
        return yaml_path
    if rebuild and out_dir.exists():
        shutil.rmtree(out_dir)

    strides = {
        ("pie", "train"): 20,
        ("jaad", "train"): 3,
        ("pie", "val"): 30,
        ("jaad", "val"): 5,
        ("pie", "test"): 30,
        ("jaad", "test"): 10,
    }
    tracks: list[Track] = []
    for ds in datasets:
        tracks.extend(load_tracks(ds))
    skip_people = _jaad_people_frames()

    by_frame: dict[tuple[str, str, str, str], list[np.ndarray]] = defaultdict(list)
    for t in tracks:
        for idx, fr in enumerate(t.frames.tolist()):
            if t.occlusion[idx] == 2:
                continue
            bx = t.boxes[idx]
            if float(bx[3] - bx[1]) < min_height:
                continue
            if (t.video_key, fr) in skip_people:
                continue
            by_frame[(t.dataset, t.split, t.video_key, t.video_path)].append((fr, bx))

    jobs_map: dict[tuple[str, str], tuple[str, list[tuple[int, np.ndarray]]]] = {}
    for (ds, sp, vkey, vpath), entries in sorted(by_frame.items()):
        vp = video_root / vpath
        if not vp.exists():
            continue
        per_f: dict[int, list[np.ndarray]] = defaultdict(list)
        for fr, bx in entries:
            per_f[fr].append(bx)
        st = strides[(ds, sp)]
        selected = [(fr, np.stack(bxs)) for fr, bxs in sorted(per_f.items()) if fr % st == 0]
        if selected:
            jobs_map[(sp, vkey)] = (str(vp), selected)

    for sp in ("train", "val", "test"):
        (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    jobs = [
        (vkey, vpath, sp, items, out_dir, out_wh)
        for (sp, vkey), (vpath, items) in sorted(jobs_map.items())
    ]
    counts: dict[str, int] = defaultdict(int)
    t0 = time.time()
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for job, cnt in zip(jobs, ex.map(_extract_video_split, jobs)):
                counts[job[2]] += cnt
    else:
        for job in jobs:
            counts[job[2]] += _extract_video_split(job)

    abs_dir = out_dir.resolve()
    yaml_path.write_text(
        f"path: {abs_dir}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n"
        f"nc: 1\n"
        f"names: ['person']\n"
    )
    info = {"counts": dict(counts), "out_wh": list(out_wh), "min_height": min_height, "seconds": round(time.time() - t0, 1)}
    manifest.write_text(json.dumps(info, indent=2))
    print(f"built YOLO dataset at {out_dir}: {info}")
    return yaml_path


def train_detector(
    base_weights: str = "yolo26n.pt",
    data_yaml: Path = Path("data/det_jaad/data.yaml"),
    epochs: int = 20,
    batch: int = 24,
    imgsz: int = 640,
    patience: int = 6,
    loader_workers: int = 0,
    ckpt_out: Path = Path("checkpoints/yolo26n_jaad.pt"),
    results_out: Path = Path("results/yolo26n_jaad.json"),
) -> Path:
    model = YOLO(base_weights)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        workers=loader_workers,
        cache=False,
        patience=patience,
        mosaic=0.5,
        close_mosaic=4,
        project=str(Path("runs/det").resolve()),
        name=ckpt_out.stem,
        exist_ok=True,
    )
    best_pt = Path(model.trainer.best)
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, ckpt_out)
    evaluate_detector(ckpt_out, base_weights=base_weights, data_yaml=data_yaml, imgsz=imgsz, batch=batch,
                      loader_workers=loader_workers, results_out=results_out)
    return ckpt_out


def evaluate_detector(
    ckpt_out: Path = Path("checkpoints/yolo26n_jaad.pt"),
    base_weights: str = "yolo26n.pt",
    data_yaml: Path = Path("data/det_jaad/data.yaml"),
    imgsz: int = 640,
    batch: int = 24,
    loader_workers: int = 0,
    results_out: Path = Path("results/yolo26n_jaad.json"),
) -> dict:
    """Evaluate both fine-tuned 1-class model and COCO baseline (class 0 = person) on test split."""
    ft = YOLO(str(ckpt_out))
    m_ft = ft.val(data=str(data_yaml), split="test", imgsz=imgsz, batch=batch, workers=loader_workers, verbose=False)
    base = YOLO(base_weights)
    m_base = base.val(
        data=str(data_yaml), split="test", imgsz=imgsz, batch=batch, workers=loader_workers, classes=[0], verbose=False
    )

    summary = {
        "base_weights": base_weights,
        "ckpt": str(ckpt_out),
        "test_finetuned": {
            "precision": float(m_ft.box.mp),
            "recall": float(m_ft.box.mr),
            "map50": float(m_ft.box.map50),
            "map50_95": float(m_ft.box.map),
        },
        "test_baseline_person": {
            "precision": float(m_base.box.mp),
            "recall": float(m_base.box.mr),
            "map50": float(m_base.box.map50),
            "map50_95": float(m_base.box.map),
        },
    }
    results_out.parent.mkdir(parents=True, exist_ok=True)
    results_out.write_text(json.dumps(summary, indent=2))
    print(f"saved {ckpt_out}: {summary}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="yolo26n.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--loader-workers", type=int, default=0)
    ap.add_argument("--rebuild-data", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    yaml_path = build_yolo_dataset(workers=args.workers, rebuild=args.rebuild_data)
    if args.eval_only:
        evaluate_detector(
            base_weights=args.base, data_yaml=yaml_path, imgsz=args.imgsz,
            batch=args.batch, loader_workers=args.loader_workers,
        )
    elif not args.build_only:
        train_detector(
            base_weights=args.base,
            data_yaml=yaml_path,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            patience=args.patience,
            loader_workers=args.loader_workers,
        )


if __name__ == "__main__":
    main()