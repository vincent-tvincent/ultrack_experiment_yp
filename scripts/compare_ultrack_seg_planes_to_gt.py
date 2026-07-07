#!/usr/bin/env python3
"""Compare selected Ultrack masks with sparse 2D GT SEG planes."""

from __future__ import annotations

import argparse
import os
import pickle
import re
import sqlite3
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import tifffile


def parse_seg_plane(path: Path) -> tuple[int, int]:
    nums = re.findall(r"\d+", path.stem)
    if len(nums) != 2:
        raise ValueError(f"Expected SEG filename like man_seg_021_024.tif, got {path.name}")
    return int(nums[0]), int(nums[1])


def compare_plane(con: sqlite3.Connection, seg_path: Path, pred_z_scale: float) -> dict[str, float | int | str]:
    t, raw_z = parse_seg_plane(seg_path)
    pred_z = int(round(raw_z * pred_z_scale))
    gt = tifffile.imread(seg_path)
    gt_ids = [int(i) for i in np.unique(gt) if i != 0]
    gt_areas = {i: int((gt == i).sum()) for i in gt_ids}
    best_by_gt = {i: 0.0 for i in gt_ids}

    pred_count = 0
    pred_touch_gt = 0
    pred_ious: list[float] = []
    pred_area_ratios: list[float] = []

    for _, blob in con.execute("select id, pickle from nodes where selected = 1 and t = ?", (t,)):
        node = pickle.loads(blob)
        bbox = np.asarray(node.bbox, dtype=int)
        mask = np.asarray(node.mask, dtype=bool)
        z0, y0, x0, z1, y1, x1 = bbox.tolist()
        if not (z0 <= pred_z < z1):
            continue

        plane = mask[pred_z - z0]
        if not plane.any():
            continue

        pred_count += 1
        crop = gt[y0:y1, x0:x1]
        touched = crop[plane]
        counts = np.bincount(touched.ravel())
        if counts.size <= 1 or counts[1:].sum() == 0:
            pred_ious.append(0.0)
            continue

        pred_touch_gt += 1
        gt_id = int(np.argmax(counts[1:]) + 1)
        intersection = int(counts[gt_id])
        pred_area = int(plane.sum())
        gt_area = gt_areas.get(gt_id, 0)
        union = pred_area + gt_area - intersection
        iou = intersection / union if union else 0.0
        pred_ious.append(iou)
        if gt_area:
            pred_area_ratios.append(pred_area / gt_area)
        best_by_gt[gt_id] = max(best_by_gt.get(gt_id, 0.0), iou)

    gt_best = np.asarray(list(best_by_gt.values()), dtype=float)
    return {
        "file": seg_path.name,
        "t": t,
        "raw_z": raw_z,
        "pred_z": pred_z,
        "gt_objects": len(gt_ids),
        "pred_slice_objects": pred_count,
        "pred_touch_gt": pred_touch_gt,
        "gt_best_iou_median": float(np.median(gt_best)) if gt_best.size else np.nan,
        "gt_iou_ge_025": float((gt_best >= 0.25).mean()) if gt_best.size else np.nan,
        "gt_iou_ge_050": float((gt_best >= 0.50).mean()) if gt_best.size else np.nan,
        "pred_iou_median": float(np.median(pred_ious)) if pred_ious else np.nan,
        "pred_area_ratio_median": float(np.nanmedian(pred_area_ratios)) if pred_area_ratios else np.nan,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("outputs/fluo-n3dh-ce-train/01/ultrack_workdir/data.db"))
    parser.add_argument("--gt-seg", type=Path, default=Path("/home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE/01_GT/SEG"))
    parser.add_argument(
        "--pred-z-scale",
        type=float,
        default=1.0,
        help="Use 7 for predictions made on z-upsampled stacks.",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/fluo-n3dh-ce-train/01/gt_comparison/seg_plane_shape_metrics.csv"))
    args = parser.parse_args()

    con = sqlite3.connect(args.db)
    rows = [
        compare_plane(con, path, args.pred_z_scale)
        for path in sorted(args.gt_seg.glob("man_seg*.tif"))
        if not path.name.startswith("._")
    ]
    result = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)

    print(result.to_string(index=False))
    if not result.empty:
        weighted = np.average(result["gt_iou_ge_025"], weights=result["gt_objects"])
        print(f"overall GT-weighted IoU>=0.25: {weighted:.1%}")
        print(f"median of plane median best IoU: {result['gt_best_iou_median'].median():.3f}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
