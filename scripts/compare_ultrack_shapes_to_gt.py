#!/usr/bin/env python3
"""Compare selected Ultrack node masks against CTC TRA labels."""

from __future__ import annotations

import argparse
import os
import pickle
import sqlite3
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import tifffile

matplotlib.use("Agg", force=True)


def parse_frames(value: str) -> list[int]:
    frames: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            frames.update(range(int(start_s), int(end_s) + 1))
        else:
            frames.add(int(part))
    return sorted(frames)


def node_bbox_mask(blob: bytes) -> tuple[np.ndarray, np.ndarray]:
    node = pickle.loads(blob)
    bbox = np.asarray(node.bbox, dtype=int)
    mask = np.asarray(node.mask, dtype=bool)
    return bbox, mask


def mask_centroid_from_bbox(bbox: np.ndarray, mask: np.ndarray) -> np.ndarray:
    coords = np.argwhere(mask)
    if coords.size == 0:
        return np.array([np.nan, np.nan, np.nan], dtype=float)
    return coords.mean(axis=0) + bbox[:3]


def mask_extent(mask: np.ndarray) -> tuple[int, int, int]:
    coords = np.argwhere(mask)
    if coords.size == 0:
        return (0, 0, 0)
    return tuple((coords.max(axis=0) - coords.min(axis=0) + 1).astype(int))


def gt_stats(labels: np.ndarray) -> pd.DataFrame:
    flat = labels.ravel()
    ids = np.unique(flat)
    ids = ids[ids != 0].astype(np.int64)
    if ids.size == 0:
        return pd.DataFrame(columns=["gt_id", "gt_area", "gt_z", "gt_y", "gt_x", "gt_z_extent", "gt_y_extent", "gt_x_extent"])

    max_id = int(ids.max())
    z, y, x = np.indices(labels.shape, sparse=False)
    counts = np.bincount(flat, minlength=max_id + 1).astype(np.float64)
    sums_z = np.bincount(flat, weights=z.ravel(), minlength=max_id + 1)
    sums_y = np.bincount(flat, weights=y.ravel(), minlength=max_id + 1)
    sums_x = np.bincount(flat, weights=x.ravel(), minlength=max_id + 1)

    fg = flat != 0
    fg_ids = flat[fg].astype(np.int64)
    fg_z = z.ravel()[fg]
    fg_y = y.ravel()[fg]
    fg_x = x.ravel()[fg]
    min_z = np.full(max_id + 1, np.iinfo(np.int32).max, dtype=np.int32)
    min_y = np.full(max_id + 1, np.iinfo(np.int32).max, dtype=np.int32)
    min_x = np.full(max_id + 1, np.iinfo(np.int32).max, dtype=np.int32)
    max_z = np.zeros(max_id + 1, dtype=np.int32)
    max_y = np.zeros(max_id + 1, dtype=np.int32)
    max_x = np.zeros(max_id + 1, dtype=np.int32)
    np.minimum.at(min_z, fg_ids, fg_z)
    np.minimum.at(min_y, fg_ids, fg_y)
    np.minimum.at(min_x, fg_ids, fg_x)
    np.maximum.at(max_z, fg_ids, fg_z)
    np.maximum.at(max_y, fg_ids, fg_y)
    np.maximum.at(max_x, fg_ids, fg_x)

    rows = []
    for label_id in ids:
        rows.append(
            {
                "gt_id": int(label_id),
                "gt_area": int(counts[label_id]),
                "gt_z": float(sums_z[label_id] / counts[label_id]),
                "gt_y": float(sums_y[label_id] / counts[label_id]),
                "gt_x": float(sums_x[label_id] / counts[label_id]),
                "gt_z_extent": int(max_z[label_id] - min_z[label_id] + 1),
                "gt_y_extent": int(max_y[label_id] - min_y[label_id] + 1),
                "gt_x_extent": int(max_x[label_id] - min_x[label_id] + 1),
            }
        )
    return pd.DataFrame(rows)


def selected_nodes_for_frame(con: sqlite3.Connection, frame: int) -> list[dict[str, Any]]:
    rows = con.execute(
        """
        select id, z, y, x, area, pickle
        from nodes
        where selected = 1 and t = ?
        order by id
        """,
        (frame,),
    ).fetchall()
    nodes = []
    for node_id, z, y, x, area, blob in rows:
        bbox, mask = node_bbox_mask(blob)
        centroid = mask_centroid_from_bbox(bbox, mask)
        extent = mask_extent(mask)
        nodes.append(
            {
                "node_id": int(node_id),
                "z": float(z),
                "y": float(y),
                "x": float(x),
                "mask_z": float(centroid[0]),
                "mask_y": float(centroid[1]),
                "mask_x": float(centroid[2]),
                "pred_area": int(mask.sum()),
                "db_area": int(area),
                "bbox": bbox,
                "mask": mask,
                "pred_z_extent": extent[0],
                "pred_y_extent": extent[1],
                "pred_x_extent": extent[2],
            }
        )
    return nodes


def compare_frame(labels: np.ndarray, nodes: list[dict[str, Any]], frame: int, z_scale: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    gt = gt_stats(labels)
    gt_area = dict(zip(gt["gt_id"], gt["gt_area"])) if not gt.empty else {}
    gt_centroid = {
        int(row.gt_id): np.array([row.gt_z, row.gt_y, row.gt_x], dtype=float)
        for row in gt.itertuples(index=False)
    }
    gt_extent = {
        int(row.gt_id): (int(row.gt_z_extent), int(row.gt_y_extent), int(row.gt_x_extent))
        for row in gt.itertuples(index=False)
    }

    pred_rows = []
    best_by_gt: dict[int, dict[str, float]] = {}
    for node in nodes:
        bbox = node["bbox"]
        mask = node["mask"]
        z0, y0, x0, z1, y1, x1 = bbox.tolist()
        crop = labels[z0:z1, y0:y1, x0:x1]
        touched = crop[mask]
        counts = np.bincount(touched.ravel())
        if counts.size <= 1 or counts[1:].sum() == 0:
            best_gt_id = 0
            intersection = 0
        else:
            best_gt_id = int(np.argmax(counts[1:]) + 1)
            intersection = int(counts[best_gt_id])

        pred_area = int(node["pred_area"])
        matched_gt_area = int(gt_area.get(best_gt_id, 0))
        union = pred_area + matched_gt_area - intersection
        iou = intersection / union if union else 0.0
        dice = 2 * intersection / (pred_area + matched_gt_area) if pred_area + matched_gt_area else 0.0
        volume_ratio = pred_area / matched_gt_area if matched_gt_area else np.nan

        pred_centroid = np.array([node["mask_z"], node["mask_y"], node["mask_x"]], dtype=float)
        if best_gt_id in gt_centroid:
            gt_c = gt_centroid[best_gt_id].copy()
            p_c = pred_centroid.copy()
            gt_c[0] *= z_scale
            p_c[0] *= z_scale
            centroid_distance = float(np.linalg.norm(p_c - gt_c))
            gt_z_extent, gt_y_extent, gt_x_extent = gt_extent[best_gt_id]
        else:
            centroid_distance = np.nan
            gt_z_extent = gt_y_extent = gt_x_extent = 0

        record = {
            "t": frame,
            "node_id": node["node_id"],
            "gt_id": best_gt_id,
            "intersection": intersection,
            "pred_area": pred_area,
            "gt_area": matched_gt_area,
            "iou": iou,
            "dice": dice,
            "volume_ratio": volume_ratio,
            "centroid_distance_scaled": centroid_distance,
            "pred_z": node["mask_z"],
            "pred_y": node["mask_y"],
            "pred_x": node["mask_x"],
            "pred_z_extent": node["pred_z_extent"],
            "pred_y_extent": node["pred_y_extent"],
            "pred_x_extent": node["pred_x_extent"],
            "gt_z_extent": gt_z_extent,
            "gt_y_extent": gt_y_extent,
            "gt_x_extent": gt_x_extent,
        }
        pred_rows.append(record)

        if best_gt_id:
            current = best_by_gt.get(best_gt_id)
            if current is None or iou > current["best_iou"]:
                best_by_gt[best_gt_id] = {
                    "t": frame,
                    "gt_id": best_gt_id,
                    "best_node_id": node["node_id"],
                    "best_iou": iou,
                    "best_dice": dice,
                    "best_centroid_distance_scaled": centroid_distance,
                    "gt_area": matched_gt_area,
                    "best_pred_area": pred_area,
                    "best_volume_ratio": volume_ratio,
                }

    gt_rows = []
    for row in gt.itertuples(index=False):
        gt_id = int(row.gt_id)
        best = best_by_gt.get(gt_id)
        if best is None:
            gt_rows.append(
                {
                    "t": frame,
                    "gt_id": gt_id,
                    "best_node_id": -1,
                    "best_iou": 0.0,
                    "best_dice": 0.0,
                    "best_centroid_distance_scaled": np.nan,
                    "gt_area": int(row.gt_area),
                    "best_pred_area": 0,
                    "best_volume_ratio": np.nan,
                }
            )
        else:
            gt_rows.append(best)

    return pd.DataFrame(pred_rows), pd.DataFrame(gt_rows)


def write_summary(pred_matches: pd.DataFrame, gt_matches: pd.DataFrame, frame_counts: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

    axes[0, 0].plot(frame_counts["t"], frame_counts["gt"], label="GT")
    axes[0, 0].plot(frame_counts["t"], frame_counts["pred"], label="Ultrack")
    axes[0, 0].set_title("Object count")
    axes[0, 0].set_xlabel("frame")
    axes[0, 0].set_ylabel("objects")
    axes[0, 0].legend()

    axes[0, 1].hist(gt_matches["best_iou"], bins=40, range=(0, 1), color="#1f77b4")
    axes[0, 1].set_title("GT best mask IoU")
    axes[0, 1].set_xlabel("IoU")
    axes[0, 1].set_ylabel("GT objects")

    valid = pred_matches[np.isfinite(pred_matches["volume_ratio"])]
    axes[1, 0].hist(np.clip(valid["volume_ratio"], 0, 5), bins=50, color="#ff7f0e")
    axes[1, 0].axvline(1, color="black", linewidth=1)
    axes[1, 0].set_title("Predicted / GT volume ratio, clipped at 5")
    axes[1, 0].set_xlabel("ratio")
    axes[1, 0].set_ylabel("predicted objects")

    gt_recall = gt_matches.groupby("t")["best_iou"].apply(lambda s: (s >= 0.25).mean()).reset_index()
    axes[1, 1].plot(gt_recall["t"], gt_recall["best_iou"], color="#2ca02c")
    axes[1, 1].set_ylim(-0.02, 1.02)
    axes[1, 1].set_title("GT objects with best IoU >= 0.25")
    axes[1, 1].set_xlabel("frame")
    axes[1, 1].set_ylabel("fraction")

    fig.savefig(out, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("outputs/fluo-n3dh-ce-train/01/ultrack_workdir/data.db"))
    parser.add_argument("--gt-tra", type=Path, default=Path("/home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE/01_GT/TRA"))
    parser.add_argument("--frames", default="0-190")
    parser.add_argument("--z-scale", type=float, default=7.0)
    parser.add_argument(
        "--gt-z-upsample-factor",
        type=float,
        default=1.0,
        help="Nearest-neighbor z upsampling for GT masks before mask-overlap comparison.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/fluo-n3dh-ce-train/01/gt_comparison"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frames = parse_frames(args.frames)
    con = sqlite3.connect(args.db)

    pred_parts = []
    gt_parts = []
    count_rows = []
    for frame in frames:
        labels = tifffile.imread(args.gt_tra / f"man_track{frame:03d}.tif")
        if args.gt_z_upsample_factor != 1:
            labels = ndi.zoom(
                labels,
                zoom=(args.gt_z_upsample_factor, 1.0, 1.0),
                order=0,
                mode="nearest",
                prefilter=False,
            )
        nodes = selected_nodes_for_frame(con, frame)
        pred_match, gt_match = compare_frame(labels, nodes, frame, args.z_scale)
        pred_parts.append(pred_match)
        gt_parts.append(gt_match)
        count_rows.append({"t": frame, "gt": int((np.unique(labels) != 0).sum()), "pred": len(nodes)})

    pred_matches = pd.concat(pred_parts, ignore_index=True)
    gt_matches = pd.concat(gt_parts, ignore_index=True)
    frame_counts = pd.DataFrame(count_rows)

    pred_matches.to_csv(args.output_dir / "pred_shape_matches.csv", index=False)
    gt_matches.to_csv(args.output_dir / "gt_shape_matches.csv", index=False)
    frame_counts.to_csv(args.output_dir / "shape_frame_counts.csv", index=False)
    write_summary(pred_matches, gt_matches, frame_counts, args.output_dir / "shape_comparison_summary.png")

    print(f"frames: {min(frames)}..{max(frames)}")
    print(f"GT objects: {len(gt_matches):,}")
    print(f"selected Ultrack objects: {len(pred_matches):,}")
    print(f"GT best IoU median: {gt_matches['best_iou'].median():.3f}")
    print(f"GT best IoU >= 0.25: {(gt_matches['best_iou'] >= 0.25).mean():.1%}")
    print(f"GT best IoU >= 0.50: {(gt_matches['best_iou'] >= 0.50).mean():.1%}")
    print(f"Pred matched IoU median: {pred_matches['iou'].median():.3f}")
    print(f"Pred unmatched background fraction: {(pred_matches['gt_id'] == 0).mean():.1%}")
    print(f"Pred/GT volume ratio median: {pred_matches['volume_ratio'].median():.3f}")
    print(f"Pred/GT z-extent ratio median: {(pred_matches['pred_z_extent'] / pred_matches['gt_z_extent'].replace(0, np.nan)).median():.3f}")
    print(f"Pred/GT y-extent ratio median: {(pred_matches['pred_y_extent'] / pred_matches['gt_y_extent'].replace(0, np.nan)).median():.3f}")
    print(f"Pred/GT x-extent ratio median: {(pred_matches['pred_x_extent'] / pred_matches['gt_x_extent'].replace(0, np.nan)).median():.3f}")
    print(f"wrote {args.output_dir / 'shape_comparison_summary.png'}")


if __name__ == "__main__":
    main()
