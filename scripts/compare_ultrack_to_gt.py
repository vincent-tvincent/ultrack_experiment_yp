#!/usr/bin/env python3
"""Compare exported Ultrack centroid tracks with CTC-style TRA ground truth."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from scipy.optimize import linear_sum_assignment

matplotlib.use("Agg", force=True)


def label_centroids(labels: np.ndarray) -> pd.DataFrame:
    flat = labels.ravel()
    ids = np.unique(flat)
    ids = ids[ids != 0].astype(np.int64)
    if ids.size == 0:
        return pd.DataFrame(columns=["gt_id", "z", "y", "x", "voxels"])

    z, y, x = np.indices(labels.shape, sparse=False)
    max_id = int(ids.max())
    counts = np.bincount(flat, minlength=max_id + 1).astype(np.float64)
    sums_z = np.bincount(flat, weights=z.ravel(), minlength=max_id + 1)
    sums_y = np.bincount(flat, weights=y.ravel(), minlength=max_id + 1)
    sums_x = np.bincount(flat, weights=x.ravel(), minlength=max_id + 1)

    return pd.DataFrame(
        {
            "gt_id": ids,
            "z": sums_z[ids] / counts[ids],
            "y": sums_y[ids] / counts[ids],
            "x": sums_x[ids] / counts[ids],
            "voxels": counts[ids].astype(np.int64),
        }
    )


def load_gt_centroids(gt_dir: Path, frames: list[int]) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for t in frames:
        path = gt_dir / f"man_track{t:03d}.tif"
        labels = tifffile.imread(path)
        frame = label_centroids(labels)
        frame.insert(0, "t", t)
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def match_frame(gt: pd.DataFrame, pred: pd.DataFrame, z_scale: float) -> dict[str, float]:
    if gt.empty or pred.empty:
        return {
            "gt": len(gt),
            "pred": len(pred),
            "assigned": 0,
            "median_assigned": np.nan,
            "p90_assigned": np.nan,
            "matched_le_5": 0,
            "matched_le_10": 0,
            "matched_le_20": 0,
            "mean_gt_nearest": np.nan,
            "mean_pred_nearest": np.nan,
        }

    g = gt[["z", "y", "x"]].to_numpy(dtype=np.float64).copy()
    p = pred[["z", "y", "x"]].to_numpy(dtype=np.float64).copy()
    g[:, 0] *= z_scale
    p[:, 0] *= z_scale
    distances = np.linalg.norm(g[:, None, :] - p[None, :, :], axis=2)
    gi, pi = linear_sum_assignment(distances)
    assigned = distances[gi, pi]

    return {
        "gt": len(gt),
        "pred": len(pred),
        "assigned": len(assigned),
        "median_assigned": float(np.median(assigned)),
        "p90_assigned": float(np.percentile(assigned, 90)),
        "matched_le_5": int((assigned <= 5).sum()),
        "matched_le_10": int((assigned <= 10).sum()),
        "matched_le_20": int((assigned <= 20).sum()),
        "mean_gt_nearest": float(distances.min(axis=1).mean()),
        "mean_pred_nearest": float(distances.min(axis=0).mean()),
    }


def compare(gt_centroids: pd.DataFrame, pred: pd.DataFrame, z_scales: list[float]) -> pd.DataFrame:
    rows = []
    for z_scale in z_scales:
        for t in sorted(set(gt_centroids["t"]) | set(pred["t"])):
            row = match_frame(
                gt_centroids[gt_centroids["t"] == t],
                pred[pred["t"] == t],
                z_scale,
            )
            row["t"] = int(t)
            row["z_scale"] = z_scale
            rows.append(row)
    return pd.DataFrame(rows)


def write_plots(frame_metrics: pd.DataFrame, gt_centroids: pd.DataFrame, pred: pd.DataFrame, out: Path) -> None:
    counts = frame_metrics[frame_metrics["z_scale"] == frame_metrics["z_scale"].min()].copy()
    counts["ratio"] = counts["pred"] / counts["gt"].replace(0, np.nan)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    axes[0, 0].plot(counts["t"], counts["gt"], label="GT", linewidth=2)
    axes[0, 0].plot(counts["t"], counts["pred"], label="Ultrack", linewidth=2)
    axes[0, 0].set_title("Object count per frame")
    axes[0, 0].set_xlabel("frame")
    axes[0, 0].set_ylabel("objects")
    axes[0, 0].legend()

    axes[0, 1].plot(counts["t"], counts["ratio"], color="#d62728")
    axes[0, 1].axhline(1, color="black", linewidth=1)
    axes[0, 1].set_title("Predicted / GT count ratio")
    axes[0, 1].set_xlabel("frame")
    axes[0, 1].set_ylabel("ratio")

    for z_scale, group in frame_metrics.groupby("z_scale"):
        recall10 = group["matched_le_10"] / group["gt"].replace(0, np.nan)
        axes[1, 0].plot(group["t"], recall10, label=f"z scale {z_scale:g}")
    axes[1, 0].set_ylim(-0.02, 1.02)
    axes[1, 0].set_title("Centroid recall within 10 px-equivalent")
    axes[1, 0].set_xlabel("frame")
    axes[1, 0].set_ylabel("recall")
    axes[1, 0].legend()

    axes[1, 1].hist(gt_centroids["voxels"], bins=40, alpha=0.8, label="GT voxels")
    axes[1, 1].set_title("GT object volume distribution")
    axes[1, 1].set_xlabel("voxels")
    axes[1, 1].set_ylabel("objects")
    axes[1, 1].legend()

    fig.suptitle(
        f"GT: {len(gt_centroids):,} detections, {gt_centroids['gt_id'].nunique():,} lineages | "
        f"Ultrack: {len(pred):,} detections, {pred['track_id'].nunique():,} tracks"
    )
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, default=Path("outputs/fluo-n3dh-ce-train/01/tracks.csv"))
    parser.add_argument(
        "--gt-tra",
        type=Path,
        default=Path("/home/blue-lobster/p2/UCI/CS295p/images/Fluo-N3DH-CE/01_GT/TRA"),
    )
    parser.add_argument("--frames", default="0-190")
    parser.add_argument("--z-scales", default="1,7")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/fluo-n3dh-ce-train/01/gt_comparison"))
    args = parser.parse_args()

    if "-" in args.frames:
        start_s, end_s = args.frames.split("-", 1)
        frames = list(range(int(start_s), int(end_s) + 1))
    else:
        frames = [int(x) for x in args.frames.split(",") if x]

    z_scales = [float(x) for x in args.z_scales.split(",") if x]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pred = pd.read_csv(args.tracks)
    pred = pred[pred["t"].isin(frames)].copy()
    gt_centroids = load_gt_centroids(args.gt_tra, frames)
    frame_metrics = compare(gt_centroids, pred, z_scales)

    gt_centroids.to_csv(args.output_dir / "gt_centroids.csv", index=False)
    frame_metrics.to_csv(args.output_dir / "frame_metrics.csv", index=False)
    write_plots(frame_metrics, gt_centroids, pred, args.output_dir / "gt_comparison_summary.png")

    print(f"GT detections: {len(gt_centroids):,}")
    print(f"GT lineages: {gt_centroids['gt_id'].nunique():,}")
    print(f"Ultrack detections: {len(pred):,}")
    print(f"Ultrack tracks: {pred['track_id'].nunique():,}")
    print(f"Detection ratio: {len(pred) / len(gt_centroids):.3f}")
    print()

    for z_scale in z_scales:
        group = frame_metrics[frame_metrics["z_scale"] == z_scale]
        gt_total = group["gt"].sum()
        print(f"z scale {z_scale:g}")
        print(f"  matched <= 5:  {group['matched_le_5'].sum():,} / {gt_total:,} ({group['matched_le_5'].sum() / gt_total:.1%})")
        print(f"  matched <= 10: {group['matched_le_10'].sum():,} / {gt_total:,} ({group['matched_le_10'].sum() / gt_total:.1%})")
        print(f"  matched <= 20: {group['matched_le_20'].sum():,} / {gt_total:,} ({group['matched_le_20'].sum() / gt_total:.1%})")
        print(f"  median assigned distance: {group['median_assigned'].median():.2f}")
        print(f"  mean GT nearest distance: {group['mean_gt_nearest'].mean():.2f}")
        print(f"  mean pred nearest distance: {group['mean_pred_nearest'].mean():.2f}")

    counts = frame_metrics[frame_metrics["z_scale"] == z_scales[0]][["t", "gt", "pred"]].copy()
    counts["ratio"] = counts["pred"] / counts["gt"].replace(0, np.nan)
    print()
    print("Worst over-count frames:")
    print(counts.sort_values("ratio", ascending=False).head(10).to_string(index=False))
    print()
    print(f"wrote {args.output_dir / 'frame_metrics.csv'}")
    print(f"wrote {args.output_dir / 'gt_comparison_summary.png'}")


if __name__ == "__main__":
    main()
